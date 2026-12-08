//! memarch: kernels of the SM memory-architecture experiment (r2-sim
//! experiments/memarch), on a root with one SM. The device loads the SM
//! program and starts it with the parameters (host/run.py writes them); the
//! SM program runs one mode between its marks 0 and 1.
//!
//! Memories: `opmem` holds the staged Atlas operands (smem or tmem), `accmem`
//! the partial and final C (smem or tmem). Atlas computes C in blocks of
//! `bm` x `bn` (the operand-reuse block: A and B are read once per block and
//! k chunk); a block's partial C moves between the array and `accmem` once
//! per chunk of `kc` k-steps (the simulator keeps it in the array when it
//! fits its accumulator).
//!
//! Modes:
//! - `gemm`: C (m x n) = A (m x k) B (k x n). Per output tile `tm` x `tn`,
//!   per chunk of `kc`: DMA the A and B chunks from HBM into stage s (two
//!   stages), then one matmul per block of the tile. Optional Muon epilogue
//!   per tile (`epi_ops` lane-ops over the two cores) from accmem into smem.
//!   Optional background Muon work (`bg` > 0): every core of `cores` runs
//!   `bg` independent tasks (`ops`, `bytes_in`, `bytes_out`, in smem), spread
//!   evenly over the output tiles: a transpose or gather beside the GEMM.
//! - `muon`: each core runs `tasks` opaque tasks of `ops` lane-ops, reading
//!   `bytes_in` from and writing `bytes_out` to memory `mmem`.
//! - `attn`: attention-like, for `qblocks` query blocks of `tm` rows and
//!   `kvblocks` key blocks of 128, head dim `d`: S = Q K^T (Atlas, into accmem,
//!   fp32), softmax (Muon, the two cores half the rows each: S from accmem, P
//!   into opmem), O += P V (Atlas, O in accmem). K, V, S and P are double
//!   buffered, so QK of block j+1 overlaps the softmax of block j.
#![no_std]
#![no_main]

use nu_abi::{desc, insn, nu_program, Dst};
use nu_soc::kernels::OpaqueArgs;
use nu_soc::{dst, key, root, sm, GRANULE_SHIFT};

const GRANULE: u64 = 1 << GRANULE_SHIFT;

const GEMM: u32 = 0;
const MUON: u32 = 1;
const ATTN: u32 = 2;

/// The parameters of a run (host/run.py packs them in this order).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Params {
    pub mode: u32,
    pub dtype: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tm: u32,
    pub tn: u32,
    pub bm: u32,
    pub bn: u32,
    pub kc: u32,
    /// 0: smem, 1: tmem.
    pub opmem: u32,
    pub accmem: u32,
    pub epi_ops: u32,
    pub tasks: u32,
    pub ops: u32,
    pub bytes_in: u32,
    pub bytes_out: u32,
    pub mmem: u32,
    pub cores: u32,
    pub qblocks: u32,
    pub kvblocks: u32,
    pub d: u32,
    /// attn: softmax lane-ops per element of S.
    pub sm_ops: u32,
    /// gemm: background Muon tasks per core (spread over the tiles).
    pub bg: u32,
    /// k-steps per Atlas pass (0: kc). Inner product: the array reduces
    /// `ks` k-steps per pass and writes its partial C out after each pass.
    pub ks: u32,
    /// Element type of B (gemm). A is `dtype`; mixed A x B (e.g. fp8 x
    /// mxfp4) runs at the slower operand's rate.
    pub bdtype: u32,
}
const _: () = assert!(core::mem::size_of::<Params>() == 104);

/// Blocks of a tile at most (128 / 32)^2.
const MAXB: usize = 16;

fn base(sel: u32) -> u64 {
    insn::prefix() | if sel == 1 { sm::TMEM } else { sm::SMEM }
}

fn esize(dt: u32) -> u64 {
    if dt == desc::DT_FP8 {
        1
    } else {
        2
    }
}

/// Bytes of `n` elements of type `dt` (mxfp4: 4 bits each plus one scale
/// byte per 32; `n` a multiple of 32).
fn nb(dt: u32, n: u64) -> u64 {
    if dt == desc::DT_MXFP4 {
        n / 2 + n / 32
    } else {
        n * esize(dt)
    }
}

/// A range of `bytes` at `at`, whole granules.
fn range(at: u64, bytes: u64) -> Dst {
    dst(at, bytes.max(1).div_ceil(GRANULE) * GRANULE)
}

/// One task's key on the range at `at` after `v` writes.
fn k(at: u64, v: u64) -> u64 {
    key(at, v)
}

/// The blocks of a tile and their C state: block i is at `c + i * blk`
/// (block-major, each block row-major with ldc = bn), version `v[i]`.
struct Tile {
    c: u64,
    blk: u64,
    v: [u64; MAXB],
}

/// One chunk of `kc` k-steps of every block of a `tm` x `tn` tile: A at `a`
/// (row-major, leading dimension `lda`), B at `b` (leading dimension `ldb`),
/// the chunk's operand keys `ka` and `kb`. `first`: C = A B; else C += A B.
/// `last`: C in `out` type, else fp32 kept for the next chunk.
#[allow(clippy::too_many_arguments)]
fn chunk(p: &Params, t: &mut Tile, a: u64, lda: u32, b: u64, ldb: u32, tm: u32, tn: u32,
         ka: u64, kb: u64, kx: u64, first: bool, last: bool, out: u32) {
    let dt = p.dtype;
    let nbn = tn / p.bn;
    let ks = if p.ks == 0 || p.ks > p.kc { p.kc } else { p.ks };
    let passes = p.kc / ks;
    for i in 0..(tm / p.bm) {
        for j in 0..nbn {
          for s in 0..passes {
            let first = first && s == 0;
            let last = last && s + 1 == passes;
            let blk = (i * nbn + j) as usize;
            let at = t.c + blk as u64 * t.blk;
            let aa = a + nb(dt, (i * p.bm) as u64 * lda as u64) + nb(dt, (s * ks) as u64);
            let bb = b + nb(p.bdtype, (j * p.bn) as u64) + nb(p.bdtype, (s * ks) as u64 * ldb as u64);
            let mut mm = desc::matmul(sm::PE_ATLAS, range(at, t.blk), aa, bb, p.bm, p.bn, ks, p.dtype)
                .types(p.dtype, p.bdtype, if last { out } else { desc::DT_F32 })
                .chain(!first, !last);
            mm.args.lda = lda as u16;
            mm.args.ldb = ldb as u16;
            mm.args.ldc = p.bn as u16;
            let kx = if kx == 0 { ka } else { kx };
            if first {
                let mm = mm.with_deps([ka, kb, kx]);
                unsafe { insn::invoke(mm.addr()) };
            } else {
                let mm = mm.with_deps([ka, kb, kx, k(at, t.v[blk])]);
                unsafe { insn::invoke(mm.addr()) };
            }
            t.v[blk] += 1;
          }
        }
    }
}

/// The key of the tile's last block: the Atlas runs a tile's blocks in
/// order, so it completes last.
fn last_key(t: &Tile, blocks: usize) -> u64 {
    k(t.c + (blocks - 1) as u64 * t.blk, t.v[blocks - 1])
}

/// Waits for the last version of every block of the tile.
fn wait_tile(t: &Tile, blocks: usize) {
    for i in 0..blocks {
        if t.v[i] > 0 {
            insn::wait(k(t.c + i as u64 * t.blk, t.v[i]));
        }
    }
}

/// An opaque Muon task on core `w` that writes `out` and waits for `deps`.
fn muon_task<const N: usize>(w: u32, src: u64, out: u64, ops: u32, bin: u32, bout: u32, deps: [u64; N]) {
    let op = OpaqueArgs { src, ops, bytes_in: bin, bytes_out: bout, latency: 0 };
    let t = desc::muon(sm::PE_MUON0 + w as u16, range(out, bout as u64), &op).with_deps(deps);
    unsafe { insn::invoke(t.addr()) };
}

fn gemm(p: &Params) {
    let (ob, cb) = (base(p.opmem), base(p.accmem));
    let cb = if p.opmem == p.accmem { cb + (512 << 10) } else { cb };
    let hbm = insn::prefix() | sm::HBM;
    let sa = nb(p.dtype, (p.tm * p.kc) as u64);
    let sb = nb(p.bdtype, (p.kc * p.tn) as u64);
    let stage_a = [ob, ob + sa];
    let stage_b = [ob + 2 * sa, ob + 2 * sa + sb];
    let mut va = [0u64; 2];
    let mut vb = [0u64; 2];
    // Keys of the matmuls that read each stage last (the DMA into the stage
    // waits for them).
    let mut readers = [[0u64; MAXB]; 2];
    let blocks = ((p.tm / p.bm) * (p.tn / p.bn)) as usize;
    let blk = (p.bm * p.bn * 4) as u64;
    let ct = blocks as u64 * blk;
    let mut tiles = [Tile { c: cb, blk, v: [0; MAXB] }, Tile { c: cb + ct, blk, v: [0; MAXB] }];
    let out = smem_out();
    let mut vout = [0u64; 2];
    // A tile in a separate accumulator (tmem) drains to HBM by DMA once its
    // last pass is done; the tile two later waits for it before reusing
    // the slot. Each block's bf16 C (bm * bn * 2 B) goes to its own range.
    let drain = p.accmem == 1 && p.opmem != p.accmem;
    let cout = hbm + (128 << 20);
    let mut vd = [[0u64; MAXB]; 2];
    let chunks = p.k / p.kc;
    let mut g = 0usize;
    let mut tile_no = 0usize;
    let mut nbg = 0u64;
    insn::mark(0);
    for _ti in 0..(p.m / p.tm) {
        for _tj in 0..(p.n / p.tn) {
            let tb = tile_no % 2;
            // The tile buffer's epilogue from two tiles ago has read it.
            let ntiles = ((p.m / p.tm) * (p.n / p.tn)) as u64;
            let now = (tile_no as u64 + 1) * p.bg as u64 / ntiles - tile_no as u64 * p.bg as u64 / ntiles;
            for w in 0..p.cores {
                for _ in 0..now {
                    let (src, out) = bg_region(w);
                    muon_task(w, src, out, p.ops, p.bytes_in, p.bytes_out, []);
                }
            }
            nbg += now;
            if p.epi_ops > 0 && vout[tb] > 0 {
                insn::wait(k(out[tb], vout[tb]));
                insn::wait(k(out[tb] + (p.tm * p.tn) as u64, vout[tb]));
            }
            if drain {
                for i in 0..blocks {
                    if vd[tb][i] > 0 {
                        insn::wait(k(cout + tb as u64 * ct + i as u64 * blk, vd[tb][i]));
                    }
                }
            }
            for c in 0..chunks {
                let s = g % 2;
                for &r in readers[s].iter().take(blocks) {
                    if r != 0 {
                        insn::wait(r);
                    }
                }
                let la = desc::dma(sm::PE_DMA, range(stage_a[s], sa), hbm, stage_a[s], sa);
                unsafe { insn::invoke(la.addr()) };
                va[s] += 1;
                let lb = desc::dma(sm::PE_DMA, range(stage_b[s], sb), hbm + (64 << 20), stage_b[s], sb);
                unsafe { insn::invoke(lb.addr()) };
                vb[s] += 1;
                let t = &mut tiles[tb];
                chunk(p, t, stage_a[s], p.kc, stage_b[s], p.tn, p.tm, p.tn,
                      k(stage_a[s], va[s]), k(stage_b[s], vb[s]), 0, c == 0, c + 1 == chunks, desc::DT_BF16);
                for i in 0..blocks {
                    readers[s][i] = k(t.c + i as u64 * t.blk, t.v[i]);
                }
                g += 1;
            }
            if p.epi_ops > 0 {
                let t = &tiles[tb];
                let done = last_key(t, blocks);
                let half = (p.tm * p.tn) as u64 * 2 / 2;
                for w in 0..2u32 {
                    muon_task(w, t.c + w as u64 * ct / 2, out[tb] + w as u64 * half,
                              p.epi_ops / 2, (ct / 2) as u32, half as u32, [done]);
                }
                vout[tb] += 1;
            }
            if drain {
                let t = &tiles[tb];
                let cb_ = (p.bm * p.bn * 2) as u64;
                for i in 0..blocks {
                    let to = cout + tb as u64 * ct + i as u64 * blk;
                    let src = t.c + i as u64 * t.blk;
                    let d = desc::dma(sm::PE_DMA, range(to, cb_), src, to, cb_)
                        .with_deps([k(src, t.v[i])]);
                    unsafe { insn::invoke(d.addr()) };
                    vd[tb][i] += 1;
                }
            }
            tile_no += 1;
        }
    }
    for tb in 0..2 {
        wait_tile(&tiles[tb], blocks);
        if drain {
            for i in 0..blocks {
                if vd[tb][i] > 0 {
                    insn::wait(k(cout + tb as u64 * ct + i as u64 * blk, vd[tb][i]));
                }
            }
        }
        if vout[tb] > 0 {
            insn::wait(k(out[tb], vout[tb]));
            insn::wait(k(out[tb] + (p.tm * p.tn) as u64, vout[tb]));
        }
    }
    if nbg > 0 {
        for w in 0..p.cores {
            insn::wait(k(bg_region(w).1, nbg));
        }
    }
    insn::mark(1);
}

/// Core `w`'s background source and destination in the smem (256 KiB up:
/// above the GEMM stages, below its accumulators).
fn bg_region(w: u32) -> (u64, u64) {
    let s = base(0) + (256 << 10) + w as u64 * (128 << 10);
    (s, s + (64 << 10))
}

/// Two output buffers in the top quarter of the smem.
fn smem_out() -> [u64; 2] {
    let s = base(0) + (768 << 10);
    [s, s + (128 << 10)]
}

fn muon(p: &Params) {
    let m = base(p.mmem);
    insn::mark(0);
    for w in 0..p.cores {
        let src = m + w as u64 * (256 << 10);
        let out = src + (128 << 10);
        for _ in 0..p.tasks {
            muon_task(w, src, out, p.ops, p.bytes_in, p.bytes_out, []);
        }
    }
    for w in 0..p.cores {
        let out = m + w as u64 * (256 << 10) + (128 << 10);
        insn::wait(k(out, p.tasks as u64));
    }
    insn::mark(1);
}

fn attn(p: &Params) {
    let es = esize(p.dtype);
    let d = p.d as u64;
    let (ob, cb) = (base(p.opmem), base(p.accmem));
    let cb = if p.opmem == p.accmem { cb + (512 << 10) } else { cb };
    let hbm = insn::prefix() | sm::HBM;
    // opmem: Q (tm x d), K^T (d x 128) x2, V (128 x d) x2, P (tm x 128) x2.
    let qr = p.tm as u64;
    let qsz = 128 * d * es;
    let q = ob;
    let qbytes = qr * d * es;
    let kt = [q + qsz, q + 2 * qsz];
    let vv = [q + 3 * qsz, q + 4 * qsz];
    let psz = qr * 128 * es;
    let pp = [q + 5 * qsz, q + 5 * qsz + psz];
    // accmem: S (tm x 128 fp32) x2, O (tm x d fp32).
    let blk_s = (p.bm * p.bn * 4) as u64;
    let nb_s = ((p.tm / p.bm) * (128 / p.bn)) as usize;
    let nb_o = ((p.tm / p.bm) * (p.d / p.bn)) as usize;
    let mut s_t = [
        Tile { c: cb, blk: blk_s, v: [0; MAXB] },
        Tile { c: cb + nb_s as u64 * blk_s, blk: blk_s, v: [0; MAXB] },
    ];
    let mut o_t = Tile { c: cb + 2 * nb_s as u64 * blk_s, blk: blk_s, v: [0; MAXB] };
    let (mut vq, mut vk, mut vvv, mut vp) = (0u64, [0u64; 2], [0u64; 2], [0u64; 2]);
    // Readers of K^T (the QK matmuls) and of V and P (the PV matmuls).
    let mut k_read = [[0u64; MAXB]; 2];
    let mut pv_read = [[0u64; MAXB]; 2];
    let ssz = qr * 128 * 4;
    let sm_ops = p.sm_ops * (qr as u32) * 128 / 2;
    insn::mark(0);
    for _qb in 0..p.qblocks {
        // Q for this block: after every QK of the block before.
        for s in 0..2 {
            for &r in k_read[s].iter().take(nb_s) {
                if r != 0 {
                    insn::wait(r);
                }
            }
        }
        let lq = desc::dma(sm::PE_DMA, range(q, qbytes), hbm, q, qbytes);
        unsafe { insn::invoke(lq.addr()) };
        vq += 1;
        let kq = k(q, vq);
        for j in 0..p.kvblocks as usize {
            let s = j % 2;
            // K^T and V into buffer s, after the matmuls of block j - 2.
            for &r in k_read[s].iter().take(nb_s) {
                if r != 0 {
                    insn::wait(r);
                }
            }
            for &r in pv_read[s].iter().take(nb_o) {
                if r != 0 {
                    insn::wait(r);
                }
            }
            let lk = desc::dma(sm::PE_DMA, range(kt[s], qsz), hbm + (64 << 20), kt[s], qsz);
            unsafe { insn::invoke(lk.addr()) };
            vk[s] += 1;
            let lv = desc::dma(sm::PE_DMA, range(vv[s], qsz), hbm + (128 << 20), vv[s], qsz);
            unsafe { insn::invoke(lv.addr()) };
            vvv[s] += 1;
            // S_j = Q K_j^T into S buffer s (its softmax of block j - 2 has
            // read it: that softmax wrote P s, which PV j - 2 waited for).
            let chunks = p.d / p.kc;
            for c in 0..chunks {
                let off = (c * p.kc) as u64;
                let t = &mut s_t[s];
                chunk(p, t, q + off * es, p.d, kt[s] + off * 128 * es, 128, p.tm, 128,
                      kq, k(kt[s], vk[s]), 0, c == 0, c + 1 == chunks, desc::DT_F32);
            }
            for i in 0..nb_s {
                k_read[s][i] = k(s_t[s].c + i as u64 * blk_s, s_t[s].v[i]);
            }
            // Softmax: each core half the rows of S, P into buffer s.
            let s_done = last_key(&s_t[s], nb_s);
            for w in 0..2u32 {
                let half = (psz / 2) as u32;
                muon_task(w, s_t[s].c + w as u64 * ssz / 2, pp[s] + w as u64 * psz / 2,
                          sm_ops, (ssz / 2) as u32, half, [s_done]);
            }
            vp[s] += 1;
            // O += P_j V_j.
            let kp0 = k(pp[s], vp[s]);
            let kp1 = k(pp[s] + psz / 2, vp[s]);
            let first_o = j == 0;
            let last_o = j + 1 == p.kvblocks as usize;
            let chunks = 128 / p.kc;
            for c in 0..chunks {
                let off = (c * p.kc) as u64;
                // P's two halves come from the two cores.
                chunk(p, &mut o_t, pp[s] + off * es, 128, vv[s] + off * d * es, p.d, p.tm, p.d,
                      kp0, k(vv[s], vvv[s]), kp1, first_o && c == 0, last_o && c + 1 == chunks, desc::DT_BF16);
            }
            for i in 0..nb_o {
                pv_read[s][i] = k(o_t.c + i as u64 * blk_s, o_t.v[i]);
            }
        }
    }
    wait_tile(&o_t, nb_o);
    insn::mark(1);
}

/// The SM program: one mode.
#[nu_program(node = sm, stack = 8192)]
fn memarch_sm(p: &Params) {
    let p = unsafe { core::ptr::read_volatile(p) };
    match p.mode {
        GEMM => gemm(&p),
        MUON => muon(&p),
        ATTN => attn(&p),
        _ => insn::trap(),
    }
}

/// The device: starts the SM program with the parameters and waits for it.
#[nu_program(node = root, stack = 4096)]
fn memarch(p: &Params) {
    let sync = root::prefix() | root::SYNC;
    let (copy, done) = (dst(sync, GRANULE), dst(sync + GRANULE, GRANULE));
    let args = unsafe { core::ptr::read_volatile(p) };
    insn::spawn(0, &memarch_sm, &args, copy, done);
    insn::wait(done.base);
}
