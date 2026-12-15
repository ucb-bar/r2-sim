//! The memarch kernels on one SM (inner-product Atlas, operands in smem,
//! partial sums in an accumulator beside Atlas), by `mode`:
//!   0  GEMM C (m x n) = A (m x k) B (k x n), with an optional Muon epilogue
//!      per finished tile (below).
//!   1  proj + QK^T of one attention head (`run_projqk`).
//!   2  Muon alone: gathers and scatters in smem (`run_muon`).
//!
//! GEMM:
//! Dataflow, per output tile of `tm` x `tn`, per k-chunk of `kc`:
//!   1. DMA:   the A chunk (tm x kc, row-major) and the B chunk (kc x tn,
//!             blocked: each 32-column block a contiguous kc x 32 array)
//!             from HBM into smem stage s (two stages: the next chunk loads
//!             while Atlas reads this one).
//!   2. Atlas: for each 32-column block of the tile, for each pass of `ks`
//!             k-steps: hold the ks x 32 B block in the PEs, stream the tm A
//!             rows past it, and add the 32-wide partial rows into the
//!             accumulator (fp32; bf16 on the tile's last pass).
//!   3. Out:   without an epilogue, the DMA copies the finished tile (bf16)
//!             from the accumulator to HBM. With one (`epi_ops` > 0) the tile
//!             stays fp32 and the two Muon cores each process half of it
//!             (`epi_out` bytes per tile) straight to HBM or, by `epi_dst`,
//!             into an smem buffer that stays (a next matmul's operand).
//!             Muon reads the tile from the accumulator directly, or, with
//!             `epi_stage` (design B, whose accumulator Muon cannot reach),
//!             from an smem copy the DMA makes first.
//!             The tile two later reuses the accumulator slot once its data
//!             has left it (the drain, the staging copy, or Muon's reads).
//!
//! Element types: A `dtype`, B `bdtype` (bf16, fp8 or mxfp4); a mixed matmul
//! runs at the slower operand's rate.
#![no_std]
#![no_main]

use nu_abi::{desc, insn, nu_program, Dst};
use nu_soc::kernels::OpaqueLanesArgs;
use nu_soc::{dst, key, root, sm, GRANULE_SHIFT};

const GRANULE: u64 = 1 << GRANULE_SHIFT;
/// Atlas columns: one 32-column block of the tile per pass.
const BN: u32 = 32;
/// Column blocks of a tile at most (tn <= 512).
const MAXB: usize = 16;

/// The parameters of a run (host/run.py packs them in this order).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Params {
    pub dtype: u32,
    pub bdtype: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tm: u32,
    pub tn: u32,
    /// k-steps per DMA chunk.
    pub kc: u32,
    /// k-steps per Atlas pass (the depth of the B block held in the PEs).
    pub ks: u32,
    /// Epilogue: lane-ops per Muon core per tile (0: none).
    pub epi_ops: u32,
    /// Epilogue: output bytes per tile.
    pub epi_out: u32,
    /// Epilogue: 1 = DMA the fp32 tile into smem first (B), 0 = Muon reads
    /// the accumulator (C).
    pub epi_stage: u32,
    /// Epilogue buffers at this smem offset (0: right above the stages).
    pub epi_at: u32,
    /// Bytes between the lanes of one Muon read (write) access; 0:
    /// contiguous (SRAM macro arrays only).
    pub rd_pitch: u32,
    pub wr_pitch: u32,
    /// Epilogue output: 0 = straight to HBM, 1 = an smem buffer that stays
    /// there (the operand of a following matmul).
    pub epi_dst: u32,
    /// Bytes one Muon lane writes per access (0: its 4 B beat). A Muon that
    /// transposes a b x b block in its lanes writes each lane's row of the
    /// block at once: b x the output element bytes.
    pub wr_word: u32,
    /// 0: a GEMM (above). 1: proj + QK^T (`run_projqk`). 2: Muon only
    /// (`run_muon`).
    pub mode: u32,
    /// proj + QK^T: the query rows of the second matmul.
    pub m2: u32,
    /// proj + QK^T: tile slots of the accumulator (2 to 4), shared by both
    /// matmuls in issue order.
    pub nslots: u32,
    /// Muon only: the bytes its lanes gather from (scatter to) at random
    /// words; 0: contiguous.
    pub rd_span: u32,
    pub wr_span: u32,
    pub _pad: [u32; 2],
}
const _: () = assert!(core::mem::size_of::<Params>() == 96);

/// Bytes of `n` elements of type `dt` (mxfp4: 4 bits each plus one scale
/// byte per 32).
fn nb(dt: u32, n: u64) -> u64 {
    match dt {
        desc::DT_MXFP4 => n / 2 + n / 32,
        desc::DT_FP8 => n,
        _ => 2 * n,
    }
}

/// `bytes` at `at`, whole granules.
fn range(at: u64, bytes: u64) -> Dst {
    dst(at, bytes.max(1).div_ceil(GRANULE) * GRANULE)
}

/// `bytes` rounded up to whole granules.
fn up(bytes: u64) -> u64 {
    bytes.div_ceil(GRANULE) * GRANULE
}

/// An opaque Muon task on core `w`: `ops` lane-ops reading `bin` bytes at
/// `src`, writing `bout` bytes at `out`, its lanes `pitch` (read, write)
/// bytes apart and writing `wr_word` bytes each, after `deps`.
#[allow(clippy::too_many_arguments)]
fn muon(w: u32, src: u64, out: u64, ops: u32, bin: u64, bout: u64, pitch: (u32, u32), wr_word: u32, deps: [u64; 2]) {
    let op = OpaqueLanesArgs {
        src, ops, bytes_in: bin as u32, bytes_out: bout as u32, latency: 0, rd_pitch: pitch.0, wr_pitch: pitch.1,
        wr_word, rd_word: 0, wr_span: 0, rd_span: 0,
    };
    let t = desc::muon(sm::PE_MUON0 + w as u16, range(out, bout), &op).with_deps(deps);
    unsafe { insn::invoke(t.addr()) };
}

fn run_gemm(p: &Params) {
    let smem = insn::prefix() | sm::SMEM;
    let acc = insn::prefix() | sm::TMEM;
    let hbm = insn::prefix() | sm::HBM;
    let (a_hbm, b_hbm, c_hbm) = (hbm, hbm + (64 << 20), hbm + (128 << 20));

    // smem: two stages of the A and B chunks.
    let sa = nb(p.dtype, (p.tm * p.kc) as u64);
    let sb = nb(p.bdtype, (p.kc * p.tn) as u64);
    let a_st = [smem, smem + sa];
    let b_st = [smem + 2 * sa, smem + 2 * sa + sb];
    let (mut va, mut vb) = ([0u64; 2], [0u64; 2]);
    // The last matmul of each block that reads a stage (its next DMA waits).
    let mut readers = [[0u64; MAXB]; 2];

    // Accumulator: two tiles of `blocks` column blocks, tm x 32 fp32 each.
    let blocks = (p.tn / BN) as usize;
    let blk = (p.tm * BN * 4) as u64;
    let tile = blocks as u64 * blk;
    let mut v = [[0u64; MAXB]; 2];     // writes so far of each block, per slot
    let mut vd = [[0u64; MAXB]; 2];    // drains so far of each block, per slot
    let drained = |slot: usize, j: usize| c_hbm + slot as u64 * tile + j as u64 * blk;

    // Epilogue buffers in smem, above the stages: the staged fp32 tile (B)
    // and the output tile (epi_dst 1), two of each; each Muon core writes
    // one half.
    let epi = p.epi_ops > 0;
    let half_out = up(p.epi_out as u64 / 2);
    let e_at = if p.epi_at > 0 { smem + p.epi_at as u64 } else { smem + 2 * (sa + sb) };
    let e_in = [e_at, e_at + tile];
    let e_out = [e_in[1] + tile, e_in[1] + tile + 2 * half_out];
    let (mut vs, mut vo) = ([0u64; 2], [0u64; 2]);
    // Where Muon writes each slot's output: HBM, or the smem buffer.
    let o_at = if p.epi_dst == 0 { [drained(0, 0), drained(1, 0)] } else { e_out };

    let passes = p.kc / p.ks;
    let chunks = p.k / p.kc;
    let tiles = (p.m / p.tm) * (p.n / p.tn);
    let mut g = 0usize;
    insn::mark(0);
    for t in 0..tiles as usize {
        let slot = t % 2;
        let c0 = acc + slot as u64 * tile;
        // The slot's previous tile has left the accumulator: drained to HBM,
        // copied to smem (B), or read by Muon (C).
        if !epi {
            for j in 0..blocks {
                if vd[slot][j] > 0 {
                    insn::wait(key(drained(slot, j), vd[slot][j]));
                }
            }
        } else if p.epi_stage == 1 && vs[slot] > 0 {
            insn::wait(key(e_in[slot], vs[slot]));
        } else if p.epi_stage == 0 && vo[slot] > 0 {
            insn::wait(key(o_at[slot], vo[slot]));
            insn::wait(key(o_at[slot] + half_out, vo[slot]));
        }
        for c in 0..chunks {
            // 1. DMA the chunk into stage s once its last readers are done.
            let s = g % 2;
            for &r in readers[s].iter().take(blocks) {
                if r != 0 {
                    insn::wait(r);
                }
            }
            let la = desc::dma(sm::PE_DMA, range(a_st[s], sa), a_hbm, a_st[s], sa);
            unsafe { insn::invoke(la.addr()) };
            va[s] += 1;
            let lb = desc::dma(sm::PE_DMA, range(b_st[s], sb), b_hbm, b_st[s], sb);
            unsafe { insn::invoke(lb.addr()) };
            vb[s] += 1;
            let (ka, kb) = (key(a_st[s], va[s]), key(b_st[s], vb[s]));

            // 2. Atlas: every column block, every pass.
            for j in 0..blocks {
                let at = c0 + j as u64 * blk;
                for q in 0..passes {
                    let first = c == 0 && q == 0;
                    let last = c + 1 == chunks && q + 1 == passes;
                    let aa = a_st[s] + nb(p.dtype, (q * p.ks) as u64);
                    let bb = b_st[s] + nb(p.bdtype, (j as u32 * BN * p.kc) as u64)
                        + nb(p.bdtype, (q * p.ks * BN) as u64);
                    let out_t = if last && !epi { desc::DT_BF16 } else { desc::DT_F32 };
                    let mut mm = desc::matmul(sm::PE_ATLAS, range(at, blk), aa, bb, p.tm, BN, p.ks, p.dtype)
                        .types(p.dtype, p.bdtype, out_t)
                        .chain(!first, !last);
                    mm.args.lda = p.kc as u16;
                    mm.args.ldb = BN as u16;
                    mm.args.ldc = BN as u16;
                    if first {
                        let mm = mm.with_deps([ka, kb]);
                        unsafe { insn::invoke(mm.addr()) };
                    } else {
                        let mm = mm.with_deps([ka, kb, key(at, v[slot][j])]);
                        unsafe { insn::invoke(mm.addr()) };
                    }
                    v[slot][j] += 1;
                }
                readers[s][j] = key(at, v[slot][j]);
            }
            g += 1;
        }
        // 3. Out. Atlas runs the blocks in order: the last one done = all done.
        let done = key(c0 + (blocks - 1) as u64 * blk, v[slot][blocks - 1]);
        if epi {
            // Keys of the slot's previous epilogue: Muon done with it (it has
            // read the staged tile and written its output).
            let (m0, m1) = if vo[slot] > 0 {
                (key(o_at[slot], vo[slot]), key(o_at[slot] + half_out, vo[slot]))
            } else {
                (done, done)
            };
            // Muon's source: the accumulator, or (B) its smem copy, made once
            // the previous Muon tasks have read the buffer.
            let (src, ready) = if p.epi_stage == 1 {
                let d = desc::dma(sm::PE_DMA1, range(e_in[slot], tile), c0, e_in[slot], tile).with_deps([done, m0, m1]);
                unsafe { insn::invoke(d.addr()) };
                vs[slot] += 1;
                (e_in[slot], key(e_in[slot], vs[slot]))
            } else {
                (c0, done)
            };
            // Muon writes the output once its previous write there is done.
            for w in 0..2u32 {
                muon(w, src + w as u64 * tile / 2, o_at[slot] + w as u64 * half_out, p.epi_ops,
                     tile / 2, p.epi_out as u64 / 2, (p.rd_pitch, p.wr_pitch), p.wr_word, [ready, m0]);
            }
            vo[slot] += 1;
        } else {
            // The DMA copies the finished tile (bf16, tm x 32 per block) to HBM.
            let cb = (p.tm * BN * 2) as u64;
            for j in 0..blocks {
                let (src, to) = (c0 + j as u64 * blk, drained(slot, j));
                let d = desc::dma(sm::PE_DMA, range(to, cb), src, to, cb).with_deps([key(src, v[slot][j])]);
                unsafe { insn::invoke(d.addr()) };
                vd[slot][j] += 1;
            }
        }
    }
    for slot in 0..2 {
        for j in 0..blocks {
            if vd[slot][j] > 0 {
                insn::wait(key(drained(slot, j), vd[slot][j]));
            }
        }
        if vo[slot] > 0 {
            insn::wait(key(o_at[slot], vo[slot]));
            insn::wait(key(o_at[slot] + half_out, vo[slot]));
        }
    }
    insn::mark(1);
}

/// Slots of the accumulator in proj + QK^T, at most.
const MAXS: usize = 4;

/// proj + QK^T, the start of attention for one head:
///   1. proj: K (m x tn) = X (m x k) W (k x tn), per tile tm x tn as the GEMM
///      (tn = the head dim d).
///   2. Muon: the finished K tile (fp32, in the accumulator; with `epi_stage`,
///      design B, first copied into smem by DMA1), requantized to
///      B's type and transposed into a K^T buffer in smem (d rows of tm kv
///      columns; two buffers), each core one half (`epi_*` as the GEMM's
///      transpose epilogue).
///   3. QK^T: per query tile of tm rows (m2 / tm of them), S (tm x tm) = Q (tm
///      x d) K^T (d x tm), Q chunks from HBM, K^T read from smem as Atlas's
///      stationary operand; S drained to HBM (bf16) by the DMA.
/// Proj t+1 is issued before the QK^T tiles of t, so Muon on tile t overlaps
/// proj t+1. Accumulator slots: with 2, both matmuls take them in issue
/// order; with 3 or 4, the S tiles alternate the last two slots (each held
/// until drained) and proj rotates over the others (each held until Muon has
/// read it; one is enough as Muon on t+1 runs during the QK^T tiles of t),
/// so neither waits on the other's slot.
fn run_projqk(p: &Params) {
    let smem = insn::prefix() | sm::SMEM;
    let acc = insn::prefix() | sm::TMEM;
    let hbm = insn::prefix() | sm::HBM;
    let (a_hbm, b_hbm, s_hbm, q_hbm) = (hbm, hbm + (64 << 20), hbm + (128 << 20), hbm + (192 << 20));
    let d = p.tn;

    // smem: two stages of the proj chunks, two of the Q chunks, two K^T buffers (epi_at).
    let sa = nb(p.dtype, (p.tm * p.kc) as u64);
    let sb = nb(p.bdtype, (p.kc * p.tn) as u64);
    let a_st = [smem, smem + sa];
    let b_st = [smem + 2 * sa, smem + 2 * sa + sb];
    let kc2 = if p.kc > d { d } else { p.kc };
    let ks2 = if p.ks > kc2 { kc2 } else { p.ks };
    let sq = nb(p.dtype, (p.tm * kc2) as u64);
    let q0 = smem + 2 * (sa + sb);
    let q_st = [q0, q0 + sq];
    let half_out = up(p.epi_out as u64 / 2);
    let x_at = if p.epi_at > 0 { smem + p.epi_at as u64 } else { q0 + 2 * sq };
    let xb = [x_at, x_at + 2 * half_out];
    let stg = [x_at + 4 * half_out, x_at + 4 * half_out + (p.tm * p.tn * 4) as u64];
    let mut vs = [0u64; 2];

    let blocks = (p.tn / BN) as usize;
    let blk = (p.tm * BN * 4) as u64;
    let tile = blocks as u64 * blk;
    let ns = p.nslots as usize;
    // Per slot: its writes per block; the keys its last occupant leaves on (none: 0).
    let mut v = [[0u64; MAXB]; MAXS];
    let mut free = [[0u64; MAXB]; MAXS];
    let mut nslot = 0usize;
    let (mut va, mut vb, mut vq, mut vx) = ([0u64; 2], [0u64; 2], [0u64; 2], [0u64; 2]);
    let mut readers = [[0u64; MAXB]; 2];    // last matmul reading each proj stage, per block
    let mut qread = [0u64; 2];               // last matmul reading each Q stage
    let mut xread = [0u64; 2];               // last matmul reading each K^T buffer
    let mut vd = [[0u64; MAXB]; MAXS];       // S drains per slot and block
    let (mut g, mut g2) = (0usize, 0usize);
    let tiles = (p.m / p.tm) as usize;
    let qtiles = (p.m2 / p.tm) as usize;

    // Takes the next slot of a proj (`proj`) or S tile once its last occupant has left.
    let (mut np, mut nq) = (0usize, 0usize);
    let mut take = |free: &mut [[u64; MAXB]; MAXS], proj: bool| -> usize {
        let s = if ns == 2 {
            nslot += 1;
            (nslot - 1) % 2
        } else if proj {
            np += 1;
            (np - 1) % (ns - 2)
        } else {
            nq += 1;
            ns - 2 + (nq - 1) % 2
        };
        for k in free[s].iter_mut() {
            if *k != 0 {
                insn::wait(*k);
                *k = 0;
            }
        }
        s
    };

    insn::mark(0);
    let mut t = 0usize;
    let mut proj_done = 0usize;
    while t < tiles {
        // Issue the proj tiles up to t + 1 (one ahead of the QK^T tiles of t).
        while proj_done < tiles && proj_done <= t + 1 {
            let slot = take(&mut free, true);
            let c0 = acc + slot as u64 * tile;
            for c in 0..(p.k / p.kc) {
                let s = g % 2;
                for &r in readers[s].iter().take(blocks) {
                    if r != 0 {
                        insn::wait(r);
                    }
                }
                let la = desc::dma(sm::PE_DMA, range(a_st[s], sa), a_hbm, a_st[s], sa);
                unsafe { insn::invoke(la.addr()) };
                va[s] += 1;
                let lb = desc::dma(sm::PE_DMA, range(b_st[s], sb), b_hbm, b_st[s], sb);
                unsafe { insn::invoke(lb.addr()) };
                vb[s] += 1;
                let (ka, kb) = (key(a_st[s], va[s]), key(b_st[s], vb[s]));
                for j in 0..blocks {
                    let at = c0 + j as u64 * blk;
                    for q in 0..p.kc / p.ks {
                        let first = c == 0 && q == 0;
                        let aa = a_st[s] + nb(p.dtype, (q * p.ks) as u64);
                        let bb = b_st[s] + nb(p.bdtype, (j as u32 * BN * p.kc) as u64)
                            + nb(p.bdtype, (q * p.ks * BN) as u64);
                        let mut mm = desc::matmul(sm::PE_ATLAS, range(at, blk), aa, bb, p.tm, BN, p.ks, p.dtype)
                            .types(p.dtype, p.bdtype, desc::DT_F32)
                            .chain(!first, true);
                        mm.args.lda = p.kc as u16;
                        mm.args.ldb = BN as u16;
                        mm.args.ldc = BN as u16;
                        if first {
                            unsafe { insn::invoke(mm.with_deps([ka, kb]).addr()) };
                        } else {
                            unsafe { insn::invoke(mm.with_deps([ka, kb, key(at, v[slot][j])]).addr()) };
                        }
                        v[slot][j] += 1;
                    }
                    readers[s][j] = key(at, v[slot][j]);
                }
                g += 1;
            }
            // Muon: requant + transpose into K^T buffer x, once the QK^T tiles
            // of the tile two back have read it.
            let done = key(c0 + (blocks - 1) as u64 * blk, v[slot][blocks - 1]);
            let x = proj_done % 2;
            let xfree = if xread[x] != 0 { xread[x] } else { done };
            // Muon's source: the accumulator, or (B) a smem copy made once
            // Muon has read that copy's previous tile.
            let (src, ready) = if p.epi_stage == 1 {
                let prev = if vx[x] > 0 { key(xb[x] + half_out, vx[x]) } else { done };
                let prev0 = if vx[x] > 0 { key(xb[x], vx[x]) } else { done };
                let dd = desc::dma(sm::PE_DMA1, range(stg[x], tile), c0, stg[x], tile).with_deps([done, prev0, prev]);
                unsafe { insn::invoke(dd.addr()) };
                vs[x] += 1;
                (stg[x], key(stg[x], vs[x]))
            } else {
                (c0, done)
            };
            for w in 0..2u32 {
                muon(w, src + w as u64 * tile / 2, xb[x] + w as u64 * half_out, p.epi_ops, tile / 2, half_out,
                     (p.rd_pitch, p.wr_pitch), p.wr_word, [ready, xfree]);
            }
            vx[x] += 1;
            if p.epi_stage == 1 {
                free[slot][0] = ready;
            } else {
                free[slot][0] = key(xb[x], vx[x]);
                free[slot][1] = key(xb[x] + half_out, vx[x]);
            }
            proj_done += 1;
        }

        // QK^T of tile t: S = Q K_t^T for every query tile.
        let x = t % 2;
        let (kx0, kx1) = (key(xb[x], vx[x]), key(xb[x] + half_out, vx[x]));
        // K_t^T is the vx[x]-th write of buffer x only if no later proj wrote it: proj runs one ahead, two buffers.
        for qt in 0..qtiles {
            let slot = take(&mut free, false);
            let c0 = acc + slot as u64 * tile;
            let q_src = q_hbm + (qt as u64) * sq;
            for c in 0..(d / kc2) {
                let s = g2 % 2;
                if qread[s] != 0 {
                    insn::wait(qread[s]);
                }
                let lq = desc::dma(sm::PE_DMA, range(q_st[s], sq), q_src, q_st[s], sq);
                unsafe { insn::invoke(lq.addr()) };
                vq[s] += 1;
                let kq = key(q_st[s], vq[s]);
                for j in 0..blocks {
                    let at = c0 + j as u64 * blk;
                    for q in 0..kc2 / ks2 {
                        let first = c == 0 && q == 0;
                        let last = c + 1 == d / kc2 && q + 1 == kc2 / ks2;
                        let aa = q_st[s] + nb(p.dtype, (q * ks2) as u64);
                        // K^T: d rows of tm columns; this pass's ks2 rows, column block j.
                        let bb = xb[x] + nb(p.bdtype, ((c * kc2 + q * ks2) * p.tm + j as u32 * BN) as u64);
                        let out_t = if last { desc::DT_BF16 } else { desc::DT_F32 };
                        let mut mm = desc::matmul(sm::PE_ATLAS, range(at, blk), aa, bb, p.tm, BN, ks2, p.dtype)
                            .types(p.dtype, p.bdtype, out_t)
                            .chain(!first, !last);
                        mm.args.lda = kc2 as u16;
                        mm.args.ldb = p.tm as u16;
                        mm.args.ldc = BN as u16;
                        if first {
                            unsafe { insn::invoke(mm.with_deps([kq, kx0, kx1]).addr()) };
                        } else {
                            unsafe { insn::invoke(mm.with_deps([kq, key(at, v[slot][j])]).addr()) };
                        }
                        v[slot][j] += 1;
                        qread[s] = key(at, v[slot][j]);
                    }
                }
                g2 += 1;
            }
            xread[x] = key(c0 + (blocks - 1) as u64 * blk, v[slot][blocks - 1]);
            // The DMA drains S (bf16) to HBM.
            let cb = (p.tm * BN * 2) as u64;
            for j in 0..blocks {
                let src = c0 + j as u64 * blk;
                let to = s_hbm + (slot * blocks + j) as u64 * blk;
                let dd = desc::dma(sm::PE_DMA1, range(to, cb), src, to, cb).with_deps([key(src, v[slot][j])]);
                unsafe { insn::invoke(dd.addr()) };
                vd[slot][j] += 1;
                free[slot][j] = key(to, vd[slot][j]);
            }
        }
        t += 1;
    }
    for s in 0..ns {
        for k in free[s].iter() {
            if *k != 0 {
                insn::wait(*k);
            }
        }
    }
    insn::mark(1);
}

/// Muon only: each core runs `m` independent tasks of `epi_ops` lane-ops,
/// reading and writing `epi_out` bytes in `wr_word`-byte lane words. Reads
/// gather at random words (rows of `rd_pitch` bytes when it is larger) of a
/// `rd_span`-byte table near smem 0 (contiguous from 256 KiB when 0); writes
/// scatter likewise (`wr_span`, `wr_pitch`; contiguous from 512 KiB when 0).
/// No Atlas, no DMA.
fn run_muon(p: &Params) {
    let smem = insn::prefix() | sm::SMEM;
    let bytes = p.epi_out;
    insn::mark(0);
    // Every task writes its own base (a scatter's one granule apart), so its key is version 1.
    let dst = |i: u32| if p.wr_span > 0 { smem + i as u64 * GRANULE } else { smem + (512 << 10) + (i * bytes) as u64 };
    for t in 0..p.m {
        for w in 0..2u32 {
            // A gather's base differs per task (one granule apart), so tasks draw different rows.
            let src = if p.rd_span > 0 { smem + (2 * t + w) as u64 * GRANULE } else { smem + (256 << 10) + (w * bytes) as u64 };
            let op = OpaqueLanesArgs {
                src, ops: p.epi_ops, bytes_in: bytes, bytes_out: bytes, latency: 0, rd_pitch: p.rd_pitch,
                wr_pitch: p.wr_pitch,
                wr_word: p.wr_word, rd_word: p.wr_word, wr_span: p.wr_span, rd_span: p.rd_span,
            };
            let task = desc::muon(sm::PE_MUON0 + w as u16, range(dst(2 * t + w), bytes as u64), &op);
            unsafe { insn::invoke(task.addr()) };
        }
    }
    for i in 0..2 * p.m {
        insn::wait(key(dst(i), 1));
    }
    insn::mark(1);
}

/// The SM program.
#[nu_program(node = sm, stack = 8192)]
fn gemm_sm(p: &Params) {
    let p = unsafe { core::ptr::read_volatile(p) };
    if p.mode == 1 {
        run_projqk(&p);
    } else if p.mode == 2 {
        run_muon(&p);
    } else {
        run_gemm(&p);
    }
}

/// The device: starts the SM program with the parameters and waits for it.
#[nu_program(node = root, stack = 4096)]
fn gemm(p: &Params) {
    let sync = root::prefix() | root::SYNC;
    let (copy, done) = (dst(sync, GRANULE), dst(sync + GRANULE, GRANULE));
    let args = unsafe { core::ptr::read_volatile(p) };
    insn::spawn(0, &gemm_sm, &args, copy, done);
    insn::wait(done.base);
}
