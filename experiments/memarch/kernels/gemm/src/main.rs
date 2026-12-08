//! gemm: C (m x n) = A (m x k) B (k x n) on one SM, the memarch GEMM
//! baseline (inner-product Atlas, operands in smem, partial sums in an
//! accumulator beside Atlas). The same GEMM as examples/memarch `gemm` mode,
//! without Muon, attention or background work.
//!
//! Dataflow, per output tile of `tm` x `tn`, per k-chunk of `kc`:
//!   1. DMA:   the A chunk (tm x kc) and the B chunk (kc x tn) from HBM into
//!             smem stage s (two stages: the next chunk loads while Atlas
//!             reads this one).
//!   2. Atlas: for each 32-column block of the tile, for each pass of `ks`
//!             k-steps: hold the ks x 32 B block in the PEs, stream the tm A
//!             rows past it, and add the 32-wide partial rows into the
//!             accumulator (fp32; bf16 on the tile's last pass).
//!   3. DMA:   the finished tile from the accumulator to HBM. The tile two
//!             later waits for it before reusing the slot.
//!
//! Element types: A `dtype`, B `bdtype` (bf16, fp8 or mxfp4); a mixed matmul
//! runs at the slower operand's rate.
#![no_std]
#![no_main]

use nu_abi::{desc, insn, nu_program, Dst};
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
}
const _: () = assert!(core::mem::size_of::<Params>() == 36);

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

    let passes = p.kc / p.ks;
    let chunks = p.k / p.kc;
    let tiles = (p.m / p.tm) * (p.n / p.tn);
    let mut g = 0usize;
    insn::mark(0);
    for t in 0..tiles as usize {
        let slot = t % 2;
        let c0 = acc + slot as u64 * tile;
        // The slot's previous tile has left for HBM.
        for j in 0..blocks {
            if vd[slot][j] > 0 {
                insn::wait(key(drained(slot, j), vd[slot][j]));
            }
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
                    let bb = b_st[s] + nb(p.bdtype, (j as u32 * BN) as u64)
                        + nb(p.bdtype, (q * p.ks) as u64 * p.tn as u64);
                    let mut mm = desc::matmul(sm::PE_ATLAS, range(at, blk), aa, bb, p.tm, BN, p.ks, p.dtype)
                        .types(p.dtype, p.bdtype, if last { desc::DT_BF16 } else { desc::DT_F32 })
                        .chain(!first, !last);
                    mm.args.lda = p.kc as u16;
                    mm.args.ldb = p.tn as u16;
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
        // 3. DMA the finished tile (bf16, tm x 32 per block) to HBM.
        let cb = (p.tm * BN * 2) as u64;
        for j in 0..blocks {
            let (src, to) = (c0 + j as u64 * blk, drained(slot, j));
            let d = desc::dma(sm::PE_DMA, range(to, cb), src, to, cb).with_deps([key(src, v[slot][j])]);
            unsafe { insn::invoke(d.addr()) };
            vd[slot][j] += 1;
        }
    }
    for slot in 0..2 {
        for j in 0..blocks {
            if vd[slot][j] > 0 {
                insn::wait(key(drained(slot, j), vd[slot][j]));
            }
        }
    }
    insn::mark(1);
}

/// The SM program.
#[nu_program(node = sm, stack = 8192)]
fn gemm_sm(p: &Params) {
    let p = unsafe { core::ptr::read_volatile(p) };
    run_gemm(&p);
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
