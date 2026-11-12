//! The dependency check (`Sim::set_check_deps`): a read whose last writer
//! is not a transitive predecessor of the reader through the declared
//! ordering is reported; reads ordered by keys, waits, joins, counters and
//! program order are not. One node of tests/common: a DMA engine from DRAM
//! to SMEM, an Atlas, a sync-only space.

mod common;

use common::{node, smem, sync, ver, Knobs, SMEM};
use nu_model::{Addr, Dep};
use sim_core::{Args, DepCheckReport, Descriptor, NuCtx};

/// A copy of 2 KiB from DRAM offset `src` into SMEM offset `dst`.
fn copy(n: &common::Node, src: u64, dst: u64) -> Descriptor {
    n.dma(src, dst, 2048)
}

/// A 32 x 32 bf16 matmul that reads A and B at SMEM 0 (2 KiB each, the
/// same bytes, row by row) and writes C at SMEM 0x8000.
fn reader(n: &common::Node, deps: Vec<Dep>) -> Descriptor {
    let mut d = n.matmul(smem(0x8000, 2048), deps, 32);
    if let Args::Matmul { a, b, .. } = &mut d.args {
        *a = Addr(SMEM);
        *b = Addr(SMEM);
    }
    d
}

/// A slow copy (64 KiB) into SMEM 0x10000: a program that waits for it
/// lets the small copies before it finish by timing.
fn slow(n: &common::Node) -> Descriptor {
    n.dma(0x40000, 0x10000, 64 << 10)
}

fn checked(s: &sim_core::Stats) -> &DepCheckReport {
    assert_eq!(s.fatal, None);
    s.dep_check.as_ref().expect("the check ran")
}

#[test]
fn a_read_without_its_dependency_is_reported() {
    // W writes SMEM [0, 512); the program waits for an unrelated slow copy
    // (W is done by then) and invokes R, which reads W's bytes without a
    // key on W.
    let n = node(Knobs::default());
    let (w, s, r) = (copy(&n, 0, 0), slow(&n), reader(&n, vec![]));
    let s_dst = s.dst;
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w).await;
        ctx.invoke(s).await;
        ctx.wait(s_dst.base, 1).await;
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!((d.read_after_write_pairs, d.overwritten_pairs), (1, 0));
    // A and B are the same 2 KiB, read twice (32 rows of 64 B each).
    assert_eq!(d.read_after_write_bytes, 4096);
    let f = &d.findings[0];
    assert_eq!(f.kind, "read_after_write");
    assert_eq!(f.first, (SMEM, SMEM + 64));
    assert!(
        f.reader.starts_with("task 2 ") && f.writer.starts_with("task 0 "),
        "{f:?}"
    );
}

#[test]
fn the_same_read_with_its_key_is_clean() {
    let n = node(Knobs::default());
    let w = copy(&n, 0, 0);
    let r = reader(&n, vec![ver(smem(0, 2048), 1)]);
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w).await;
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(d.unordered_pairs, 0);
}

#[test]
fn a_wait_on_the_wrong_version_is_reported_as_an_overwrite() {
    // W1 (version 1) and W2 (version 2) write the same bytes; R names
    // version 1 and reads after W2 has written (the program waited for
    // the slow copy): W1 is ordered, W2 is not.
    let n = node(Knobs::default());
    let (w1, w2, s) = (copy(&n, 0, 0), copy(&n, 0x1000, 0), slow(&n));
    let r = reader(&n, vec![ver(smem(0, 2048), 1)]);
    let s_dst = s.dst;
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w1).await;
        ctx.invoke(w2).await;
        ctx.invoke(s).await;
        ctx.wait(s_dst.base, 1).await;
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!((d.read_after_write_pairs, d.overwritten_pairs), (0, 1));
    assert_eq!(d.findings[0].kind, "overwritten");
    assert!(d.findings[0].writer.starts_with("task 1 "));
}

#[test]
fn a_chain_through_a_join_and_a_counter_is_clean() {
    // Join: W1 and W2 write the two halves of R1's input; a join on both
    // is R1's only key. Counter: the program waits for W3, increments a
    // counter (a versioned join, version 1), waits for W4, increments it
    // again (version 2); R2 names version 2 only. A version is assigned in
    // the order the owner accepts the increments, so version 2 follows
    // the program's wait for W3 as well.
    let n = node(Knobs::default());
    let (w1, w2) = (n.dma(0, 0, 1024), n.dma(0x400, 0x400, 1024));
    let join = Descriptor::join(
        sync(0),
        vec![ver(smem(0, 1024), 1), ver(smem(0x400, 1024), 1)],
    );
    let r1 = reader(&n, vec![Dep::Unversioned(sync(0).base)]);
    let (w3, w4) = (n.dma(0x800, 0, 1024), n.dma(0xc00, 0x400, 1024));
    let (c1, c2) = (
        Descriptor::join(sync(1), vec![]).versioned(),
        Descriptor::join(sync(1), vec![]).versioned(),
    );
    let mut r2 = reader(&n, vec![ver(sync(1), 2)]);
    r2.dst = smem(0x9000, 2048);
    let (s3, s4) = (smem(0, 1024), smem(0x400, 1024));
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w1).await;
        ctx.invoke(w2).await;
        ctx.invoke(join).await;
        let h = ctx.invoke(r1).await;
        ctx.wait(h.addr, h.version).await;
        ctx.invoke(w3).await;
        ctx.wait(s3.base, 2).await;
        ctx.invoke(c1).await;
        ctx.invoke(w4).await;
        ctx.wait(s4.base, 2).await;
        ctx.invoke(c2).await;
        let h = ctx.invoke(r2).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(d.unordered_pairs, 0, "{:?}", d.findings);
}

#[test]
fn a_program_store_read_by_a_task_after_it_is_clean_and_a_load_is_checked() {
    // The program stores R's input, then invokes R: program order. Then W
    // writes [0, 512) again, and the program loads it once after waiting
    // for W (clean) and once after waiting only for the slow copy (W done
    // by timing, but not ordered: reported).
    let n = node(Knobs::default());
    let r = reader(&n, vec![]);
    let w = copy(&n, 0, 0);
    let mut sim = n.sim;
    sim.set_functional(Box::new(func::Builtin::new()));
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.store(Addr(SMEM), vec![1; 2048]).await;
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
        ctx.invoke(w).await;
        ctx.wait(SMEM, 1).await;
        ctx.load(Addr(SMEM), 64).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(d.unordered_pairs, 0, "{:?}", d.findings);

    let n = node(Knobs::default());
    let (w, s) = (copy(&n, 0, 0), slow(&n));
    let s_dst2 = s.dst;
    let mut sim = n.sim;
    sim.set_functional(Box::new(func::Builtin::new()));
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w).await;
        ctx.invoke(s).await;
        ctx.wait(s_dst2.base, 1).await;
        ctx.load(Addr(SMEM), 64).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(d.read_after_write_pairs, 1);
    assert!(
        d.findings[0].reader.starts_with("program on"),
        "{:?}",
        d.findings
    );
}

#[test]
fn a_key_named_again_after_a_version_reset_waits_for_the_new_producer() {
    // Lifetime 1: W1 writes SMEM [0, 2 KiB) (version 1); R1 reads it with
    // the key. After a reset of the base, R2 names version 1 again before
    // W2, the second lifetime's version 1, is invoked: the tables keep
    // R2's key pending until W2 enters, so R2 follows W2, not W1. Without
    // the reset generation the check bound R2 to W1 and reported W2's
    // bytes as overwritten.
    let n = node(Knobs::default());
    let (w1, w2) = (copy(&n, 0, 0), copy(&n, 0x1000, 0));
    let r1 = reader(&n, vec![ver(smem(0, 2048), 1)]);
    let mut r2 = reader(&n, vec![ver(smem(0, 2048), 1)]);
    r2.dst = smem(0x9000, 2048);
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w1).await;
        let h = ctx.invoke(r1).await;
        ctx.wait(h.addr, h.version).await;
        ctx.vreset(SMEM).await;
        let h = ctx.invoke(r2).await;
        ctx.invoke(w2).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(d.unordered_pairs, 0, "{:?}", d.findings);
}

#[test]
fn a_key_of_an_earlier_epoch_reads_as_done_and_its_bytes_must_be_its_producers() {
    // W1 writes SMEM [0, 2 KiB) in epoch 1 (version (1, 1)); after an epoch
    // change to 2, W2 writes the same bytes (version (2, 1)) and the
    // program waits for it. R names (1, 1): the tables find a key of an
    // earlier epoch done and bind it to W1, but the bytes R reads are W2's
    // (ordered before R). Reported as `stale_key`, not as unordered.
    let n = node(Knobs::default());
    let (w1, w2) = (copy(&n, 0, 0), copy(&n, 0x1000, 0));
    let r = reader(
        &n,
        vec![ver(smem(0, 2048), (1 << nu_model::EPOCH_SHIFT) | 1)],
    );
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.set_epoch(1).await;
        let h = ctx.invoke(w1).await;
        ctx.wait(h.addr, h.version).await;
        ctx.set_epoch(2).await;
        let h = ctx.invoke(w2).await;
        ctx.wait(h.addr, h.version).await;
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(
        (d.unordered_pairs, d.stale_key_pairs),
        (0, 1),
        "{:?}",
        d.findings
    );
    let f = &d.findings[0];
    assert_eq!(f.kind, "stale_key");
    assert!(f.writer.starts_with("task 1 "), "{f:?}");
}

#[test]
fn a_reader_of_its_named_version_is_not_stale() {
    // R names version 1 and reads the bytes of its producer W1, the last
    // writer: not stale.
    let n = node(Knobs::default());
    let w1 = copy(&n, 0, 0);
    let r = reader(&n, vec![ver(smem(0, 2048), 1)]);
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        ctx.invoke(w1).await;
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    let d = checked(&s);
    assert_eq!(
        (d.unordered_pairs, d.stale_key_pairs),
        (0, 0),
        "{:?}",
        d.findings
    );
}

/// W1 copies `first` bytes and W2 then `second` bytes into SMEM 0 (one
/// base, two bounds: a rebind, versions 1 and 2); R reads SMEM [0, 2 KiB)
/// naming the versions `named`. The check's report.
fn rebind_case(first: u64, second: u64, named: &[u64]) -> DepCheckReport {
    let n = node(Knobs::default());
    let (w1, w2) = (n.dma(0, 0, first), n.dma(0x1000, 0, second));
    let r = reader(&n, named.iter().map(|&v| ver(smem(0, 2048), v)).collect());
    let mut sim = n.sim;
    sim.set_check_deps(true);
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        let h1 = ctx.invoke(w1).await;
        let h2 = ctx.invoke(w2).await;
        assert_eq!((h1.version, h2.version), (1, 2));
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    checked(&s).clone()
}

#[test]
fn a_rebind_is_not_a_reset_generation() {
    // Larger: W2 (2 KiB) wrote every byte R reads, so its key is enough.
    assert_eq!(rebind_case(1024, 2048, &[2]).unordered_pairs, 0);
    // Smaller: W1 is still the last writer of [1 KiB, 2 KiB); its key (of
    // the old bound) orders it, and without it the read is reported.
    assert_eq!(rebind_case(2048, 1024, &[1, 2]).unordered_pairs, 0);
    let d = rebind_case(2048, 1024, &[2]);
    assert_eq!((d.read_after_write_pairs, d.overwritten_pairs), (1, 0));
    assert!(
        d.findings[0].writer.starts_with("task 0 "),
        "{:?}",
        d.findings[0]
    );
}

#[test]
fn without_the_check_there_is_no_report() {
    let n = node(Knobs::default());
    let r = reader(&n, vec![]);
    let mut sim = n.sim;
    sim.spawn(n.nu, move |ctx: NuCtx| async move {
        let h = ctx.invoke(r).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    assert_eq!(s.fatal, None);
    assert!(s.dep_check.is_none());
}
