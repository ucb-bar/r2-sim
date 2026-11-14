//! The pool for data in flight into a node through a link (r2sim
//! spec Section 5.6, Rule S5.11): Little's law, the source latency, the
//! direction, the wait for room, loads, and a link without a rate.

use nu_model::{Addr, Range};
use sim_core::{build_config, Args, Built, Descriptor, NuCtx, ProfileRegistry, Stats};

/// A root with an HBM of latency `lat` and one SM whose data link to the
/// root has `link` keys; both have a DMA engine of 64 transfers.
fn node(lat: u64, link: &str) -> Built {
    let text = format!(
        "global:
  neutrino_granule: 512
  address: {{fields: [{{name: sm, bits: 2}}], offset_bits: 24}}
device:
  name: root
  fabric:
    - {{name: sbus}}
    - {{name: cbus, control: true}}
  memory:
    - {{name: hbm, type: dram, addr: [[0x100000, 0x200000]], bw_bytes: 1024, latency: {lat}, slave: $this.sbus}}
    - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
  compute:
    - {{name: dma, type: dma, inflight: 64, beat_bytes: 1024, master: $this.sbus}}
  neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
  children:
    - name: sm0
      fabric:
        - {{name: smsbus}}
        - {{name: smcbus, control: true}}
        - {{name: smsbus_to_sbus, topology: link, from: $this.smsbus, to: $parent.sbus, latency: 10{link}}}
        - {{name: smcbus_to_cbus, topology: link, from: $this.smcbus, to: $parent.cbus, bw_bytes: 128, control: true}}
      memory:
        - {{name: smem, type: scratch, addr: [[0x0, 0x40000]], bw_bytes: 1024, slave: [$this.smsbus]}}
        - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
      compute:
        - {{name: dma, type: dma, inflight: 64, beat_bytes: 1024, master: [$this.smsbus]}}
      neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
"
    );
    build_config(&text, ProfileRegistry::with_builtins()).expect("config")
}

/// `n` DMAs of `bytes` each on `pe`'s engine, from `src + i x bytes` to
/// `dst + i x bytes`, invoked at once by `nu`; waits for all.
fn copies(b: Built, nu: &str, pe: &str, src: u64, dst: u64, bytes: u64, n: u64) -> Stats {
    let who = b.nu(nu);
    let op = b.sim.profiles().lookup("dma").unwrap();
    let pe = b.pe(pe);
    let ds: Vec<Descriptor> = (0..n)
        .map(|i| Descriptor {
            opcode: op,
            pe: Some(pe),
            dst: Range::from_len(dst + i * bytes, bytes),
            versioned: true,
            untracked: false,
            dst_mask: nu_model::FULL_MASK,
            inferred_version: None,
            pc: None,
            call_path: Vec::new(),
            bytes: Vec::new(),
            deps: vec![],
            label: Some(i),
            args: Args::Dma {
                src: Addr(src + i * bytes),
                dst: Addr(dst + i * bytes),
                bytes,
                rows: None,
            },
        })
        .collect();
    let mut sim = b.sim;
    sim.set_timeline(true);
    sim.spawn(who, move |ctx: NuCtx| async move {
        let mut hs = Vec::new();
        for d in ds {
            let h = ctx.invoke(d).await;
            hs.push((h.addr, h.version));
        }
        for (a, v) in hs {
            ctx.wait(a, v).await;
        }
    });
    let s = sim.run();
    assert_eq!(s.fatal, None);
    assert!(s.unfinished.is_empty(), "{:?}", s.unfinished);
    s
}

/// 64 reads of 512 B from the HBM into sm0's SMEM by sm0's engine.
fn reads(lat: u64, link: &str) -> Stats {
    let b = node(lat, link);
    let (hbm, smem) = (b.memory("root.hbm").base, b.memory("root.sm0.smem").base);
    copies(b, "root.sm0", "root.sm0.dma", hbm, smem, 512, 64)
}

fn pool<'a>(s: &'a Stats, name: &str) -> &'a sim_core::ResourceStats {
    s.resources
        .iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("{name}"))
}

const POOL: &str = "root.sm0.smsbus_to_sbus.inflight";

/// The end time of one read alone (issue to completion).
fn one_read(lat: u64, link: &str) -> u64 {
    let b = node(lat, link);
    let (hbm, smem) = (b.memory("root.hbm").base, b.memory("root.sm0.smem").base);
    copies(b, "root.sm0", "root.sm0.dma", hbm, smem, 512, 1).end_time
}

/// Little's law on a pooled run of 64 reads of 512 B: the bytes per cycle
/// against the pool's bytes over the mean hold H (held byte-cycles per
/// byte read).
fn littles_law(s: &Stats, bytes: u64) -> (f64, f64) {
    let p = pool(s, POOL);
    let h = p.held_cycles / (64.0 * 512.0);
    (64.0 * 512.0 / s.end_time as f64, bytes as f64 / h)
}

#[test]
fn a_pool_limits_the_reads_to_its_bytes_over_their_round_trip() {
    // Little's law: a pool of 4 reads (2 KiB) and holds of H cycles (201:
    // the HBM's 200 and one cycle on the link) carry 2048 / H bytes per
    // cycle.
    let s = reads(200, ", bw_bytes: 1024, inflight_bytes: 2048");
    let (rate, want) = littles_law(&s, 2048);
    assert!((rate / want - 1.0).abs() < 0.03, "{rate} vs {want}");
    // The mean hold: at least the HBM's 200 cycles and the cycle on the
    // link, plus a few cycles where reads of one batch share the HBM port.
    let h = pool(&s, POOL).held_cycles / (64.0 * 512.0);
    assert!((201.0..205.0).contains(&h), "{h}");
    // Without the pool all 64 overlap: one HBM latency and 64 cycles on
    // the HBM port, against 16 holds.
    let free = reads(200, ", bw_bytes: 1024");
    assert!(
        free.end_time * 4 < s.end_time,
        "{} vs {}",
        free.end_time,
        s.end_time
    );
    let p = pool(&s, POOL);
    assert_eq!((p.size, p.peak), (2048, 2048));
    assert!(p.delay_cycles > 0);
}

#[test]
fn a_shorter_source_latency_gives_more_bandwidth_with_the_same_pool() {
    let link = ", bw_bytes: 1024, inflight_bytes: 2048";
    let (slow, fast) = (reads(400, link).end_time, reads(100, link).end_time);
    let (h_slow, h_fast) = (one_read(400, link), one_read(100, link));
    assert!(fast < slow, "{fast} vs {slow}");
    // Both at the pool's rate: the ratio of the end times is the ratio of
    // the round trips.
    let (r, want) = (fast as f64 / slow as f64, h_fast as f64 / h_slow as f64);
    assert!((r - want).abs() < 0.05, "{r} vs {want}");
}

#[test]
fn data_leaving_the_node_does_not_use_the_pool() {
    // The root's engine copies sm0's SMEM out to the HBM: the data crosses
    // the link out of sm0, so a pool of one read changes nothing.
    let run = |link: &str| {
        let b = node(200, link);
        let (hbm, smem) = (b.memory("root.hbm").base, b.memory("root.sm0.smem").base);
        copies(b, "root", "root.dma", smem, hbm, 512, 64)
    };
    let (with, without) = (
        run(", bw_bytes: 1024, inflight_bytes: 512"),
        run(", bw_bytes: 1024"),
    );
    assert_eq!(with.end_time, without.end_time);
    let p = pool(&with, POOL);
    assert_eq!((p.peak, p.held_cycles, p.delay_cycles), (0, 0.0, 0));
}

#[test]
fn a_chunk_that_does_not_fit_waits_and_holds_from_when_room_frees() {
    // A pool of one read; two reads issued together at 0. The first
    // read's request crosses the link (latency 10) and reaches the HBM at
    // 10 (the request leg, 2026-10-21); its first hop (the HBM port)
    // starts after the HBM's 200 cycles, at 210, and 512 B take one cycle
    // on the HBM port and on the link (1024 B/cycle; the root bus is
    // unlimited, no latency between them). It holds the pool from its
    // request crossing the link to the end of its window on the link:
    // [10, 211). The second's request crosses the link when the room
    // frees, at 211: its first hop starts the source latency (200) and the
    // request route from the link to the HBM (0 cycles) later, at 411, and
    // its hold starts at 211.
    let s = reads_n(200, ", bw_bytes: 1024, inflight_bytes: 512", 2);
    let (a, b) = (&s.tasks[0], &s.tasks[1]);
    assert_eq!((a.issue, b.issue), (Some(0), Some(0)));
    assert_eq!(a.chunks[0].start, 210);
    assert_eq!(b.chunks[0].start, 211 + 200);
    let p = pool(&s, POOL);
    assert_eq!(p.peak, 512);
    // The wait: the second read's first hop at 411 instead of 210.
    assert_eq!(p.delay_cycles, 201);
    // Held byte-cycles: 512 x 201 for each read.
    assert_eq!(p.held_cycles, 2.0 * 512.0 * 201.0);
}

/// `n` reads of 512 B from the HBM into sm0 with a timeline.
fn reads_n(lat: u64, link: &str, n: u64) -> Stats {
    let b = node(lat, link);
    let (hbm, smem) = (b.memory("root.hbm").base, b.memory("root.sm0.smem").base);
    copies(b, "root.sm0", "root.sm0.dma", hbm, smem, 512, n)
}

#[test]
fn a_load_through_the_link_uses_the_pool() {
    // sm0's Neutrino loads 512 B from the HBM: the data enters sm0 through
    // the link, so the load holds the pool.
    let b = node(200, ", bw_bytes: 1024, inflight_bytes: 512");
    let sm0 = b.nu("root.sm0");
    let hbm = b.memory("root.hbm").base;
    let mut sim = b.sim;
    sim.set_functional(Box::new(func::Builtin::new()));
    sim.spawn(sm0, move |ctx: NuCtx| async move {
        ctx.load(Addr(hbm), 512).await;
    });
    let s = sim.run();
    assert_eq!(s.fatal, None);
    let p = pool(&s, POOL);
    assert_eq!(p.peak, 512);
    assert!(p.held_cycles > 0.0);
}

#[test]
fn a_link_without_a_rate_ends_the_hold_at_the_next_rated_hop() {
    // The same pool on an unlimited link: the route keeps no resource for
    // the link, and the hold ends with the window on sm0's SMEM port (the
    // first rated hop after the link), which starts the link's 10 cycles
    // after the HBM port: holds of 211 cycles. The reads still run at the
    // pool's rate.
    let s = reads(200, ", inflight_bytes: 2048");
    let (rate, want) = littles_law(&s, 2048);
    assert!((rate / want - 1.0).abs() < 0.03, "{rate} vs {want}");
    let h = pool(&s, POOL).held_cycles / (64.0 * 512.0);
    assert!((211.0..215.0).contains(&h), "{h}");
    assert_eq!(pool(&s, POOL).peak, 2048);
}

#[test]
fn inflight_bytes_is_a_key_of_a_data_link() {
    let text = |fabric: &str| {
        format!(
            "global:
  neutrino_granule: 512
  address: {{fields: [{{name: sm, bits: 2}}], offset_bits: 24}}
device:
  name: root
  fabric:
    - {{name: sbus{fabric}}}
    - {{name: cbus, control: true}}
  memory:
    - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
  neutrino: {{c_invoke: 0}}
"
        )
    };
    let e = build_config(
        &text(", inflight_bytes: 512"),
        ProfileRegistry::with_builtins(),
    )
    .err()
    .unwrap()
    .0;
    assert!(e.contains("inflight_bytes is a key of a data link"), "{e}");
    let e = build_config(
        &node_text_err(", inflight_bytes: 512, control: true"),
        ProfileRegistry::with_builtins(),
    )
    .err()
    .unwrap()
    .0;
    assert!(e.contains("inflight_bytes"), "{e}");
}

/// A node whose control link gets `extra` keys.
fn node_text_err(extra: &str) -> String {
    format!(
        "global:
  neutrino_granule: 512
  address: {{fields: [{{name: sm, bits: 2}}], offset_bits: 24}}
device:
  name: root
  fabric:
    - {{name: sbus}}
    - {{name: cbus, control: true}}
  memory:
    - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
  neutrino: {{c_invoke: 0}}
  children:
    - name: sm0
      fabric:
        - {{name: smsbus}}
        - {{name: smcbus, control: true}}
        - {{name: smsbus_to_sbus, topology: link, from: $this.smsbus, to: $parent.sbus}}
        - {{name: smcbus_to_cbus, topology: link, from: $this.smcbus, to: $parent.cbus{extra}}}
      memory:
        - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
      neutrino: {{c_invoke: 0}}
"
    )
}

#[test]
fn a_round_trip_hold_runs_from_the_request_leaving_the_engine_to_the_data_arriving() {
    // The same two reads with the pool's hold over the round trip. The
    // first read's request leaves sm0's engine at its issue, 0; the data
    // leaves the HBM port at 211 and crosses the link (10 cycles): it
    // arrives at the engine at 221. Hold [0, 221), 20 cycles more than the
    // link's [10, 211): the request's trip over the link and the data's.
    // The second read's request leaves when the room frees, at 221: its
    // first hop starts the request's 10 cycles and the HBM's 200 later, at
    // 431, and it holds [221, 442).
    let s = reads_n(
        200,
        ", bw_bytes: 1024, inflight_bytes: 512, inflight_hold: round_trip",
        2,
    );
    let (a, b) = (&s.tasks[0], &s.tasks[1]);
    assert_eq!(a.chunks[0].start, 210);
    assert_eq!(b.chunks[0].start, 221 + 10 + 200);
    let p = pool(&s, POOL);
    assert_eq!(p.peak, 512);
    assert_eq!(p.delay_cycles, 431 - 210);
    assert_eq!(p.held_cycles, 2.0 * 512.0 * 221.0);
    // The default hold is the link's (as `inflight_hold: link`).
    let link = reads_n(
        200,
        ", bw_bytes: 1024, inflight_bytes: 512, inflight_hold: link",
        2,
    );
    assert_eq!(pool(&link, POOL).held_cycles, 2.0 * 512.0 * 201.0);
}

#[test]
fn a_round_trip_load_holds_from_its_request_to_its_data() {
    // sm0's Neutrino loads 512 B from the HBM: the request takes the link's
    // 10 cycles, the HBM 200, the data 8 cycles on the HBM port and the
    // link (the Neutrino's beat of 64 B) and the link's 10 back: a hold of
    // 228 cycles from the load's issue.
    let b = node(
        200,
        ", bw_bytes: 1024, inflight_bytes: 512, inflight_hold: round_trip",
    );
    let sm0 = b.nu("root.sm0");
    let hbm = b.memory("root.hbm").base;
    let mut sim = b.sim;
    sim.set_functional(Box::new(func::Builtin::new()));
    sim.spawn(sm0, move |ctx: NuCtx| async move {
        ctx.load(Addr(hbm), 512).await;
    });
    let s = sim.run();
    assert_eq!(s.fatal, None);
    assert_eq!(pool(&s, POOL).held_cycles, 512.0 * 228.0);
}

/// A root with an L2 (a scratch of latency `l2`, 4096 B/cycle) and one gpc
/// whose data link to the root (latency 20, no rate) has the pool
/// `pool` (bytes, round trip) with a tail of `tail` cycles; the gpc has
/// four SMs, each with an SMEM, a link of 1024 B/cycle and latency 10 to
/// the gpc's bus, and a DMA engine of latency 50 and 64 transfers.
fn gpc(l2: u64, pool: u64, tail: u64) -> Built {
    gpc_with(l2, pool, tail, "round_trip", None)
}

/// [`gpc`] with the pool's hold `hold`; with `dram` (its latency), the L2
/// is two slices that cache an HBM of two channels of 4096 B/cycle, and the
/// root has a DMA engine for the cache's write-backs.
fn gpc_with(l2: u64, pool: u64, tail: u64, hold: &str, dram: Option<u64>) -> Built {
    // The cache's write-backs take an engine of the root.
    let root_compute = match dram {
        None => "",
        Some(_) => "  compute:\n    - {name: dma, type: dma, latency: 4, master: [$this.sbus]}\n",
    };
    let root_memory = match dram {
        None => format!(
            "    - {{name: l2, type: scratch, addr: [[0x100000, 0x200000]], bw_bytes: 4096, latency: {l2}, slave: $this.sbus}}"
        ),
        Some(lat) => format!(
            "    - {{name: l2, type: scratch, addr: [[0x100000, 0x200000]], banks: 2, bw_bytes: 4096, latency: {l2}, slave: $this.sbus,
       cache: {{of: $this.hbm, line_bytes: 256}}}}
    - {{name: hbm, type: dram, addr: [[0x400000, 0x800000]], banks: 2, bw_bytes: 4096, latency: {lat}, slave: $this.sbus}}"
        ),
    };
    let sm = |i: u32| {
        format!(
            "        - name: sm{i}
          fabric:
            - {{name: smsbus}}
            - {{name: smcbus, control: true}}
            - {{name: smsbus_to_clsbus, topology: link, from: $this.smsbus, to: $parent.clsbus, bw_bytes: 1024, latency: 10}}
            - {{name: smcbus_to_clcbus, topology: link, from: $this.smcbus, to: $parent.clcbus, bw_bytes: 128, control: true}}
          memory:
            - {{name: smem, type: scratch, addr: [[0x0, 0x40000]], bw_bytes: 1024, slave: [$this.smsbus]}}
            - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
          compute:
            - {{name: dma, type: dma, latency: 50, inflight: 64, beat_bytes: 1024, master: [$this.smsbus]}}
          neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
"
        )
    };
    let text = format!(
        "global:
  neutrino_granule: 512
  address: {{fields: [{{name: gpc, bits: 2}}, {{name: sm, bits: 3}}], offset_bits: 24}}
device:
  name: root
  fabric:
    - {{name: sbus}}
    - {{name: cbus, control: true}}
  memory:
{root_memory}
    - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
{root_compute}  neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
  children:
    - name: gpc0
      fabric:
        - {{name: clsbus}}
        - {{name: clcbus, control: true}}
        - {{name: clsbus_to_sbus, topology: link, from: $this.clsbus, to: $parent.sbus, latency: 20, inflight_bytes: {pool}, inflight_hold: {hold}, inflight_tail: {tail}}}
        - {{name: clcbus_to_cbus, topology: link, from: $this.clcbus, to: $parent.cbus, bw_bytes: 128, control: true}}
      memory:
        - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
      neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
      children:
{}{}{}{}",
        sm(0),
        sm(1),
        sm(2),
        sm(3)
    );
    build_config(&text, ProfileRegistry::with_builtins()).expect("config")
}

const GPC_POOL: &str = "root.gpc0.clsbus_to_sbus.inflight";

/// `n` reads of 1 KiB from the L2 into each SM's SMEM by its engine, all
/// issued at once, with a pool tail of `tail`; the run and the bytes read.
fn gpc_reads(l2: u64, pool: u64, tail: u64, n: u64) -> (Stats, u64) {
    gpc_reads_of(gpc(l2, pool, tail), "root.l2", n)
}

/// `n` reads of 1 KiB from memory `mem` of `b` into each SM's SMEM by its
/// engine, all issued at once; the run and the bytes read.
fn gpc_reads_of(b: Built, mem: &str, n: u64) -> (Stats, u64) {
    let l2_base = b.memory(mem).base;
    let op = b.sim.profiles().lookup("dma").unwrap();
    let mut work = Vec::new();
    for i in 0..4u64 {
        let (who, pe) = (
            b.nu(&format!("root.gpc0.sm{i}")),
            b.pe(&format!("root.gpc0.sm{i}.dma")),
        );
        let smem = b.memory(&format!("root.gpc0.sm{i}.smem")).base;
        let ds: Vec<Descriptor> = (0..n)
            .map(|j| Descriptor {
                opcode: op,
                pe: Some(pe),
                dst: Range::from_len(smem + j * 1024, 1024),
                versioned: true,
                untracked: false,
                dst_mask: nu_model::FULL_MASK,
                inferred_version: None,
                pc: None,
                call_path: Vec::new(),
                bytes: Vec::new(),
                deps: vec![],
                label: None,
                args: Args::Dma {
                    src: Addr(l2_base + (i * n + j) * 1024),
                    dst: Addr(smem + j * 1024),
                    bytes: 1024,
                    rows: None,
                },
            })
            .collect();
        work.push((who, ds));
    }
    let mut sim = b.sim;
    for (who, ds) in work {
        sim.spawn(who, move |ctx: NuCtx| async move {
            let mut hs = Vec::new();
            for d in ds {
                let h = ctx.invoke(d).await;
                hs.push((h.addr, h.version));
            }
            for (a, v) in hs {
                ctx.wait(a, v).await;
            }
        });
    }
    let s = sim.run();
    assert_eq!(s.fatal, None);
    (s, 4 * n * 1024)
}

/// The hold of one 1 KiB read alone with a pool tail of `tail`, in cycles.
fn gpc_hold(l2: u64, tail: u64) -> f64 {
    let (s, bytes) = gpc_reads(l2, 4096, tail, 1);
    // Four reads, one per SM, each alone on its SM; the pool of 4 KiB holds
    // all four at once.
    pool(&s, GPC_POOL).held_cycles / bytes as f64
}

#[test]
fn a_gpc_with_a_round_trip_pool_reads_its_bytes_over_its_round_trip() {
    // The uncontended hold of an SM's 1 KiB read: the request's trip from
    // the SM to the L2 (10 + 20), the L2's latency, the gpc link back (20,
    // no rate), the data's cycle on the SM link (the cycle on the L2 port
    // overlaps it) and the SM link's 10 to the engine: L2 + 61. The
    // engine's latency (50) is before the request leaves and is not held.
    let (h100, h300) = (gpc_hold(100, 0), gpc_hold(300, 0));
    assert_eq!((h100, h300), (161.0, 361.0));
    // 64 reads per SM through a pool of 8 KiB: the gpc reads 8 KiB per
    // hold, within a few percent.
    let rate = |l2: u64| {
        let (s, bytes) = gpc_reads(l2, 8192, 0, 64);
        bytes as f64 / s.end_time as f64
    };
    let (r100, r300) = (rate(100), rate(300));
    for (r, h) in [(r100, h100), (r300, h300)] {
        let want = 8192.0 / h;
        assert!((r / want - 1.0).abs() < 0.05, "{r} vs {want}");
    }
    // A longer L2 latency gives the lower rate.
    assert!(r300 < r100 * 0.5, "{r300} vs {r100}");
}

#[test]
fn a_pool_tail_extends_the_round_trip_hold_to_the_data_s_use() {
    // A tail of 40 cycles: the uncontended hold is L2 + 61 + 40, and the
    // data's arrival (the read's end) does not move.
    assert_eq!(gpc_hold(100, 40), 201.0);
    let end = |tail| gpc_reads(100, 4096, tail, 1).0.tasks[0].complete;
    assert_eq!(end(0), end(40));
    // 64 reads per SM through a pool of 8 KiB: the gpc reads 8 KiB per
    // hold of 201 cycles, within a few percent, and slower than without
    // the tail.
    let rate = |tail: u64| {
        let (s, bytes) = gpc_reads(100, 8192, tail, 64);
        bytes as f64 / s.end_time as f64
    };
    let (r0, r40) = (rate(0), rate(40));
    let want = 8192.0 / 201.0;
    assert!((r40 / want - 1.0).abs() < 0.05, "{r40} vs {want}");
    assert!(r40 < r0, "{r40} vs {r0}");
}

#[test]
fn a_round_trip_hit_pool_holds_a_miss_as_a_hit() {
    // An L2 of latency 100 that caches an HBM of latency 400 (300 more):
    // 64 reads of 1 KiB per SM through a pool of 8 KiB, every line a miss
    // (cold), against the same reads from the L2 itself. A round-trip
    // pool holds a miss's bytes through the HBM's latency; a
    // `round_trip_hit` pool holds them for a hit's round trip, so the miss
    // stream reads at about the hit rate.
    let rate = |hold: &str, mem: &str| {
        let b = gpc_with(100, 8192, 0, hold, Some(400));
        let (s, bytes) = gpc_reads_of(b, mem, 64);
        if mem == "root.hbm" {
            let k = s.caches[0].counts;
            assert_eq!((k.read_hits, k.read_misses), (0, 4 * 64 * 4));
        }
        bytes as f64 / s.end_time as f64
    };
    let hit = rate("round_trip", "root.l2");
    // The hit stream does not change with the hold.
    assert_eq!(rate("round_trip_hit", "root.l2"), hit);
    let (old, new) = (
        rate("round_trip", "root.hbm"),
        rate("round_trip_hit", "root.hbm"),
    );
    assert!(old < 0.6 * hit, "{old} vs {hit}");
    assert!(new > 0.9 * hit, "{new} vs {hit}");
}

#[test]
fn inflight_tail_needs_a_round_trip_pool() {
    let build = |link: &str| build_config(&node_text(link), ProfileRegistry::with_builtins());
    let ok = ", inflight_bytes: 512, inflight_hold: round_trip, inflight_tail: 43";
    if let Err(e) = build(ok) {
        panic!("{}", e.0);
    }
    for (link, want) in [
        (
            ", inflight_bytes: 512, inflight_tail: 43",
            "root.sm0.smsbus_to_sbus: inflight_tail needs inflight_hold: round_trip",
        ),
        (
            ", inflight_bytes: 512, inflight_hold: link, inflight_tail: 43",
            "root.sm0.smsbus_to_sbus: inflight_tail needs inflight_hold: round_trip",
        ),
        (
            ", inflight_tail: 43",
            "root.sm0.smsbus_to_sbus: inflight_tail needs inflight_bytes",
        ),
    ] {
        let e = build(link).err().unwrap().0;
        assert!(e.contains(want), "{e}");
    }
}

#[test]
fn inflight_hold_is_link_or_a_round_trip_with_inflight_bytes() {
    let build = |link: &str| build_config(&node_text(link), ProfileRegistry::with_builtins());
    for ok in [
        ", inflight_bytes: 512, inflight_hold: round_trip",
        ", inflight_bytes: 512, inflight_hold: round_trip_hit",
        ", inflight_bytes: 512, inflight_hold: link",
    ] {
        if let Err(e) = build(ok) {
            panic!("{}", e.0);
        }
    }
    let e = build(", inflight_hold: round_trip").err().unwrap().0;
    assert!(
        e.contains("root.sm0.smsbus_to_sbus: inflight_hold needs inflight_bytes"),
        "{e}"
    );
    let e = build(", inflight_bytes: 512, inflight_hold: both")
        .err()
        .unwrap()
        .0;
    assert!(
        e.contains("inflight_hold \"both\" is not link, round_trip or round_trip_hit"),
        "{e}"
    );
}

/// A root without memory and one SM whose data link has `link` keys (the
/// checks of the configuration).
fn node_text(link: &str) -> String {
    format!(
        "global:
  neutrino_granule: 512
  address: {{fields: [{{name: sm, bits: 2}}], offset_bits: 24}}
device:
  name: root
  fabric:
    - {{name: sbus}}
    - {{name: cbus, control: true}}
  memory:
    - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
  neutrino: {{c_invoke: 0}}
  children:
    - name: sm0
      fabric:
        - {{name: smsbus}}
        - {{name: smcbus, control: true}}
        - {{name: smsbus_to_sbus, topology: link, from: $this.smsbus, to: $parent.sbus, latency: 10{link}}}
        - {{name: smcbus_to_cbus, topology: link, from: $this.smcbus, to: $parent.cbus, control: true}}
      memory:
        - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
      neutrino: {{c_invoke: 0}}
"
    )
}
