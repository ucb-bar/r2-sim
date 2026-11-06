//! The request rate of a DMA engine (`request_rate`): the engine requests
//! its chunks in booking order, each chunk's first hop no earlier than the
//! previous chunk's start plus that chunk's bytes over the rate. A root
//! HBM (latency 200, 1024 B/cycle) and one SM whose link to the root
//! carries 64 B/cycle; sm0's engine moves chunks of 1 KiB.

use nu_model::{Addr, Range};
use sim_core::{build_config, Args, Built, Descriptor, NuCtx, ProfileRegistry, Stats};

const KIB: u64 = 1024;

/// The node; `dma` adds keys to sm0's engine.
fn node(dma: &str) -> Result<Built, String> {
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
    - {{name: hbm, type: dram, addr: [[0x100000, 0x400000]], bw_bytes: 1024, latency: 200, slave: $this.sbus}}
    - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
  neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
  children:
    - name: sm0
      fabric:
        - {{name: smsbus}}
        - {{name: smcbus, control: true}}
        - {{name: smsbus_to_sbus, topology: link, from: $this.smsbus, to: $parent.sbus, bw_bytes: 64, latency: 10}}
        - {{name: smcbus_to_cbus, topology: link, from: $this.smcbus, to: $parent.cbus, bw_bytes: 128, control: true}}
      memory:
        - {{name: smem, type: scratch, addr: [[0x0, 0x40000]], bw_bytes: 1024, slave: [$this.smsbus]}}
        - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
      compute:
        - {{name: dma, type: dma, inflight: 8, beat_bytes: 1024, burst_bytes: 1024, master: [$this.smsbus]{dma}}}
      neutrino: {{c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}}
"
    );
    build_config(&text, ProfileRegistry::with_builtins()).map_err(|e| e.0)
}

/// `n` reads of `bytes` each from the HBM into sm0's SMEM by sm0's engine
/// (`dma` keys), invoked at once; waits for all.
fn reads(dma: &str, bytes: u64, n: u64) -> Stats {
    let b = node(dma).expect("config");
    let (hbm, smem) = (b.memory("root.hbm").base, b.memory("root.sm0.smem").base);
    let who = b.nu("root.sm0");
    let op = b.sim.profiles().lookup("dma").unwrap();
    let pe = b.pe("root.sm0.dma");
    let ds: Vec<Descriptor> = (0..n)
        .map(|i| Descriptor {
            opcode: op,
            pe: Some(pe),
            dst: Range::from_len(smem + i * bytes, bytes),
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
                src: Addr(hbm + i * bytes),
                dst: Addr(smem + i * bytes),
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
    s
}

#[test]
fn one_transfer_at_the_ingress_rate_takes_the_same_time() {
    // 16 KiB: 16 chunks of 1 KiB, 16 cycles each on the 64 B/cycle link.
    // Requested at the link's rate, the chunks start 16 cycles apart, as
    // the link would take them anyway: the same end within one chunk.
    let free = reads("", 16 * KIB, 1).end_time;
    let paced = reads(", request_rate: 64", 16 * KIB, 1).end_time;
    assert!(free.abs_diff(paced) <= 16, "{free} vs {paced}");
}

#[test]
fn the_request_starts_are_spaced_by_the_bytes_over_the_rate() {
    for (rate, gap) in [("64", 16), ("48", 22), ("160/3", 20)] {
        let s = reads(&format!(", request_rate: {rate}"), 8 * KIB, 1);
        let starts: Vec<u64> = s.tasks[0].chunks.iter().map(|c| c.start).collect();
        assert_eq!(starts.len(), 8);
        for w in starts.windows(2) {
            assert_eq!(w[1] - w[0], gap, "rate {rate}: {starts:?}");
        }
    }
}

#[test]
fn transfers_in_flight_complete_in_order_and_keep_the_link_busy() {
    // 8 transfers of 16 KiB in flight at once (the engine's 8). Requested
    // at the link's rate, they complete in issue order, 256 cycles apart
    // (16 KiB at 64 B/cycle), and the link carries 64 B/cycle from the
    // first chunk to the last.
    let s = reads(", request_rate: 64", 16 * KIB, 8);
    let done: Vec<u64> = s.tasks.iter().map(|t| t.complete.unwrap()).collect();
    for w in done.windows(2) {
        assert!((250..=262).contains(&(w[1] - w[0])), "{done:?}");
    }
    let first = s.tasks[0].chunks[0].start;
    let last = s
        .tasks
        .iter()
        .flat_map(|t| &t.chunks)
        .map(|c| c.end)
        .max()
        .unwrap();
    let rate = (8 * 16 * KIB) as f64 / (last - first) as f64;
    assert!((rate / 64.0 - 1.0).abs() < 0.03, "{rate}");
    // Without the rate, every chunk is requested at once: the transfers
    // share the link and end together, within one chunk's turn per
    // transfer.
    let free = reads("", 16 * KIB, 8);
    let done: Vec<u64> = free.tasks.iter().map(|t| t.complete.unwrap()).collect();
    let spread = done.iter().max().unwrap() - done.iter().min().unwrap();
    assert!(spread <= 8 * 16 + 8, "{done:?}");
}

#[test]
fn request_rate_is_a_positive_rate_of_a_dma_engine() {
    assert!(node(", request_rate: 32").is_ok());
    assert!(node(", request_rate: \"3/2\"").is_ok());
    for bad in [", request_rate: 0", ", request_rate: \"0/1\""] {
        let e = node(bad).err().expect("rejected");
        assert!(
            e.contains("root.sm0.dma: request_rate must be a positive rate in bytes per cycle"),
            "{e}"
        );
    }
}

/// A root with a slow memory (64 B/cycle) and a fast one (1024 B/cycle),
/// both of latency 100, and an engine; one SM whose engine paces its
/// requests at 64 B/cycle (chunks of 1 KiB) over a link of 1024 B/cycle
/// and latency 10.
fn two_sources() -> Built {
    let text = "global:
  neutrino_granule: 512
  address: {fields: [{name: sm, bits: 2}], offset_bits: 24}
device:
  name: root
  fabric:
    - {name: sbus}
    - {name: cbus, control: true}
  memory:
    - {name: slow, type: dram, addr: [[0x100000, 0x200000]], bw_bytes: 64, latency: 100, slave: $this.sbus}
    - {name: fast, type: dram, addr: [[0x200000, 0x300000]], bw_bytes: 1024, latency: 100, slave: $this.sbus}
    - {name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}
  compute:
    - {name: dma, type: dma, inflight: 1, beat_bytes: 1024, master: [$this.sbus]}
  neutrino: {c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}
  children:
    - name: sm0
      fabric:
        - {name: smsbus}
        - {name: smcbus, control: true}
        - {name: smsbus_to_sbus, topology: link, from: $this.smsbus, to: $parent.sbus, bw_bytes: 1024, latency: 10}
        - {name: smcbus_to_cbus, topology: link, from: $this.smcbus, to: $parent.cbus, bw_bytes: 128, control: true}
      memory:
        - {name: smem, type: scratch, addr: [[0x0, 0x40000]], bw_bytes: 1024, slave: [$this.smsbus]}
        - {name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}
      compute:
        - {name: dma, type: dma, inflight: 8, beat_bytes: 1024, burst_bytes: 1024, request_rate: 64, master: [$this.smsbus]}
      neutrino: {c_invoke: 0, c_base: 0, c_dep: 0, c_word: 0}
";
    build_config(text, ProfileRegistry::with_builtins()).expect("config")
}

/// A versioned DMA of `bytes` from `src` to `dst` on `pe`.
fn dma(b: &Built, pe: &str, src: u64, dst: u64, bytes: u64) -> Descriptor {
    Descriptor {
        opcode: b.sim.profiles().lookup("dma").unwrap(),
        pe: Some(b.pe(pe)),
        dst: Range::from_len(dst, bytes),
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
            src: Addr(src),
            dst: Addr(dst),
            bytes,
            rows: None,
        },
    }
}

#[test]
fn a_request_to_a_busy_source_does_not_hold_back_the_next_request() {
    // The root's engine copies 64 KiB out of the slow memory from cycle
    // 100 (its latency): its port is busy until 1124. At cycle 5 sm0's
    // paced engine reads 1 KiB from the slow memory (A), then 1 KiB from
    // the fast one (B). A's request departs at 5 and reaches the slow
    // memory at 115 (link 10, latency 100); its first hop waits for the
    // port, until 1124. B's request departs 16 cycles after A's (1 KiB at
    // 64 B/cycle), at 21, and B's first hop starts at 131 on the free fast
    // memory: the busy source does not hold it back.
    let b = two_sources();
    let (slow, fast, smem) = (
        b.memory("root.slow").base,
        b.memory("root.fast").base,
        b.memory("root.sm0.smem").base,
    );
    let big = dma(&b, "root.dma", slow, fast + 0x10000, 64 * KIB);
    let a = dma(&b, "root.sm0.dma", slow + 0x20000, smem, KIB);
    let bb = dma(&b, "root.sm0.dma", fast, smem + KIB, KIB);
    let (root, sm0) = (b.nu("root"), b.nu("root.sm0"));
    let mut sim = b.sim;
    sim.set_timeline(true);
    sim.spawn(root, move |ctx: NuCtx| async move {
        let h = ctx.invoke(big).await;
        ctx.wait(h.addr, h.version).await;
    });
    sim.spawn(sm0, move |ctx: NuCtx| async move {
        ctx.cycles(5).await;
        let ha = ctx.invoke(a).await;
        let hb = ctx.invoke(bb).await;
        ctx.wait(ha.addr, ha.version).await;
        ctx.wait(hb.addr, hb.version).await;
    });
    let s = sim.run();
    assert_eq!(s.fatal, None);
    let start = |i: usize| s.tasks[i].chunks[0].start;
    assert_eq!(start(0), 100, "the copy on the slow memory");
    assert_eq!((start(1), start(2)), (1124, 131));
}
