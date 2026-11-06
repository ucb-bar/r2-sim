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
