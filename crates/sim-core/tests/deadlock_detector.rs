//! The deadlock detector on live runs whose only moving messages are
//! resends for a while: `Await`s that a full inbound reference table
//! rejects, and their rejects. A root owns a range that one long copy on
//! its DMA engine writes; `n` SMs wait for it, and the root's inbound
//! reference table holds `refs` of them, so the others are rejected and
//! resend. The detector must not stop such a run while a message that is
//! not a resend waits behind the resends, while a task is between its
//! end and its completion, or while a program is busy with a long charge.

use nu_model::Range;
use sim_core::{build_config, Built, Descriptor, NuCtx, ProfileRegistry, Stats};

/// A root with an HBM and a copy engine; one gpc of `n` SMs, each with a
/// control link of `ctl` B/cycle and latency 10 to the gpc's control bus.
/// The root's inbound reference table holds `refs`, its completion costs
/// `complete` cycles; the SMs resend after 1 cycle; the detector's window
/// is `window` cycles.
fn config(n: u32, ctl: u64, refs: u32, complete: u64, window: u64) -> Built {
    let sms: String = (0..n)
        .map(|i| {
            format!(
                "        - name: sm{i}
          fabric:
            - {{name: smsbus}}
            - {{name: smcbus, control: true}}
            - {{name: smsbus_to_clsbus, topology: link, from: $this.smsbus, to: $parent.clsbus, bw_bytes: 64, latency: 10}}
            - {{name: smcbus_to_clcbus, topology: link, from: $this.smcbus, to: $parent.clcbus, bw_bytes: {ctl}, latency: 10, control: true}}
          memory:
            - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
          neutrino: {{t_retry: 1, c_base: 0, c_dep: 0, c_word: 0}}
"
            )
        })
        .collect();
    let text = format!(
        "global:
  neutrino_granule: 512
  msg_bytes: 64
  hop_queue: 1
  livelock_cycles: {window}
  address: {{fields: [{{name: gpc, bits: 2}}, {{name: sm, bits: 5}}], offset_bits: 24}}
device:
  name: root
  fabric:
    - {{name: sbus}}
    - {{name: cbus, control: true}}
  memory:
    - {{name: hbm, type: dram, addr: [[0x400000, 0xC00000]], bw_bytes: 256, latency: 100, slave: $this.sbus}}
  compute:
    - {{name: dma, type: dma, latency: 10, master: [$this.sbus]}}
  neutrino: {{inbound_refs: {refs}, c_complete: {complete}, c_base: 0, c_dep: 0, c_word: 0}}
  children:
    - name: gpc0
      fabric:
        - {{name: clsbus}}
        - {{name: clcbus, control: true}}
        - {{name: clsbus_to_sbus, topology: link, from: $this.clsbus, to: $parent.sbus, bw_bytes: 64, latency: 20}}
        - {{name: clcbus_to_cbus, topology: link, from: $this.clcbus, to: $parent.cbus, bw_bytes: {ctl}, latency: 20, control: true}}
      memory:
        - {{name: sync, type: sync, addr: [[0xF00000, 0x1000000]]}}
      neutrino: {{c_base: 0, c_dep: 0, c_word: 0}}
      children:
{sms}"
    );
    build_config(&text, ProfileRegistry::with_builtins()).expect("config")
}

/// The root copies `bytes` within its HBM; every SM waits for version 1 of
/// the copy's destination.
fn run(b: Built, n: u32, bytes: u64) -> Stats {
    run_after(b, n, bytes, 0)
}

/// As `run`, but the root first charges `charge` cycles of its own
/// instructions.
fn run_after(b: Built, n: u32, bytes: u64, charge: u64) -> Stats {
    let root = b.nu("root");
    let hbm = b.memory("root.hbm").base;
    let copy = Descriptor::dma(
        b.pe("root.dma"),
        hbm,
        Range::from_len(hbm + 0x400000, bytes),
        bytes,
    );
    let dst = hbm + 0x400000;
    let sms: Vec<_> = (0..n).map(|i| b.nu(&format!("root.gpc0.sm{i}"))).collect();
    let mut sim = b.sim;
    sim.spawn(root, move |ctx: NuCtx| async move {
        if charge > 0 {
            ctx.cycles(charge).await;
        }
        ctx.invoke(copy).await;
    });
    for nu in sms {
        sim.spawn(nu, move |ctx: NuCtx| async move {
            ctx.wait(dst, 1).await;
        });
    }
    sim.run()
}

#[test]
fn a_task_between_its_end_and_its_completion_is_not_a_deadlock() {
    // Two SMs, one inbound reference: the second SM resends its Await
    // every few cycles while the copy runs. The copy's completion costs
    // 400 cycles at the root, longer than the detector's window of 300
    // cycles, so resends fall between the copy's end and its completion,
    // when no PE runs and nothing else has moved since the copy's issue.
    let s = run(config(2, 64, 1, 400, 300), 2, 64 << 10);
    assert_eq!(s.fatal, None);
    assert!(s.rejects > 0);
}

#[test]
fn a_message_behind_resends_is_progress() {
    // 8 SMs, one inbound reference, control links of 2 B/cycle (32 cycles
    // per 64 B message): the rejects of the other 7 queue on the root's
    // way out, and the Resolve for the registered SM waits behind them
    // for longer than the detector's window of 200 cycles. (Counting only
    // the moves of messages that are not resends, the detector stopped
    // this run at cycle 587.)
    let s = run(config(8, 2, 1, 1, 200), 8, 16 << 10);
    assert_eq!(s.fatal, None);
    assert!(s.rejects > 0);
}

#[test]
fn a_program_busy_with_a_long_charge_is_not_a_deadlock() {
    // Two SMs, one inbound reference: the second SM resends its Await
    // while the root charges 2,000 cycles of instructions before it issues
    // the copy, longer than the detector's window of 300 cycles. Nothing
    // but resends moves during the charge. (Without the busy program as
    // progress, the detector stopped this run at cycle 414.)
    let s = run_after(config(2, 64, 1, 1, 300), 2, 4 << 10, 2_000);
    assert_eq!(s.fatal, None);
    assert!(s.rejects > 0);
}
