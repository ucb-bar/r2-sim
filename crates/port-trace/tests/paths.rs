//! Small port traces of the paths that the chain programs do not use, on
//! configs/2p-smem.yaml (granule 512 B): unversioned keys and supersede, a
//! masked dst, untracked tasks and the fence, epochs and version resets
//! (local and remote), spawn / Start / Return, and Await rejects with
//! their retries. Each test writes its trace (into `PORT_TRACE_OUT/NAME`
//! when that variable is set, else into the test's temporary directory),
//! parses every file by the format, and checks the lines of its path.

use std::path::PathBuf;

use nu_model::{Dep, Range};
use port_trace::{check, PortTracer, RunInfo};
use sim_core::{build_config_file, Built, Descriptor, NuCtx, ProfileRegistry, Stats};

fn config(sets: &[&str]) -> Built {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/2p-smem.yaml");
    build_config_file(&p, sets, ProfileRegistry::with_builtins()).expect("2p-smem.yaml")
}

/// The base of the sync-only range of the node at `path`.
fn sync(b: &Built, path: &str) -> u64 {
    b.sync_only(b.nu(path)).expect("a sync-only range").base
}

fn out_dir(name: &str) -> PathBuf {
    match std::env::var_os("PORT_TRACE_OUT") {
        Some(d) => PathBuf::from(d).join(name),
        None => PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join("port-trace")
            .join(name),
    }
}

/// Runs `program` on the root with the port trace into `name`; the run
/// ends without a fatal error, and every file parses. The lines of each
/// core, by core id.
fn traced(
    name: &str,
    sets: &[&str],
    program: impl FnOnce(
        &Built,
    ) -> Box<
        dyn FnOnce(NuCtx) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>,
    >,
) -> (Stats, Vec<String>) {
    let mut b = config(sets);
    let dir = out_dir(name);
    let _ = std::fs::remove_dir_all(&dir);
    let run = RunInfo {
        command: vec![format!("port-trace test {name}")],
        config: "configs/2p-smem.yaml".into(),
        sets: sets.iter().map(|s| s.to_string()).collect(),
        commit: "test".into(),
    };
    let (t, status) = PortTracer::create(&dir, &b, &run).expect("port trace");
    b.sim.set_port_observer(Box::new(t));
    let p = program(&b);
    let root = b.nu("root");
    let n = b.sim.topology().len();
    let mut sim = b.sim;
    sim.spawn(root, move |ctx: NuCtx| p(ctx));
    let stats = sim.run();
    assert_eq!(status.borrow().clone(), None);
    assert_eq!(stats.fatal, None);
    let files: Vec<String> = (0..n)
        .map(|i| std::fs::read_to_string(dir.join(format!("core-{i}.trace"))).expect("trace file"))
        .collect();
    for (i, f) in files.iter().enumerate() {
        let s = check::parse(f).unwrap_or_else(|e| panic!("{name} core {i}: {e}"));
        assert_eq!(s.core, i as u32);
        // The replay into nu-model makes the recorded table observations
        // (as multisets).
        let (mut want, mut got) = (table_observations(f), replay(f));
        want.sort();
        got.sort();
        assert_eq!(got, want, "{name} core {i}: the replay's observations");
    }
    (stats, files)
}

/// Replays the inputs of one core's trace into nu-model's tables and
/// returns the observations that the tables make (ENTER, READY, RETIRE,
/// ACK, RSV, WAITDONE), each as its line without the cycle. A task with a
/// PE issues at its ISSUE line, any other at READY; external
/// dependencies resolve at MACK (done) and MRSV.
fn replay(text: &str) -> Vec<String> {
    use nu_model::{
        handle_await, AwaitMsg, DepConfig, DepTables, Effects, NeutrinoId, RequestId, TaskId,
        TaskSpec, WaitId, WaitStatus,
    };
    use std::collections::{HashMap, HashSet};
    let cfg: HashMap<&str, Vec<&str>> = text
        .lines()
        .filter_map(|l| l.strip_prefix("cfg "))
        .map(|l| {
            let mut f = l.split(' ');
            (f.next().unwrap(), f.collect())
        })
        .collect();
    let core: i64 = cfg["core"][0].parse().unwrap();
    let granule: u64 = cfg["granule"][0].parse().unwrap();
    let shift = granule.trailing_zeros();
    let t = &cfg["tables"];
    let cap = |name: &str| -> usize {
        let i = t.iter().position(|x| *x == name).unwrap();
        t[i + 1].parse().unwrap()
    };
    let mut tb = DepTables::new(DepConfig {
        scoreboard_capacity: cap("scoreboard"),
        execution_capacity: cap("execution"),
        pending_capacity: cap("pending"),
        version_capacity: cap("versions"),
        inbound_ref_capacity: cap("inbound_refs"),
        issue_headroom: cfg["headroom"][0].parse().unwrap(),
        max_keys: nu_model::MAX_KEYS,
        granule,
    });
    let hx = |s: &str| u64::from_str_radix(s, 16).unwrap();
    let key = |o: &str, a: &str, v: &str| -> (i64, Dep) {
        let (addr, v) = (hx(a) << shift, hx(v));
        (
            o.parse().unwrap(),
            if v == 0 {
                Dep::Unversioned(addr)
            } else {
                Dep::Versioned { addr, version: v }
            },
        )
    };
    let mut out = Vec::new();
    let (mut task_of, mut info) = (
        HashMap::<i64, TaskId>::new(),
        HashMap::<TaskId, (i64, bool)>::new(),
    );
    let mut ret_wait: Option<WaitId> = None;
    let mut fences: HashSet<WaitId> = HashSet::new();
    // A ready task: a task without a PE issues at once.
    fn ready(
        tb: &mut DepTables,
        t: TaskId,
        info: &HashMap<TaskId, (i64, bool)>,
        out: &mut Vec<String>,
    ) {
        let (gid, pe) = info[&t];
        out.push(format!("READY {gid}"));
        if !pe {
            tb.issue(t).expect("execution room");
        }
    }
    let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with("cfg")).collect();
    for l in lines {
        let f: Vec<&str> = l.split(' ').skip(1).collect();
        let mut fx = Effects::default();
        let invoke = |desc: &[&str],
                      tb: &mut DepTables,
                      out: &mut Vec<String>,
                      fx: &mut Effects,
                      task_of: &mut HashMap<i64, TaskId>,
                      info: &mut HashMap<TaskId, (i64, bool)>| {
            let gid: i64 = desc[0].parse().unwrap();
            let (owner, addr, len, mask, flags, pe) = (
                desc[1].parse::<i64>().unwrap(),
                hx(desc[2]) << shift,
                hx(desc[3]) << shift,
                hx(desc[4]) as u32,
                desc[5].parse::<u8>().unwrap(),
                desc[6].parse::<i64>().unwrap(),
            );
            if owner != core && flags & 2 == 0 {
                return; // forwarded: it enters at its owner
            }
            let n: usize = desc[9].parse().unwrap();
            let (mut local, mut external) = (Vec::new(), 0);
            for k in 0..n {
                let (o, d) = key(desc[10 + 3 * k], desc[11 + 3 * k], desc[12 + 3 * k]);
                if o == core {
                    local.push(d)
                } else {
                    external += 1
                }
            }
            let spec = TaskSpec {
                dst: Range::from_len(addr, len),
                versioned: flags & 1 != 0,
                untracked: flags & 2 != 0,
                mask,
                deps: local,
            };
            let inv = tb
                .invoke(spec, external)
                .expect("the replayed invoke enters");
            out.push(format!("ENTER {gid} {:x}", inv.version.unwrap_or(0)));
            task_of.insert(gid, inv.task);
            info.insert(inv.task, (gid, pe >= 0));
            fx.merge(inv.effects);
            if inv.ready {
                fx.ready.insert(0, inv.task);
            }
        };
        match f[0] {
            "INV" => invoke(&f[1..], &mut tb, &mut out, &mut fx, &mut task_of, &mut info),
            "MINV" => invoke(&f[2..], &mut tb, &mut out, &mut fx, &mut task_of, &mut info),
            "ISSUE" => tb.issue(task_of[&f[1].parse::<i64>().unwrap()]).unwrap(),
            "CMP" | "MRET" => fx = tb.complete(task_of[&f[1].parse::<i64>().unwrap()]),
            "MACK" | "MRSV" => {
                let (ack, gid) = if f[0] == "MACK" {
                    (f[2], f[3])
                } else {
                    ("2", f[2])
                };
                if ack == "2" {
                    match gid.parse::<i64>().unwrap() {
                        -1 => out.push("WAITDONE".into()),
                        g => {
                            let t = task_of[&g];
                            if tb.external_resolved(t) {
                                fx.ready.push(t);
                            }
                        }
                    }
                }
            }
            "MAWAIT" => {
                let (_, k) = key(&core.to_string(), f[3], f[4]);
                let m = AwaitMsg {
                    from: NeutrinoId(f[1].parse().unwrap()),
                    to: NeutrinoId(core as u32),
                    request: RequestId(f[2].parse().unwrap()),
                    key: k,
                };
                let (ack, e) = handle_await(&mut tb, &m).unwrap();
                let code = match ack {
                    nu_model::AwaitAck::Reject => 0,
                    nu_model::AwaitAck::Registered => 1,
                    nu_model::AwaitAck::Done => 2,
                };
                out.push(format!("ACK {} {} {code}", f[1], f[2]));
                fx = e;
            }
            "WAIT" => {
                let (o, k) = key(f[1], f[2], f[3]);
                if o == core {
                    let (st, e) = tb.wait(k).unwrap();
                    if st == WaitStatus::Done {
                        out.push("WAITDONE".into());
                    }
                    fx = e;
                }
            }
            "FENCE" | "RET" => match tb.fence() {
                WaitStatus::Done => {
                    out.push("WAITDONE".into());
                    if f[0] == "RET" {
                        fx = tb.program_returned();
                    }
                }
                WaitStatus::Pending(w) => {
                    fences.insert(w);
                    if f[0] == "RET" {
                        ret_wait = Some(w);
                    }
                }
            },
            "VER" => tb.set_version(hx(f[1]) << shift, hx(f[2])).unwrap(),
            "VRS" if f[1].parse::<i64>().unwrap() == core => {
                tb.vreset(hx(f[2]) << shift);
            }
            "MVRS" => {
                tb.vreset(hx(f[2]) << shift);
            }
            "VRA" => tb.vreset_all(),
            "EPOCH" => tb.set_epoch(f[1].parse().unwrap()).unwrap(),
            "MSTART" => tb.set_epoch(f[2].parse().unwrap()).unwrap(),
            _ => {}
        }
        // Apply the effects until none is left.
        loop {
            if fx.ready.is_empty()
                && fx.retired.is_empty()
                && fx.resolves.is_empty()
                && fx.waits_done.is_empty()
            {
                break;
            }
            let e = std::mem::take(&mut fx);
            for t in e.retired {
                out.push(format!("RETIRE {}", info[&t].0));
            }
            for w in e.resolves {
                out.push(format!("RSV {} {}", w.requester.0, w.request.0));
            }
            for w in e.waits_done {
                out.push("WAITDONE".into());
                if ret_wait == Some(w) {
                    fx.merge(tb.program_returned());
                }
                fences.remove(&w);
            }
            for t in e.ready {
                ready(&mut tb, t, &info, &mut out);
            }
        }
    }
    out
}

/// The observations of `text` that the tables make (as [`replay`]).
fn table_observations(text: &str) -> Vec<String> {
    events(text)
        .into_iter()
        .filter_map(|e| e.strip_prefix("= ").map(str::to_string))
        .filter(|e| {
            ["ENTER", "READY", "RETIRE", "ACK", "RSV", "WAITDONE"]
                .contains(&e.split(' ').next().unwrap())
        })
        .collect()
}

/// The event lines of `text` without their cycle.
fn events(text: &str) -> Vec<String> {
    text.lines()
        .filter(|l| !l.starts_with("cfg"))
        .map(|l| l.split_once(' ').expect("cycle").1.to_string())
        .collect()
}

fn has(text: &str, prefix: &str) -> bool {
    events(text).iter().any(|e| e.starts_with(prefix))
}

#[test]
fn unversioned_keys_and_supersede() {
    // On gpc0's HBM: an unversioned DMA writes A; a join waits on the
    // unversioned key A; a second unversioned DMA of A supersedes the
    // first; the program waits on A.
    let (_, f) = traced("unversioned", &[], |b| {
        let (dma, hbm) = (b.pe("root.gpc0.dma"), b.memory("root.gpc0.hbm").base);
        let gsync = sync(b, "root.gpc0");
        let gpc0 = b.nu("root.gpc0");
        let done = sync(b, "root");
        Box::new(move |ctx: NuCtx| {
            Box::pin(async move {
                ctx.spawn_child(
                    gpc0,
                    Range::from_len(done, 512),
                    vec![],
                    move |c: NuCtx| async move {
                        let a = Range::from_len(hbm, 4096);
                        c.invoke(Descriptor::dma(dma, hbm + 0x10000, a, 4096).unversioned())
                            .await;
                        c.invoke(Descriptor::join(
                            Range::from_len(gsync, 512),
                            vec![Dep::Unversioned(hbm)],
                        ))
                        .await;
                        // One open producer per unversioned key
                        // (2026-11-14): the second write of A starts after
                        // the first is done, and supersedes its entry.
                        c.wait_unversioned(hbm).await;
                        c.invoke(Descriptor::dma(dma, hbm + 0x20000, a, 4096).unversioned())
                            .await;
                        c.wait_unversioned(hbm).await;
                    },
                )
                .await;
                ctx.wait_unversioned(done).await;
            })
        })
    });
    // Core ids: root 0, gpc0 1, gpc0.sm0 2, gpc0.sm1 3. gpc0's HBM is
    // block 28000000 (2^38 | 1 << 36, granule 512 B), its sync range
    // 28f80000.
    let g = &f[1];
    // Flags 0 (unversioned), and the join's key with version 0.
    assert!(has(g, "INV 1 1 28000000 8 ffffffff 0 0 0 -1 0"), "{g}");
    assert!(
        has(g, "INV 2 1 28f80000 1 ffffffff 0 -1 1 -1 1 1 28000000 0"),
        "{g}"
    );
    // The second DMA of A supersedes the first, done one: it retires when
    // the second enters.
    assert!(has(g, "INV 3 1 28000000 8 ffffffff 0 0 0 -1 0"), "{g}");
    assert!(has(g, "CMP 1") && has(g, "= RETIRE 1"), "{g}");
    assert!(has(g, "WAIT 1 28000000 0") && has(g, "= WAITDONE"), "{g}");
    // The root's spawn of gpc0 and gpc0's Start and Return.
    assert!(
        has(&f[0], "INV 0 0 f80000 1 ffffffff 0 -1 2 1 0"),
        "{}",
        f[0]
    );
    assert!(has(g, "MSTART 0 0 0") && has(g, "= RETOUT 0 0"), "{g}");
    assert!(
        has(&f[0], "MRET 0") && has(&f[0], "= START 1 0 0"),
        "{}",
        f[0]
    );
}

#[test]
fn a_masked_dst() {
    // gpc0 writes granules 0 and 2 of a 4-granule range (mask 0b101) and
    // waits for that version.
    let (_, f) = traced("masked", &[], |b| {
        let (dma, hbm) = (b.pe("root.gpc0.dma"), b.memory("root.gpc0.hbm").base);
        let gpc0 = b.nu("root.gpc0");
        let done = sync(b, "root");
        Box::new(move |ctx: NuCtx| {
            Box::pin(async move {
                ctx.spawn_child(
                    gpc0,
                    Range::from_len(done, 512),
                    vec![],
                    move |c: NuCtx| async move {
                        let d =
                            Descriptor::dma(dma, hbm + 0x10000, Range::from_len(hbm, 2048), 2048)
                                .with_mask(0b101);
                        let h = c.invoke(d).await;
                        c.wait(hbm, h.version).await;
                    },
                )
                .await;
                ctx.wait_unversioned(done).await;
            })
        })
    });
    assert!(
        has(&f[1], "INV 1 1 28000000 4 00000005 1 0 0 -1 0"),
        "{}",
        f[1]
    );
    assert!(
        has(&f[1], "= ENTER 1 1") && has(&f[1], "WAIT 1 28000000 1"),
        "{}",
        f[1]
    );
}

#[test]
fn untracked_tasks_and_the_fence() {
    // sm0 copies its SMEM into sm1's untracked (on its own engine, no
    // Invoke), then fences.
    let (_, f) = traced("untracked", &[], |b| {
        let (dma, s0, s1) = (
            b.pe("root.gpc0.sm0.dma"),
            b.memory("root.gpc0.sm0.smem").base,
            b.memory("root.gpc0.sm1.smem").base,
        );
        let (gpc0, sm0) = (b.nu("root.gpc0"), b.nu("root.gpc0.sm0"));
        let (done, gdone) = (sync(b, "root"), sync(b, "root.gpc0"));
        Box::new(move |ctx: NuCtx| {
            Box::pin(async move {
                ctx.spawn_child(
                    gpc0,
                    Range::from_len(done, 512),
                    vec![],
                    move |g: NuCtx| async move {
                        g.spawn_child(
                            sm0,
                            Range::from_len(gdone, 512),
                            vec![],
                            move |c: NuCtx| async move {
                                c.invoke_untracked(
                                    Descriptor::dma(dma, s0, Range::from_len(s1, 4096), 4096)
                                        .unversioned(),
                                )
                                .await;
                                c.fence().await;
                            },
                        )
                        .await;
                        g.wait_unversioned(gdone).await;
                    },
                )
                .await;
                ctx.wait_unversioned(done).await;
            })
        })
    });
    let sm0 = &f[2];
    // dst owner sm1 (3), flags 2 (untracked), PE 0, entered at sm0.
    assert!(has(sm0, "INV 2 3 2a000000 8 ffffffff 2 2 0 -1 0"), "{sm0}");
    assert!(
        has(sm0, "= ENTER 2 0") && has(sm0, "FENCE") && has(sm0, "= WAITDONE"),
        "{sm0}"
    );
    assert!(events(&f[3]).is_empty(), "nothing reaches sm1: {}", f[3]);
}

#[test]
fn epochs_and_version_resets() {
    // gpc0: version, epoch 3, a write in epoch 3, vreset of it, vreset_all,
    // and a vreset of a range of sm0 (a VersionReset message).
    let (_, f) = traced("epochs", &[], |b| {
        let (dma, hbm) = (b.pe("root.gpc0.dma"), b.memory("root.gpc0.hbm").base);
        let s0 = b.memory("root.gpc0.sm0.smem").base;
        let gpc0 = b.nu("root.gpc0");
        let done = sync(b, "root");
        Box::new(move |ctx: NuCtx| {
            Box::pin(async move {
                ctx.spawn_in_epoch(
                    gpc0,
                    sim_core::ProgramName::Fixed("epochs"),
                    Range::from_len(done, 512),
                    vec![],
                    None,
                    5,
                    move |c: NuCtx| async move {
                        c.version(hbm, 5 << 24 | 7).await;
                        c.set_epoch(6).await;
                        let h = c
                            .invoke(Descriptor::dma(
                                dma,
                                hbm + 0x10000,
                                Range::from_len(hbm, 512),
                                512,
                            ))
                            .await;
                        c.wait(hbm, h.version).await;
                        c.vreset(hbm).await;
                        c.vreset_all().await;
                        c.vreset(s0).await;
                    },
                )
                .await;
                ctx.wait_unversioned(done).await;
            })
        })
    });
    let g = &f[1];
    assert!(has(g, "MSTART 0 5 0"), "{g}");
    assert!(has(g, "VER 28000000 5000007") && has(g, "EPOCH 6"), "{g}");
    // The write of epoch 6 gets version (6, 1).
    assert!(has(g, "= ENTER 1 6000001"), "{g}");
    assert!(
        has(g, "VRS 1 28000000") && has(g, "VRA") && has(g, "VRS 2 29000000"),
        "{g}"
    );
    assert!(has(g, "= VRSOUT 2 29000000"), "{g}");
    assert!(has(&f[2], "MVRS 1 29000000"), "{}", f[2]);
}

#[test]
fn await_rejects_and_retries() {
    // sm1's inbound refs hold one entry. sm0 invokes three joins, each on
    // another key of sm1 that sm1 writes later: the second and third
    // Await are rejected and sent again after the retry timer.
    let sets = ["root.gpc0.sm1.neutrino.inbound_refs=1"];
    let (s, f) = traced("rejects", &sets, |b| {
        let (dma1, s1) = (
            b.pe("root.gpc0.sm1.dma"),
            b.memory("root.gpc0.sm1.smem").base,
        );
        let sync0 = sync(b, "root.gpc0.sm0");
        let (gpc0, sm0, sm1) = (
            b.nu("root.gpc0"),
            b.nu("root.gpc0.sm0"),
            b.nu("root.gpc0.sm1"),
        );
        let (done, gd) = (sync(b, "root"), sync(b, "root.gpc0"));
        Box::new(move |ctx: NuCtx| {
            Box::pin(async move {
                ctx.spawn_child(
                    gpc0,
                    Range::from_len(done, 512),
                    vec![],
                    move |g: NuCtx| async move {
                        g.spawn_child(
                            sm0,
                            Range::from_len(gd, 512),
                            vec![],
                            move |c: NuCtx| async move {
                                for i in 0..3u64 {
                                    let key = Dep::Versioned {
                                        addr: s1 + i * 512,
                                        version: 1,
                                    };
                                    c.invoke(Descriptor::join(
                                        Range::from_len(sync0 + i * 512, 512),
                                        vec![key],
                                    ))
                                    .await;
                                }
                                c.fence().await;
                                c.wait_unversioned(sync0 + 1024).await;
                            },
                        )
                        .await;
                        g.spawn_child(
                            sm1,
                            Range::from_len(gd + 512, 512),
                            vec![],
                            move |c: NuCtx| async move {
                                c.cycles(5000).await;
                                for i in 0..3u64 {
                                    let r = Range::from_len(s1 + i * 512, 512);
                                    c.invoke(Descriptor::dma(dma1, s1 + 0x10000, r, 512)).await;
                                }
                            },
                        )
                        .await;
                        g.wait_unversioned(gd).await;
                        g.wait_unversioned(gd + 512).await;
                    },
                )
                .await;
                ctx.wait_unversioned(done).await;
            })
        })
    });
    assert!(s.rejects > 0);
    let (sm0, sm1) = (&f[2], &f[3]);
    // Request 1 (the consumer gid 4, key (sm1, 2a000001, 1)) is rejected
    // and retried.
    assert!(has(sm0, "MACK 0 1 3 3 2a000000 1"), "{sm0}");
    assert!(
        has(sm0, "MACK 1 0 4 3 2a000001 1") && has(sm0, "RETRY 1 4 3 2a000001 1"),
        "{sm0}"
    );
    assert!(
        has(sm1, "MAWAIT 2 1 2a000001 1") && has(sm1, "= ACK 2 1 0"),
        "{sm1}"
    );
}
