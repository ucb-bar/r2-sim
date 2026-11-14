//! A replay of one core's trace into nu-model's tables: the reference
//! side of the RTL harness, as a cross-check of the trace. It feeds the
//! core's inputs to [`DepTables`] in file order and collects the
//! observations that the tables make: ENTER (gid and version), READY,
//! RETIRE, ACK, RSV and WAITDONE. [`check`] compares them, as multisets,
//! with the observation lines of the trace.
//!
//! The port logic around the tables is modelled as far as the inputs
//! need it:
//! - A program invoke that the tables refuse (scoreboard, issue headroom,
//!   pending or version entries) waits and is tried again after each later
//!   input; so does the head of the inbound invoke table, in order. The
//!   outbound dep table is not modelled: a stall on it is not reproduced.
//! - A task with a PE issues at its ISSUE line; any other issues when it
//!   is ready, or when the execution table has room.
//! - External dependencies resolve at MACK (done) and MRSV; a program wait
//!   on a remote key ends there too.
//! - RET waits, as a fence, for the untracked tasks; then the done
//!   unversioned entries retire.
//!
//! [`check`]: crate::check

use std::collections::{HashMap, HashSet, VecDeque};

use nu_model::{
    handle_await, AwaitAck, AwaitMsg, Dep, DepConfig, DepError, DepTables, Effects, NeutrinoId,
    Range, RequestId, TaskId, TaskSpec, WaitId, WaitStatus,
};

/// The observation lines of a trace that the tables make, without their
/// cycle (`ENTER 12 1`, `READY 12`, ...).
pub fn observations(text: &str) -> Vec<String> {
    text.lines()
        .filter(|l| !l.starts_with("cfg") && !l.starts_with('#'))
        .filter_map(|l| l.split_once(" = ").map(|(_, e)| e.to_string()))
        .filter(|e| {
            ["ENTER", "READY", "RETIRE", "ACK", "RSV", "WAITDONE"]
                .contains(&e.split(' ').next().unwrap_or(""))
        })
        .collect()
}

/// Replays `text` (one core's trace) and returns the observations of the
/// tables; an error names the line the replay cannot take.
pub fn replay(text: &str) -> Result<Vec<String>, String> {
    let mut r = Replay::new(text)?;
    for (n, l) in text.lines().enumerate() {
        if l.starts_with("cfg") || l.starts_with('#') || l.is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split(' ').skip(1).collect();
        if f.first() == Some(&"=") {
            continue;
        }
        r.input(&f)
            .map_err(|e| format!("line {}: {e}: {l}", n + 1))?;
        r.retry()?;
    }
    Ok(r.out)
}

/// Replays and compares: the replay's observations equal the trace's, as
/// multisets. The error lists the first lines that differ.
pub fn check(text: &str) -> Result<usize, String> {
    let mut want = observations(text);
    let mut got = replay(text)?;
    want.sort();
    got.sort();
    if want == got {
        return Ok(want.len());
    }
    let (mut a, mut b) = (want.iter().peekable(), got.iter().peekable());
    let (mut only_trace, mut only_replay) = (Vec::new(), Vec::new());
    loop {
        match (a.peek(), b.peek()) {
            (Some(x), Some(y)) if x == y => {
                a.next();
                b.next();
            }
            (Some(x), Some(y)) if x < y => only_trace.push(a.next().unwrap().clone()),
            (Some(_), Some(_)) => only_replay.push(b.next().unwrap().clone()),
            (Some(_), None) => only_trace.push(a.next().unwrap().clone()),
            (None, Some(_)) => only_replay.push(b.next().unwrap().clone()),
            (None, None) => break,
        }
    }
    only_trace.truncate(5);
    only_replay.truncate(5);
    Err(format!(
        "the observations differ: only in the trace {only_trace:?}; only in the replay {only_replay:?}"
    ))
}

/// A descriptor's table part.
struct Desc {
    gid: i64,
    spec: TaskSpec,
    external: u32,
    pe: bool,
}

struct Replay {
    core: i64,
    shift: u32,
    tb: DepTables,
    out: Vec<String>,
    task_of: HashMap<i64, TaskId>,
    /// gid, and whether the task has a PE.
    info: HashMap<TaskId, (i64, bool)>,
    /// The program's invoke that waits for room.
    stalled: Option<Desc>,
    /// The inbound invoke table.
    inbound: VecDeque<Inbound>,
    /// Ready tasks without a PE that wait for an execution entry.
    no_room: VecDeque<TaskId>,
    /// The fence of the program's return.
    ret_wait: Option<WaitId>,
    fences: HashSet<WaitId>,
}

enum Inbound {
    Invoke(Desc),
    VReset(u64),
}

fn hex(s: &str) -> Result<u64, String> {
    u64::from_str_radix(s, 16).map_err(|_| format!("{s:?} is not hexadecimal"))
}

fn dec(s: &str) -> Result<i64, String> {
    s.parse().map_err(|_| format!("{s:?} is not a number"))
}

/// True for a refusal that waits (a full table), not a program error.
fn waits(e: &DepError) -> bool {
    matches!(
        e,
        DepError::ScoreboardFull
            | DepError::NoHeadroom
            | DepError::PendingFull
            | DepError::VersionsFull
    )
}

impl Replay {
    fn new(text: &str) -> Result<Self, String> {
        let cfg: HashMap<&str, Vec<&str>> = text
            .lines()
            .filter_map(|l| l.strip_prefix("cfg "))
            .filter_map(|l| {
                let mut f = l.split(' ');
                Some((f.next()?, f.collect()))
            })
            .collect();
        let get = |k: &str| cfg.get(k).ok_or(format!("no `cfg {k}`"));
        let core = dec(get("core")?[0])?;
        let granule: u64 = dec(get("granule")?[0])? as u64;
        let t = get("tables")?;
        let cap = |name: &str| -> Result<usize, String> {
            let i = t
                .iter()
                .position(|x| *x == name)
                .ok_or(format!("no table {name}"))?;
            Ok(dec(t[i + 1])? as usize)
        };
        let tb = DepTables::new(DepConfig {
            scoreboard_capacity: cap("scoreboard")?,
            execution_capacity: cap("execution")?,
            pending_capacity: cap("pending")?,
            version_capacity: cap("versions")?,
            inbound_ref_capacity: cap("inbound_refs")?,
            issue_headroom: dec(get("headroom")?[0])? as usize,
            // The trace has no cap: r2-sim checked it at the invoke.
            max_keys: usize::MAX,
            granule,
        });
        Ok(Self {
            core,
            shift: granule.trailing_zeros(),
            tb,
            out: Vec::new(),
            task_of: HashMap::new(),
            info: HashMap::new(),
            stalled: None,
            inbound: VecDeque::new(),
            no_room: VecDeque::new(),
            ret_wait: None,
            fences: HashSet::new(),
        })
    }

    fn key(&self, o: &str, a: &str, v: &str) -> Result<(i64, Dep), String> {
        let (addr, v) = (hex(a)? << self.shift, hex(v)?);
        let d = if v == 0 {
            Dep::Unversioned(addr)
        } else {
            Dep::Versioned { addr, version: v }
        };
        Ok((dec(o)?, d))
    }

    /// A descriptor after its gid; `None` for a forwarded one.
    fn desc(&self, f: &[&str]) -> Result<Option<Desc>, String> {
        let gid = dec(f[0])?;
        let owner = dec(f[1])?;
        let (addr, len) = (hex(f[2])? << self.shift, hex(f[3])? << self.shift);
        let (mask, flags, pe) = (hex(f[4])? as u32, dec(f[5])?, dec(f[6])?);
        if owner != self.core && flags & 2 == 0 {
            return Ok(None);
        }
        let n = dec(f[9])? as usize;
        let (mut local, mut external) = (Vec::new(), 0);
        for k in 0..n {
            let (o, d) = self.key(f[10 + 3 * k], f[11 + 3 * k], f[12 + 3 * k])?;
            if o == self.core {
                local.push(d);
            } else {
                external += 1;
            }
        }
        Ok(Some(Desc {
            gid,
            spec: TaskSpec {
                dst: Range::from_len(addr, len),
                versioned: flags & 1 != 0,
                untracked: flags & 2 != 0,
                mask,
                deps: local,
            },
            external,
            pe: pe >= 0,
        }))
    }

    /// Enters `d`; gives it back when the tables refuse it for now.
    fn enter(&mut self, d: Desc) -> Result<Option<Desc>, String> {
        let inv = match self.tb.invoke(d.spec.clone(), d.external) {
            Ok(inv) => inv,
            Err(e) if waits(&e) => return Ok(Some(d)),
            Err(e) => return Err(format!("the tables refuse gid {}: {e:?}", d.gid)),
        };
        self.out
            .push(format!("ENTER {} {:x}", d.gid, inv.version.unwrap_or(0)));
        self.task_of.insert(d.gid, inv.task);
        self.info.insert(inv.task, (d.gid, d.pe));
        let mut fx = inv.effects;
        if inv.ready {
            fx.ready.insert(0, inv.task);
        }
        self.apply(fx);
        Ok(None)
    }

    fn task(&self, gid: &str) -> Result<TaskId, String> {
        let g = dec(gid)?;
        self.task_of
            .get(&g)
            .copied()
            .ok_or(format!("no task with gid {g}"))
    }

    fn input(&mut self, f: &[&str]) -> Result<(), String> {
        match f[0] {
            "INV" => {
                if let Some(d) = self.desc(&f[1..])? {
                    if self.stalled.is_some() {
                        return Err("a program invoke while another waits".into());
                    }
                    self.stalled = self.enter(d)?;
                }
            }
            "MINV" => {
                if let Some(d) = self.desc(&f[2..])? {
                    self.inbound.push_back(Inbound::Invoke(d));
                }
            }
            "MVRS" => self
                .inbound
                .push_back(Inbound::VReset(hex(f[2])? << self.shift)),
            "ISSUE" => {
                let t = self.task(f[1])?;
                self.tb
                    .issue(t)
                    .map_err(|e| format!("issue of gid {}: {e:?}", f[1]))?;
            }
            "CMP" | "MRET" => {
                let fx = self.tb.complete(self.task(f[1])?);
                self.apply(fx);
            }
            "MACK" | "MRSV" => {
                let (ack, gid) = if f[0] == "MACK" {
                    (f[2], f[3])
                } else {
                    ("2", f[2])
                };
                if ack == "2" {
                    if gid == "-1" {
                        self.out.push("WAITDONE".into());
                    } else {
                        let t = self.task(gid)?;
                        if self.tb.external_resolved(t) {
                            self.apply(Effects {
                                ready: vec![t],
                                ..Effects::default()
                            });
                        }
                    }
                }
            }
            "MAWAIT" => {
                let (_, key) = self.key(&self.core.to_string(), f[3], f[4])?;
                let m = AwaitMsg {
                    from: NeutrinoId(dec(f[1])? as u32),
                    to: NeutrinoId(self.core as u32),
                    request: RequestId(dec(f[2])? as u32),
                    key,
                };
                let (ack, fx) = handle_await(&mut self.tb, &m).map_err(|e| format!("{e:?}"))?;
                let code = match ack {
                    AwaitAck::Reject => 0,
                    AwaitAck::Registered => 1,
                    AwaitAck::Done => 2,
                };
                self.out.push(format!("ACK {} {} {code}", f[1], f[2]));
                self.apply(fx);
            }
            "WAIT" => {
                let (o, k) = self.key(f[1], f[2], f[3])?;
                if o == self.core {
                    let (st, fx) = self.tb.wait(k).map_err(|e| format!("{e:?}"))?;
                    if st == WaitStatus::Done {
                        self.out.push("WAITDONE".into());
                    }
                    self.apply(fx);
                }
            }
            "FENCE" | "RET" => match self.tb.fence() {
                WaitStatus::Done => {
                    self.out.push("WAITDONE".into());
                    if f[0] == "RET" {
                        let fx = self.tb.program_returned();
                        self.apply(fx);
                    }
                }
                WaitStatus::Pending(w) => {
                    self.fences.insert(w);
                    if f[0] == "RET" {
                        self.ret_wait = Some(w);
                    }
                }
            },
            "VER" => self
                .tb
                .set_version(hex(f[1])? << self.shift, hex(f[2])?)
                .map_err(|e| format!("{e:?}"))?,
            "VRS" if dec(f[1])? == self.core => {
                self.tb.vreset(hex(f[2])? << self.shift);
            }
            "VRA" => self.tb.vreset_all(),
            "EPOCH" => self
                .tb
                .set_epoch(dec(f[1])? as u64)
                .map_err(|e| format!("{e:?}"))?,
            "MSTART" => self
                .tb
                .set_epoch(dec(f[2])? as u64)
                .map_err(|e| format!("{e:?}"))?,
            _ => {}
        }
        Ok(())
    }

    /// The inbound head and a stalled program invoke enter while they fit;
    /// tasks without a PE issue while the execution table has room.
    fn retry(&mut self) -> Result<(), String> {
        loop {
            let mut moved = false;
            while let Some(head) = self.inbound.pop_front() {
                match head {
                    Inbound::VReset(a) => {
                        self.tb.vreset(a);
                        moved = true;
                    }
                    Inbound::Invoke(d) => {
                        if let Some(d) = self.enter(d)? {
                            self.inbound.push_front(Inbound::Invoke(d));
                            break;
                        }
                        moved = true;
                    }
                }
            }
            if let Some(d) = self.stalled.take() {
                self.stalled = self.enter(d)?;
                moved |= self.stalled.is_none();
            }
            while let Some(&t) = self.no_room.front() {
                if self.tb.issue(t).is_err() {
                    break;
                }
                self.no_room.pop_front();
                moved = true;
            }
            if !moved {
                return Ok(());
            }
        }
    }

    fn apply(&mut self, mut fx: Effects) {
        loop {
            if fx.ready.is_empty()
                && fx.retired.is_empty()
                && fx.resolves.is_empty()
                && fx.waits_done.is_empty()
            {
                return;
            }
            let e = std::mem::take(&mut fx);
            for t in e.retired {
                self.out.push(format!("RETIRE {}", self.info[&t].0));
            }
            for w in e.resolves {
                self.out
                    .push(format!("RSV {} {}", w.requester.0, w.request.0));
            }
            for w in e.waits_done {
                self.out.push("WAITDONE".into());
                if self.ret_wait == Some(w) {
                    fx.merge(self.tb.program_returned());
                }
                self.fences.remove(&w);
            }
            for t in e.ready {
                let (gid, pe) = self.info[&t];
                self.out.push(format!("READY {gid}"));
                if !pe && self.tb.issue(t).is_err() {
                    self.no_room.push_back(t);
                }
            }
        }
    }
}
