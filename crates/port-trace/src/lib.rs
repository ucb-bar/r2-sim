//! The port trace (format 1): for each Neutrino core, every input at the
//! core's ports in the order r2-sim processed it, and the core's outputs
//! as observation lines. It is the stimulus of an RTL model of one core:
//! a harness replays the inputs of a core into the RTL and into a
//! reference model and compares the two. The format belongs to the RTL
//! prototype of the Neutrino core ("Neutrino port trace, format 1").
//!
//! [`PortTracer`] is the [`PortObserver`] of a run: one `core-<id>.trace`
//! per core and `run.json`. Addresses are block addresses (the byte
//! address shifted right by log2 of the granule); a key is its owner, its
//! block address and its version.
//!
//! A task is named by its gid, which r2-sim gives it when it enters its
//! owner's tables. A line about a task that has no gid yet (a local invoke
//! that stalls, a forwarded invoke, the refused head of an inbound invoke
//! table) waits in its core's buffer until the task enters; the lines
//! after it wait too, so each file keeps r2-sim's order. A task that never
//! enters (a run that stops) is written as gid `-1`.
//!
//! [`check`] parses a trace by the format; [`replay`] replays a core's
//! inputs into nu-model and compares its observations.

pub mod check;
pub mod replay;

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::rc::Rc;

use nu_model::{AwaitAck, Dep, NeutrinoId, Range};
use sim_core::port::{Call, PortEvent, PortObserver};
use sim_core::profile::{Args, Descriptor, OpcodeId};
use sim_core::stats::Stall;
use sim_core::{abi, Built, Flow, PeId};

/// What run.json records besides the cores.
pub struct RunInfo {
    /// The r2sim command line.
    pub command: Vec<String>,
    /// The configuration file and the `--set` overrides.
    pub config: String,
    pub sets: Vec<String>,
    /// The git commit of r2-sim at build time.
    pub commit: String,
}

/// The first write error of a trace, shared with the caller (the tracer
/// itself moves into the simulation).
pub type Status = Rc<RefCell<Option<String>>>;

/// A line of a core, with its task named by a call until that task has a
/// gid: `head`, the gid, `tail`.
struct Line {
    head: String,
    call: Option<Call>,
    tail: String,
}

struct Core {
    out: BufWriter<File>,
    /// Lines that wait for the gid of their first line's call.
    pending: VecDeque<Line>,
}

/// The port observer that writes the port trace.
pub struct PortTracer {
    shift: u32,
    pe_index: HashMap<PeId, u16>,
    /// Owned ranges by base, and their owners.
    owners: Vec<(Range, NeutrinoId)>,
    cores: Vec<Core>,
    gid_of: HashMap<Call, u64>,
    /// Cores with pending lines.
    waiting: BTreeSet<usize>,
    /// Per core and outbound request: the consumer gid (-1: a program
    /// wait), the owner and the key of its `Await`.
    reqs: HashMap<(u32, u32), (i64, NeutrinoId, Dep)>,
    error: Status,
}

fn level(depth: u32) -> &'static str {
    match depth {
        0 => "root",
        1 => "gpc",
        _ => "sm",
    }
}

impl PortTracer {
    /// Creates the directory, writes run.json and the header of every
    /// core's file. The status holds the first write error of the run.
    pub fn create(dir: &Path, b: &Built, run: &RunInfo) -> Result<(Self, Status), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let topo = b.sim.topology();
        let shift = abi::granule_shift(b);
        let granule = 1u64 << shift;
        let mut pe_index = HashMap::new();
        let mut owners = Vec::new();
        let mut cores = Vec::new();
        let mut listed = Vec::new();
        for i in 0..topo.len() {
            let nu = NeutrinoId(i as u32);
            let pes = abi::pe_order(b, nu);
            for (k, pe) in pes.iter().enumerate() {
                pe_index.insert(*pe, k as u16);
            }
            for r in b.sim.owned_ranges(nu) {
                owners.push((*r, nu));
            }
            let node = topo.node(nu);
            let path = topo.path_name(nu);
            let parent = node.parent.map_or(-1, |p| p.0 as i64);
            let cfg = b.sim.neutrino_config(nu);
            let t = &cfg.tables;
            let mut h = String::new();
            let lvl = level(node.depth);
            h += &format!("cfg core {i} {path} {lvl}\n");
            h += &format!("cfg id {i} parent {parent}\n");
            h += &format!("cfg granule {granule}\n");
            h += &format!(
                "cfg tables scoreboard {} execution {} pending {} versions {} inbound_refs {} \
                 outbound_deps {} inbound_invokes {} outbound_invokes {}\n",
                t.scoreboard_capacity,
                t.execution_capacity,
                t.pending_capacity,
                t.version_capacity,
                t.inbound_ref_capacity,
                cfg.outbound_deps,
                cfg.inbound_invokes,
                cfg.outbound_invokes
            );
            h += &format!("cfg headroom {}\n", t.issue_headroom);
            h += &format!("cfg pes {}\n", pes.len());
            for r in b.sim.owned_ranges(nu) {
                h += &format!(
                    "cfg own {:x} {:x}\n",
                    r.base >> shift,
                    r.len().div_ceil(granule)
                );
            }
            let flow = match b.sim.flow() {
                Flow::ReadyValid => "readyvalid",
                Flow::Ticket => "ticket",
            };
            h += &format!("cfg flow {flow}\n");
            let p = dir.join(format!("core-{i}.trace"));
            let f = File::create(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mut out = BufWriter::new(f);
            out.write_all(h.as_bytes())
                .map_err(|e| format!("{}: {e}", p.display()))?;
            cores.push(Core {
                out,
                pending: VecDeque::new(),
            });
            listed.push(serde_json::json!({
                "id": i, "path": path, "level": lvl, "parent": parent,
            }));
        }
        owners.sort_by_key(|(r, _)| r.base);
        let json = serde_json::json!({
            "format": 1,
            "command": run.command,
            "config": run.config,
            "sets": run.sets,
            "r2sim_commit": run.commit,
            "granule": granule,
            "cores": listed,
        });
        let p = dir.join("run.json");
        std::fs::write(
            &p,
            serde_json::to_string_pretty(&json).expect("JSON") + "\n",
        )
        .map_err(|e| format!("{}: {e}", p.display()))?;
        let error = Status::default();
        let t = Self {
            shift,
            pe_index,
            owners,
            cores,
            gid_of: HashMap::new(),
            waiting: BTreeSet::new(),
            reqs: HashMap::new(),
            error: error.clone(),
        };
        Ok((t, error))
    }

    fn owner(&self, addr: u64) -> i64 {
        let i = self.owners.partition_point(|(r, _)| r.base <= addr);
        match i.checked_sub(1).map(|j| self.owners[j]) {
            Some((r, nu)) if addr < r.bound => nu.0 as i64,
            _ => -1,
        }
    }

    fn block(&self, addr: u64) -> String {
        format!("{:x}", addr >> self.shift)
    }

    fn key(&self, d: Dep) -> String {
        let (addr, v) = match d {
            Dep::Versioned { addr, version } => (addr, version),
            Dep::Unversioned(addr) => (addr, 0),
        };
        format!("{} {} {v:x}", self.owner(addr), self.block(addr))
    }

    /// `<dst_owner> <dst_addr> <dst_len> <mask> <flags> <pe> <kind> <child>
    /// <ndeps> keys`: a descriptor after its gid.
    fn desc(&self, d: &Descriptor) -> String {
        let g = 1u64 << self.shift;
        let pe =
            d.pe.and_then(|p| self.pe_index.get(&p))
                .map_or(-1, |&k| k as i64);
        let kind = match (d.pe, d.opcode) {
            (Some(_), _) => 0,
            (None, OpcodeId::JOIN) => 1,
            (None, OpcodeId::SPAWN) => 2,
            (None, _) => 3,
        };
        let child = match d.args {
            Args::Spawn { child } => child.0 as i64,
            _ => -1,
        };
        let flags = u8::from(d.versioned) | u8::from(d.untracked) << 1;
        let mut s = format!(
            "{} {} {:x} {:08x} {flags} {pe} {kind} {child} {}",
            self.owner(d.dst.base),
            self.block(d.dst.base),
            d.dst.len().div_ceil(g),
            d.dst_mask,
            d.deps.len()
        );
        for k in &d.deps {
            s.push(' ');
            s += &self.key(*k);
        }
        s
    }

    /// The request's consumer gid, owner and key, as one string.
    fn request(&self, nu: NeutrinoId, req: u32) -> String {
        match self.reqs.get(&(nu.0, req)) {
            Some(&(gid, _, key)) => format!("{gid} {}", self.key(key)),
            None => "-1 -1 0 0".into(),
        }
    }

    fn push(&mut self, nu: NeutrinoId, cycle: u64, line: Line) {
        let line = Line {
            head: format!("{cycle} {}", line.head),
            ..line
        };
        let i = nu.0 as usize;
        let resolved = line.call.is_none_or(|c| self.gid_of.contains_key(&c));
        if self.cores[i].pending.is_empty() && resolved {
            self.write(i, &line);
        } else {
            self.cores[i].pending.push_back(line);
            self.waiting.insert(i);
        }
    }

    fn write(&mut self, i: usize, l: &Line) {
        let gid = match l.call {
            None => String::new(),
            Some(c) => self.gid_of.get(&c).map_or("-1".into(), |g| g.to_string()),
        };
        if let Err(e) = writeln!(self.cores[i].out, "{}{gid}{}", l.head, l.tail) {
            self.error
                .borrow_mut()
                .get_or_insert(format!("core {i}: {e}"));
        }
    }

    /// Writes each waiting core's lines up to its first unresolved one
    /// (all of them with `all`).
    fn flush(&mut self, all: bool) {
        for i in std::mem::take(&mut self.waiting) {
            while let Some(l) = self.cores[i].pending.front() {
                if !all && l.call.is_some_and(|c| !self.gid_of.contains_key(&c)) {
                    self.waiting.insert(i);
                    break;
                }
                let l = self.cores[i].pending.pop_front().expect("front");
                self.write(i, &l);
            }
        }
    }
}

fn text(s: String) -> Line {
    Line {
        head: s,
        call: None,
        tail: String::new(),
    }
}

/// A line whose task is named by `call`: `head`, its gid, `tail`.
fn task(head: &str, call: Call, tail: String) -> Line {
    Line {
        head: head.into(),
        call: Some(call),
        tail,
    }
}

fn ack_code(a: AwaitAck) -> u8 {
    match a {
        AwaitAck::Reject => 0,
        AwaitAck::Registered => 1,
        AwaitAck::Done => 2,
    }
}

impl PortObserver for PortTracer {
    fn event(&mut self, now: u64, nu: NeutrinoId, e: PortEvent<'_>) {
        use PortEvent as P;
        let line = match e {
            P::Invoke { desc, call } => task("INV ", call, format!(" {}", self.desc(desc))),
            P::Wait(key) => text(format!("WAIT {}", self.key(key))),
            P::Fence => text("FENCE".into()),
            P::Version { addr, version } => text(format!("VER {} {version:x}", self.block(addr))),
            P::VReset { addr } => text(format!("VRS {} {}", self.owner(addr), self.block(addr))),
            P::VResetAll => text("VRA".into()),
            P::Epoch(e) => text(format!("EPOCH {e}")),
            P::Return => text("RET".into()),
            P::MsgInvoke { from, desc, call } => task(
                &format!("MINV {} ", from.0),
                call,
                format!(" {}", self.desc(desc)),
            ),
            P::MsgVReset { from, addr } => text(format!("MVRS {} {}", from.0, self.block(addr))),
            P::MsgAwait(m) => {
                let (addr, v) = match m.key {
                    Dep::Versioned { addr, version } => (addr, version),
                    Dep::Unversioned(addr) => (addr, 0),
                };
                text(format!(
                    "MAWAIT {} {} {} {v:x}",
                    m.from.0,
                    m.request.0,
                    self.block(addr)
                ))
            }
            P::MsgAck { req, ack } => text(format!(
                "MACK {} {} {}",
                req.0,
                ack_code(ack),
                self.request(nu, req.0)
            )),
            P::MsgResolve { req } => text(format!("MRSV {} {}", req.0, self.request(nu, req.0))),
            P::MsgStart {
                from,
                epoch,
                spawn_gid,
            } => text(format!("MSTART {} {epoch} {spawn_gid}", from.0)),
            P::MsgReturn { spawn_gid } => text(format!("MRET {spawn_gid}")),
            P::Issue { gid } => text(format!("ISSUE {gid}")),
            P::Complete { gid } => text(format!("CMP {gid}")),
            P::Retry { req } => text(format!("RETRY {} {}", req.0, self.request(nu, req.0))),
            P::Enter { gid, call, version } => {
                self.gid_of.insert(call, gid);
                let l = text(format!("= ENTER {gid} {:x}", version.unwrap_or(0)));
                self.push(nu, now, l);
                if !self.waiting.is_empty() {
                    self.flush(false);
                }
                return;
            }
            P::Stall(s) => text(format!(
                "= STALL {}",
                match s {
                    Stall::Scoreboard => "scoreboard",
                    Stall::Headroom => "headroom",
                    Stall::OutboundDeps => "outbound_deps",
                    Stall::OutboundInvokes => "outbound_invokes",
                }
            )),
            P::Refuse { call, table } => task("= REFUSE ", call, format!(" {table}")),
            P::Ready { gid } => text(format!("= READY {gid}")),
            P::Retire { gid } => text(format!("= RETIRE {gid}")),
            P::WaitDone => text("= WAITDONE".into()),
            P::AwaitOut { msg, gid } => {
                let g = gid.map_or(-1, |g| g as i64);
                self.reqs
                    .insert((nu.0, msg.request.0), (g, msg.to, msg.key));
                let (addr, v) = match msg.key {
                    Dep::Versioned { addr, version } => (addr, version),
                    Dep::Unversioned(addr) => (addr, 0),
                };
                text(format!(
                    "= AWAIT {} {} {} {v:x}",
                    msg.to.0,
                    msg.request.0,
                    self.block(addr)
                ))
            }
            P::AckOut { to, req, ack } => {
                text(format!("= ACK {} {} {}", to.0, req.0, ack_code(ack)))
            }
            P::ResolveOut { to, req } => text(format!("= RSV {} {}", to.0, req.0)),
            P::InvokeOut { to, call } => task(&format!("= INVOUT {} ", to.0), call, String::new()),
            P::VResetOut { to, addr } => text(format!("= VRSOUT {} {}", to.0, self.block(addr))),
            P::StartOut {
                to,
                spawn_gid,
                epoch,
            } => text(format!("= START {} {spawn_gid} {epoch}", to.0)),
            P::ReturnOut { to, spawn_gid } => text(format!("= RETOUT {} {spawn_gid}", to.0)),
        };
        self.push(nu, now, line);
    }

    fn finish(&mut self) {
        self.flush(true);
        for (i, c) in self.cores.iter_mut().enumerate() {
            if let Err(e) = c.out.flush() {
                self.error
                    .borrow_mut()
                    .get_or_insert(format!("core {i}: {e}"));
            }
        }
    }
}
