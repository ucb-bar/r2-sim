//! The dependency check (`global.check_deps`, r2sim `--check-deps`): every
//! byte that a task or an RV program reads must have, as its last
//! completed writer, a transitive predecessor of the reader through the
//! declared ordering. A read whose writer is not one is reported with the
//! reader, the bytes and the writer: the run read the right value only
//! because the writer happened to finish first.
//!
//! The declared ordering is a graph of nodes:
//! - a task: its predecessors are the producers its keys name (a
//!   versioned key names the task that produced that version of that
//!   base; an unversioned key the newest unversioned producer that covers
//!   its address and the ones not done yet, as the tables bind it), and the
//!   invoking program's position when it invoked the task (for a forwarded
//!   invoke, when it sent it);
//! - a versioned task's entry at its owner: it follows the entry of the
//!   version before it at the same base (versions are assigned in the
//!   order the owner accepts the invokes, which is what a counter or a gate
//!   counts) and the invoking program's position;
//! - a program position: a wait adds the producers of its key (the fence
//!   adds the program's untracked tasks since the last fence), a store is
//!   a node of its own after the position before it;
//! - a spawned program starts after the spawn task's predecessors, and the
//!   spawn task completes after the program's last position and its
//!   untracked tasks.
//!
//! A key whose producer is invoked later (a pending entry) gains its edge
//! when the producer enters. Reads are checked when a task issues and when
//! a program loads; the writers of the bytes are recorded when a task
//! completes and when a program stores. The host's initial data has no
//! writer and is exempt. A matmul's C read when it accumulates is the
//! Atlas chain's own state and is not checked; a matmul that keeps C in
//! the accumulator writes nothing until the chain's last task.
//!
//! The reachability query searches the predecessors backward from the
//! reader and stops at a task or a store that completed before the writer
//! completed (none of its predecessors can be the writer); its answer is
//! cached per (reader, writer) pair.

use std::collections::{BTreeMap, HashMap, HashSet};

use nu_model::{version_order, Dep, NeutrinoId, EPOCH_SHIFT};

use crate::profile::{Args, Descriptor, Dtype};
use crate::time::Cycle;

/// One finding: a reader of bytes whose last writer it does not follow.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DepFinding {
    /// `read_after_write`: no writer of the bytes that the reader follows
    /// wrote them before (a missing dependency). `overwritten`: the writer
    /// before the last one is a predecessor of the reader, and the last
    /// writer replaced its bytes before the reader read them without an
    /// order after the reader (a write-after-read race). `stale_key`: the
    /// reader follows the last writer, but it names a versioned key whose
    /// producer wrote those bytes, and the last writer is not a producer
    /// it names (it reads another version than the one it names: a key
    /// that an earlier producer of the same key already satisfied, or a
    /// version overwritten before the read).
    pub kind: &'static str,
    /// The reader: a task (`task <gid>`) or a program (`program <node>`).
    pub reader: String,
    /// The reader's task label, opcode and PC, when it is a task.
    pub reader_label: Option<u64>,
    pub reader_pc: Option<u64>,
    /// The first unordered byte range the reader read, `[base, bound)`.
    pub first: (u64, u64),
    /// The unordered bytes in all (summed over reads).
    pub bytes: u64,
    /// The writer: a task or a program's store.
    pub writer: String,
    pub writer_label: Option<u64>,
    pub writer_pc: Option<u64>,
    /// The cycle the reader read, and the writer's completion.
    pub read_at: Cycle,
    pub written_at: Cycle,
}

/// Findings of one kind between two program points.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DepGroup {
    pub kind: &'static str,
    pub reader_pc: Option<u64>,
    pub writer_pc: Option<u64>,
    pub pairs: u64,
    pub bytes: u64,
    /// The lowest and highest unordered byte read.
    pub low: u64,
    pub high: u64,
}

/// The result of the dependency check (`Stats::dep_check`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct DepCheckReport {
    /// Reads checked (task reads at issue, program loads), and the bytes.
    pub reads: u64,
    pub read_bytes: u64,
    /// (reader, writer) pairs that are not ordered, and their bytes.
    pub unordered_pairs: u64,
    pub unordered_bytes: u64,
    /// Of those: the pairs and bytes of reads that follow no writer of
    /// their bytes (a missing dependency), and of reads whose ordered
    /// writer was overwritten before the read (a write-after-read race).
    pub read_after_write_pairs: u64,
    pub read_after_write_bytes: u64,
    pub overwritten_pairs: u64,
    pub overwritten_bytes: u64,
    /// (reader, writer) pairs that are ordered but where the reader reads
    /// another version than the keys it names (`stale_key`), and their
    /// bytes; not in the unordered counts.
    pub stale_key_pairs: u64,
    pub stale_key_bytes: u64,
    /// Distinct readers with an unordered read.
    pub readers: u64,
    /// The first findings, by reader and writer (at most [`KEEP`]).
    pub findings: Vec<DepFinding>,
    /// Every finding grouped by kind, reader PC and writer PC (the
    /// program points of the two tasks; a program's own loads and stores
    /// have none): pairs and bytes.
    pub by_pc: Vec<DepGroup>,
    /// Nodes of the ordering graph, reachability queries and nodes they
    /// visited.
    pub nodes: u64,
    pub queries: u64,
    pub visited: u64,
}

/// Findings kept in the report.
const KEEP: usize = 1000;

#[derive(Debug, Clone, Copy)]
enum Kind {
    /// A task: its gid, owner, label, PC.
    Task {
        gid: u64,
        nu: NeutrinoId,
        label: Option<u64>,
        pc: Option<u64>,
    },
    /// A program's position (a wait or the start).
    Position(NeutrinoId),
    /// A program's store.
    Store(NeutrinoId),
    /// The entry of a versioned task at its owner (task gid).
    Entry(u64),
}

#[derive(Debug)]
struct Node {
    preds: Vec<u32>,
    /// The completion of a task or a store; `None` for a position or a
    /// task not done (no pruning there).
    done: Option<Cycle>,
    kind: Kind,
}

/// A finding being accumulated.
struct Open {
    first: (u64, u64),
    bytes: u64,
    read_at: Cycle,
    kind: &'static str,
}

/// The dependency check's state.
#[derive(Default)]
pub(crate) struct DepCheck {
    nodes: Vec<Node>,
    /// Task gid -> node.
    task: HashMap<u64, u32>,
    /// (base, version) -> the reset generation of the base when the
    /// producing task entered, and its node.
    versioned: HashMap<(u64, u64), (u64, u32)>,
    /// Base -> its reset generation: a version reset of the base (vreset,
    /// vreset_all, an epoch change) starts its versions again, so a key of
    /// an earlier generation names a producer only while it is in flight.
    generation: HashMap<u64, u64>,
    /// The bases with versioned tasks, by owner, and the owner of each.
    owned: HashMap<NeutrinoId, HashSet<u64>>,
    owner: HashMap<u64, NeutrinoId>,
    /// Base -> the reset generation and the version of its latest
    /// versioned task: the base's counter while the generation is current.
    latest: HashMap<u64, (u64, u64)>,
    /// Each Neutrino's epoch (set at a program start and by `epoch`).
    epoch: HashMap<NeutrinoId, u64>,
    /// Base -> the entry node of its latest versioned task.
    entry: HashMap<u64, u32>,
    /// Versioned keys whose producer has not entered: the nodes to give it.
    pending: HashMap<(u64, u64), Vec<u32>>,
    /// Unversioned tracked producers by base: (bound, node).
    unversioned: BTreeMap<u64, Vec<(u64, u32)>>,
    longest: u64,
    /// Unversioned keys with no producer yet: (address, node).
    pending_unv: Vec<(u64, u32)>,
    /// Each program's current position.
    position: HashMap<NeutrinoId, u32>,
    /// Each program's untracked tasks since its last fence.
    untracked: HashMap<NeutrinoId, Vec<u32>>,
    /// The position of a forwarded invoke when it was sent, by (sender,
    /// the sender's call number).
    sent: HashMap<(NeutrinoId, u64), u32>,
    /// Per byte, the last completed writer and the writer before it: base
    /// -> (bound, last, before).
    bytes: BTreeMap<u64, (u64, u32, Option<u32>)>,
    /// Reachability answers per (reader, writer).
    cache: HashMap<(u32, u32), bool>,
    open: BTreeMap<(u32, u32), Open>,
    /// The versioned keys each reader (a task or a program position)
    /// names, with the producer the key bound (`None` until it enters).
    named: HashMap<u32, Vec<(u64, u64, Option<u32>)>>,
    /// The bytes each versioned producer wrote.
    wrote: HashMap<u32, Vec<(u64, u64)>>,
    /// The versioned producers.
    producers: HashSet<u32>,
    report: DepCheckReport,
}

impl DepCheck {
    fn add(&mut self, kind: Kind, preds: Vec<u32>, done: Option<Cycle>) -> u32 {
        self.nodes.push(Node { preds, done, kind });
        self.nodes.len() as u32 - 1
    }

    /// The program's current position (a start node if it has none yet).
    fn position_of(&mut self, nu: NeutrinoId) -> u32 {
        if let Some(&p) = self.position.get(&nu) {
            return p;
        }
        let p = self.add(Kind::Position(nu), Vec::new(), None);
        self.position.insert(nu, p);
        p
    }

    /// Makes the producers of `key` predecessors of `node` (now, or when
    /// they enter).
    fn key_preds(&mut self, node: u32, key: Dep) {
        match key {
            Dep::Versioned { addr, version } => {
                // As the tables look a key up: an in-flight producer first
                // (also one entered before a reset); then the base's
                // counter at its owner (the latest version since the last
                // reset, else the owner's epoch): a version not after it
                // is done and names its last producer; a later one waits
                // for its producer.
                let rec = self.versioned.get(&(addr, version)).map(|&(_, p)| p);
                let bound = match rec {
                    Some(p) if self.nodes[p as usize].done.is_none() => Some(p),
                    _ if self.done_by_counter(addr, version) => rec,
                    _ => {
                        self.pending.entry((addr, version)).or_default().push(node);
                        None
                    }
                };
                if let Some(p) = bound {
                    self.nodes[node as usize].preds.push(p);
                }
                self.named
                    .entry(node)
                    .or_default()
                    .push((addr, version, bound));
            }
            Dep::Unversioned(a) => {
                let covers = self.covers(a);
                if covers.is_empty() {
                    self.pending_unv.push((a, node));
                }
                // The newest cover and every cover not done, as the
                // tables bind them.
                let newest = covers.iter().copied().max();
                for c in covers {
                    if Some(c) == newest || self.nodes[c as usize].done.is_none() {
                        self.nodes[node as usize].preds.push(c);
                    }
                }
            }
        }
    }

    /// True when the tables of `addr`'s owner find `version` done by the
    /// base's counter (not after it). A base with no producer yet has no
    /// known owner: not done.
    fn done_by_counter(&self, addr: u64, version: u64) -> bool {
        let Some(owner) = self.owner.get(&addr) else {
            return false;
        };
        let generation = self.generation.get(&addr).copied().unwrap_or(0);
        let counter = match self.latest.get(&addr) {
            Some(&(g, v)) if g == generation => v,
            _ => self.epoch.get(owner).copied().unwrap_or(0) << EPOCH_SHIFT,
        };
        matches!(
            version_order(version, counter),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    }

    /// The unversioned producers whose range holds `a`.
    fn covers(&self, a: u64) -> Vec<u32> {
        let mut out = Vec::new();
        for (&base, list) in self.unversioned.range(..=a).rev() {
            if base + self.longest <= a {
                break;
            }
            out.extend(list.iter().filter(|(bound, _)| a < *bound).map(|&(_, n)| n));
        }
        out
    }

    /// A forwarded invoke leaves `nu`: its position now orders the task.
    pub fn forwarded(&mut self, nu: NeutrinoId, call: u64) {
        let p = self.position_of(nu);
        self.sent.insert((nu, call), p);
    }

    /// Task `gid` entered at `nu`, invoked by `src` (call number `call`).
    pub fn task_entered(
        &mut self,
        gid: u64,
        nu: NeutrinoId,
        (src, call): (NeutrinoId, u64),
        desc: &Descriptor,
        version: Option<u64>,
    ) {
        let kind = Kind::Task {
            gid,
            nu,
            label: desc.label,
            pc: desc.pc,
        };
        let by = match self.sent.remove(&(src, call)) {
            Some(p) => p,
            None => self.position_of(src),
        };
        // A versioned task's version is assigned when it enters, in the
        // order the owner accepts the invokes, so its entry follows the
        // entry of the base's version before it (the order a counter or a
        // gate counts), and the invoker's position. Its completion does not
        // follow the earlier version's completion.
        let first = match version {
            Some(_) if !desc.untracked => {
                let mut preds = vec![by];
                preds.extend(self.entry.get(&desc.dst.base).copied());
                let e = self.add(Kind::Entry(gid), preds, None);
                self.entry.insert(desc.dst.base, e);
                e
            }
            _ => by,
        };
        let node = self.add(kind, vec![first], None);
        self.task.insert(gid, node);
        for &d in &desc.deps {
            self.key_preds(node, d);
        }
        if desc.untracked {
            self.untracked.entry(src).or_default().push(node);
            return;
        }
        if let Some(v) = version {
            let key = (desc.dst.base, v);
            let generation = self.generation.get(&key.0).copied().unwrap_or(0);
            self.versioned.insert(key, (generation, node));
            self.owned.entry(nu).or_default().insert(key.0);
            self.owner.insert(key.0, nu);
            self.latest.insert(key.0, (generation, v));
            self.producers.insert(node);
            for w in self.pending.remove(&key).unwrap_or_default() {
                self.nodes[w as usize].preds.push(node);
                for e in self.named.get_mut(&w).into_iter().flatten() {
                    if (e.0, e.1) == key && e.2.is_none() {
                        e.2 = Some(node);
                    }
                }
            }
        } else if !desc.dst.is_empty() {
            let (base, bound) = (desc.dst.base, desc.dst.bound);
            self.unversioned
                .entry(base)
                .or_default()
                .push((bound, node));
            self.longest = self.longest.max(bound - base);
            let mut i = 0;
            while i < self.pending_unv.len() {
                let (a, w) = self.pending_unv[i];
                if base <= a && a < bound {
                    self.nodes[w as usize].preds.push(node);
                    self.pending_unv.swap_remove(i);
                } else {
                    i += 1;
                }
            }
        }
    }

    /// The version entry of `base` was reset at its owner.
    pub fn version_reset(&mut self, base: u64) {
        *self.generation.entry(base).or_default() += 1;
    }

    /// The version table of `nu` was cleared (vreset_all, an epoch change
    /// or a program start); `epoch`: its new epoch, if it changed.
    pub fn versions_cleared(&mut self, nu: NeutrinoId, epoch: Option<u64>) {
        if let Some(e) = epoch {
            self.epoch.insert(nu, e);
        }
        for b in self.owned.get(&nu).cloned().unwrap_or_default() {
            self.version_reset(b);
        }
    }

    /// The program on `nu` waits for `key`.
    pub fn wait(&mut self, nu: NeutrinoId, key: Dep, fence: bool) {
        let before = self.position_of(nu);
        let p = self.add(Kind::Position(nu), vec![before], None);
        if fence {
            let u = self.untracked.remove(&nu).unwrap_or_default();
            self.nodes[p as usize].preds.extend(u);
        } else {
            self.key_preds(p, key);
        }
        self.position.insert(nu, p);
    }

    /// A program starts on `nu`, spawned by task `spawn` (none: started by
    /// the host).
    pub fn program_start(&mut self, nu: NeutrinoId, spawn: Option<u64>) {
        let preds = spawn
            .and_then(|g| self.task.get(&g))
            .map(|&s| self.nodes[s as usize].preds.clone())
            .unwrap_or_default();
        let p = self.add(Kind::Position(nu), preds, None);
        self.position.insert(nu, p);
        self.untracked.remove(&nu);
    }

    /// The program on `nu` returns: spawn task `spawn` follows its last
    /// position and its untracked tasks.
    pub fn program_return(&mut self, nu: NeutrinoId, spawn: Option<u64>) {
        let last = self.position_of(nu);
        let u = self.untracked.remove(&nu).unwrap_or_default();
        if let Some(&s) = spawn.and_then(|g| self.task.get(&g)) {
            let preds = &mut self.nodes[s as usize].preds;
            preds.push(last);
            preds.extend(u);
        }
        self.position.remove(&nu);
    }

    /// The program on `nu` stores `[base, base + len)` at `now`.
    pub fn store(&mut self, nu: NeutrinoId, base: u64, len: u64, now: Cycle) {
        let before = self.position_of(nu);
        let s = self.add(Kind::Store(nu), vec![before], Some(now));
        self.position.insert(nu, s);
        self.write(base, base + len, s);
    }

    /// The program on `nu` loads `[base, base + len)` at `now`.
    pub fn load(&mut self, nu: NeutrinoId, base: u64, len: u64, now: Cycle) {
        let at = self.position_of(nu);
        self.check_read(at, base, base + len, now);
    }

    /// Task `gid` issues at `now`: its reads.
    pub fn task_issue(&mut self, gid: u64, desc: &Descriptor, tile: [u64; 2], now: Cycle) {
        let Some(&node) = self.task.get(&gid) else {
            return;
        };
        for (a, n) in reads(desc, tile) {
            self.check_read(node, a, a + n, now);
        }
    }

    /// Task `gid` completes at `now`: its writes.
    pub fn task_complete(&mut self, gid: u64, desc: &Descriptor, now: Cycle) {
        let Some(&node) = self.task.get(&gid) else {
            return;
        };
        self.nodes[node as usize].done = Some(now);
        let w = writes(desc);
        for &(a, n) in &w {
            self.write(a, a + n, node);
        }
        if self.producers.contains(&node) {
            self.wrote
                .insert(node, w.iter().map(|&(a, n)| (a, a + n)).collect());
        }
    }

    /// `[lo, hi)` was last written by `node`; the writers it replaces
    /// become the writers before.
    fn write(&mut self, lo: u64, hi: u64, node: u32) {
        if lo >= hi {
            return;
        }
        // The segments that overlap [lo, hi): their parts outside stay,
        // their parts inside are replaced.
        let start = self
            .bytes
            .range(..lo)
            .next_back()
            .map(|(&b, _)| b)
            .unwrap_or(lo);
        let olds: Vec<(u64, u64, u32, Option<u32>)> = self
            .bytes
            .range(start..hi)
            .filter(|(_, &(e, ..))| e > lo)
            .map(|(&b, &(e, w, p))| (b, e, w, p))
            .collect();
        let mut at = lo;
        let mut pieces = Vec::new();
        for (b, e, w, p) in olds {
            self.bytes.remove(&b);
            if b < lo {
                self.bytes.insert(b, (lo, w, p));
            }
            if e > hi {
                self.bytes.insert(hi, (e, w, p));
            }
            let (a, z) = (b.max(lo), e.min(hi));
            if at < a {
                pieces.push((at, a, None));
            }
            pieces.push((a, z, Some(w)));
            at = z;
        }
        if at < hi {
            pieces.push((at, hi, None));
        }
        for (a, z, before) in pieces {
            self.bytes.insert(a, (z, node, before));
        }
    }

    /// `reader` reads `[lo, hi)` at `now`: each writer of those bytes must
    /// be a predecessor.
    fn check_read(&mut self, reader: u32, lo: u64, hi: u64, now: Cycle) {
        if lo >= hi {
            return;
        }
        self.report.reads += 1;
        self.report.read_bytes += hi - lo;
        let start = self
            .bytes
            .range(..=lo)
            .next_back()
            .map(|(&b, _)| b)
            .unwrap_or(lo);
        let segs: Vec<(u64, u64, u32, Option<u32>)> = self
            .bytes
            .range(start..hi)
            .filter(|(_, &(e, ..))| e > lo)
            .map(|(&b, &(e, w, p))| (b.max(lo), e.min(hi), w, p))
            .collect();
        for (a, b, w, before) in segs {
            if w == reader {
                continue;
            }
            let kind = if self.reaches(reader, w) {
                if !self.stale(reader, (a, b), w) {
                    continue;
                }
                "stale_key"
            } else if before.is_some_and(|p| p == reader || self.reaches(reader, p)) {
                "overwritten"
            } else {
                "read_after_write"
            };
            let e = self.open.entry((reader, w)).or_insert(Open {
                first: (a, b),
                bytes: 0,
                read_at: now,
                kind,
            });
            e.bytes += b - a;
        }
    }

    /// True when `reader` names a versioned key whose producer wrote bytes
    /// of `[a, b)`, and their last writer `w` is no producer it names.
    fn stale(&self, reader: u32, (a, b): (u64, u64), w: u32) -> bool {
        let Some(keys) = self.named.get(&reader) else {
            return false;
        };
        let mut covered = false;
        for &(_, _, p) in keys {
            let Some(p) = p else { continue };
            if p == w {
                return false;
            }
            let wrote = self.wrote.get(&p).map_or(&[][..], |v| &v[..]);
            covered |= wrote.iter().any(|&(lo, hi)| lo < b && a < hi);
        }
        covered
    }

    /// True when `writer` is a transitive predecessor of `reader`.
    fn reaches(&mut self, reader: u32, writer: u32) -> bool {
        if let Some(&r) = self.cache.get(&(reader, writer)) {
            return r;
        }
        self.report.queries += 1;
        let wdone = self.nodes[writer as usize].done.unwrap_or(0);
        let mut seen: HashSet<u32> = HashSet::new();
        let mut stack: Vec<u32> = self.nodes[reader as usize].preds.clone();
        let mut found = false;
        while let Some(n) = stack.pop() {
            if n == writer {
                found = true;
                break;
            }
            if !seen.insert(n) {
                continue;
            }
            self.report.visited += 1;
            let node = &self.nodes[n as usize];
            // A task or a store done before the writer completed cannot
            // follow it.
            if node.done.is_some_and(|d| d < wdone) {
                continue;
            }
            stack.extend(node.preds.iter().copied());
        }
        self.cache.insert((reader, writer), found);
        found
    }

    /// The report; `name` gives a Neutrino's path.
    pub fn finish(mut self, name: impl Fn(NeutrinoId) -> String) -> DepCheckReport {
        let what = |k: &Kind| match *k {
            Kind::Task { gid, nu, .. } => format!("task {gid} on {}", name(nu)),
            Kind::Position(nu) => format!("program on {}", name(nu)),
            Kind::Store(nu) => format!("store of the program on {}", name(nu)),
            Kind::Entry(gid) => format!("entry of task {gid}"),
        };
        let lp = |k: &Kind| match *k {
            Kind::Task { label, pc, .. } => (label, pc),
            _ => (None, None),
        };
        let mut r = std::mem::take(&mut self.report);
        r.unordered_pairs = self.open.values().filter(|o| o.kind != "stale_key").count() as u64;
        r.readers = self
            .open
            .iter()
            .filter(|(_, o)| o.kind != "stale_key")
            .map(|((reader, _), _)| *reader)
            .collect::<HashSet<u32>>()
            .len() as u64;
        r.nodes = self.nodes.len() as u64;
        let mut groups: BTreeMap<(&'static str, Option<u64>, Option<u64>), DepGroup> =
            BTreeMap::new();
        for ((reader, writer), o) in &self.open {
            let kind = o.kind;
            let (_, rp) = lp(&self.nodes[*reader as usize].kind);
            let (_, wp) = lp(&self.nodes[*writer as usize].kind);
            let g = groups.entry((kind, rp, wp)).or_insert(DepGroup {
                kind,
                reader_pc: rp,
                writer_pc: wp,
                pairs: 0,
                bytes: 0,
                low: u64::MAX,
                high: 0,
            });
            g.pairs += 1;
            g.bytes += o.bytes;
            g.low = g.low.min(o.first.0);
            g.high = g.high.max(o.first.1);
            match kind {
                "stale_key" => {
                    r.stale_key_pairs += 1;
                    r.stale_key_bytes += o.bytes;
                }
                "overwritten" => {
                    r.unordered_bytes += o.bytes;
                    r.overwritten_pairs += 1;
                    r.overwritten_bytes += o.bytes;
                }
                _ => {
                    r.unordered_bytes += o.bytes;
                    r.read_after_write_pairs += 1;
                    r.read_after_write_bytes += o.bytes;
                }
            }
            if r.findings.len() < KEEP {
                let (rk, wk) = (
                    &self.nodes[*reader as usize].kind,
                    &self.nodes[*writer as usize].kind,
                );
                let (rl, rp) = lp(rk);
                let (wl, wp) = lp(wk);
                r.findings.push(DepFinding {
                    kind,
                    reader: what(rk),
                    reader_label: rl,
                    reader_pc: rp,
                    first: o.first,
                    bytes: o.bytes,
                    writer: what(wk),
                    writer_label: wl,
                    writer_pc: wp,
                    read_at: o.read_at,
                    written_at: self.nodes[*writer as usize].done.unwrap_or(0),
                });
            }
        }
        r.by_pc = groups.into_values().collect();
        r
    }
}

/// The byte ranges a task reads (as the functional plane), less a
/// matmul's C when it accumulates (the Atlas chain's own state).
fn reads(desc: &Descriptor, tile: [u64; 2]) -> Vec<(u64, u64)> {
    match desc.args {
        Args::Matmul {
            accumulate: true,
            m,
            ..
        } => {
            let mut r = crate::plane::reads(desc, tile);
            r.truncate(r.len().saturating_sub(m as usize));
            r
        }
        _ => crate::plane::reads(desc, tile),
    }
}

/// The byte ranges a task writes: a copy's destination rows, a matmul's C
/// rows (none while it keeps C in the accumulator), a Muon kernel's write
/// entries.
fn writes(desc: &Descriptor) -> Vec<(u64, u64)> {
    match desc.args {
        Args::Dma {
            dst, bytes, rows, ..
        } => match rows {
            None => vec![(dst.0, bytes)],
            Some(r) => (0..r.count)
                .map(|i| (dst.0 + i * r.dst_stride, r.bytes))
                .collect(),
        },
        Args::Matmul {
            m,
            n,
            ldc,
            out_dtype,
            keep,
            ..
        } => {
            if keep {
                return Vec::new();
            }
            let row = |dt: Dtype, k: u64| dt.bytes_for(k);
            (0..m)
                .map(|r| (desc.dst.base + row(out_dtype, r * ldc), row(out_dtype, n)))
                .collect()
        }
        Args::Vector { .. } => crate::profile::vector_traffic(desc)
            .map(|t| t.writes)
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}
