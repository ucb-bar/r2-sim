//! SRAM macro arrays (an experiment, 2026-12-08): a scratch or tmem memory
//! with `macros: {banks: R, subbanks: S, width_bytes: W, bank_bytes: B,
//! swizzle: [[lo, hi], ...]}` is built of R x S macros, each with one read
//! and one write port of W bytes per cycle (1R1W).
//!
//! Address mapping, at offset `o` from the memory's base: bank `(o / B) mod
//! R` (vertical banks: contiguous ranges of B bytes), line `(o mod B) / (S x
//! W)`, subbank `(o / W) mod S` (horizontal: W-byte words interleaved over
//! the S macros of the bank). In a swizzle range (offsets `[lo, hi)`) the
//! subbank is XORed with `line mod S` (a fixed hardware XOR; S a power of
//! two).
//!
//! The macros are the memory's ports: give its flow ports (`bw_bytes`,
//! `wr_bytes`) a rate that does not limit, or the flow plane shares the
//! bandwidth that the macros then share again.
//!
//! Timing: a chunk of an Atlas, a DMA engine or a Muon carries the access
//! pattern of its bytes ([`Part`]); the flow plane grants the chunk as
//! usual, then each access is due at its share of the granted interval
//! (access j of n at `start + j x D / n`, D the granted cycles) and takes,
//! on each macro it touches, the first free cycle of that macro's port in
//! its direction, one per word. The requester is in lockstep: an access
//! that finishes late delays every later access of the chunk by as much
//! (an Atlas pipeline, a Muon warp, a DMA beat stall); lanes of a warp in
//! one word share its access. An elastic part (the B block an Atlas loads
//! into its shadow copy during a pass) is not in lockstep: after the
//! chunk's other accesses, its words take the first free cycles from the
//! chunk's start, in order. The chunk ends at
//! the later of its flow end and its last access. Addresses outside every
//! macro array have no macro timing.
//!
//! Priority: an Atlas access ignores the cycles held by other requesters
//! (DMA, Muon) and moves the access that held its cycle to that port's
//! next free cycle; when that is past the end of the moved access's task,
//! the task ends after it (its end event is postponed). Among Atlas accesses, and among the others, a
//! port's cycle goes to the chunk booked first (in the order the simulator
//! reserves chunks).
//!
//! An Atlas and a Muon core are in-order pipelines: a chunk's accesses
//! start no earlier than the end of the previous chunk's on the same PE.
//!
//! Not modeled: a moved access delays its own access only, not the later
//! accesses of its chunk (they keep their cycles); the pipeline
//! offset between an Atlas's partial-sum read and write; capacity (the
//! address range is the memory's); 2D DMA runs (a chunk's runs are charged
//! as one contiguous range from its first run).

use std::collections::{HashMap, VecDeque};

use crate::resource::Dir;
use crate::time::Cycle;

/// The configuration of one macro array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MacroConfig {
    /// The memory's name (`<node>.<memory>`).
    pub name: String,
    /// The memory's global range `[lo, hi)`.
    pub range: (u64, u64),
    pub banks: u64,
    pub subbanks: u64,
    pub width: u64,
    pub bank_bytes: u64,
    /// Offsets `[lo, hi)` from the base where the subbank is swizzled.
    pub swizzle: Vec<(u64, u64)>,
}

impl MacroConfig {
    /// The macro (bank x subbanks + subbank) of the word at global
    /// address `a`.
    fn macro_of(&self, a: u64) -> usize {
        let o = a - self.range.0;
        let bank = (o / self.bank_bytes) % self.banks;
        let mut sub = (o / self.width) % self.subbanks;
        if self.swizzle.iter().any(|&(lo, hi)| o >= lo && o < hi) {
            // The line (one row of the bank's subbanks) within the bank: a
            // bank holds `bank_bytes` of every `banks x bank_bytes`, so with
            // banks interleaved row by row (bank_bytes = one row) the line
            // is the row number above the banks, not the offset in the row.
            let row = self.subbanks * self.width;
            let line = o / (self.bank_bytes * self.banks) * (self.bank_bytes / row) + (o % self.bank_bytes) / row;
            sub ^= line % self.subbanks;
        }
        (bank * self.subbanks + sub) as usize
    }

    fn holds(&self, a: u64) -> bool {
        a >= self.range.0 && a < self.range.1
    }
}

/// How the bytes of a [`Part`] are laid out over its accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    /// `count` accesses of `bytes` each, at `base + j x stride` (the rows
    /// of an Atlas operand or of a partial-sum tile). Contiguous rows
    /// (`stride = bytes`) share a word on their boundary: the later row
    /// does not read it again.
    Rows {
        base: u64,
        count: u64,
        bytes: u64,
        stride: u64,
    },
    /// `bytes` from `base`, contiguous, in accesses of one bank row (the
    /// subbanks x width bytes at a row boundary) each, spread over the
    /// grant (a DMA chunk's side: one row per beat).
    Stream { base: u64, bytes: u64 },
    /// `bytes` in warps of `lanes` words of `word` bytes (a Muon). Lanes
    /// are `pitch` bytes apart and walk `pitch / word` columns: warp j,
    /// lane i is at `base + ((j / c) x lanes + i) x pitch + (j mod c) x
    /// word`, `c = pitch / word`. `pitch = word` is contiguous (row
    /// access); `pitch = n x word` reads (writes) down the columns of a
    /// matrix with rows of n words (column access). With `span` > 0 the
    /// lanes scatter instead: lane i of warp j is at the word
    /// `hash(base, j, i) mod (span / word)` from `base` (a gather or
    /// scatter over `span` bytes; deterministic per run); with `pitch` >
    /// `word` too, whole rows of `pitch` bytes are: the bytes walk each row
    /// contiguously, the rows at random rows of the span (a row gather, as
    /// a MoE dispatch's token rows).
    Lanes {
        base: u64,
        bytes: u64,
        lanes: u64,
        word: u64,
        pitch: u64,
        span: u64,
    },
}

/// One part of a chunk's traffic: a read or a write in a pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    pub dir: Dir,
    pub pattern: Pattern,
    /// Not in lockstep with the chunk's other parts: it only has to end
    /// with the chunk.
    pub elastic: bool,
}

impl Part {
    pub fn read(pattern: Pattern) -> Self {
        Self {
            dir: Dir::Read,
            pattern,
            elastic: false,
        }
    }

    pub fn write(pattern: Pattern) -> Self {
        Self {
            dir: Dir::Write,
            pattern,
            elastic: false,
        }
    }

    /// The part, elastic.
    pub fn elastic(self) -> Self {
        Self {
            elastic: true,
            ..self
        }
    }

    /// The first byte's address.
    fn base(&self) -> u64 {
        match self.pattern {
            Pattern::Rows { base, .. }
            | Pattern::Stream { base, .. }
            | Pattern::Lanes { base, .. } => base,
        }
    }

    /// The accesses over `dur` granted cycles: (due offset, words) with
    /// each word's address pushed into `words` (an access is the range
    /// `words[from..to]`).
    fn expand(&self, dur: u64, width: u64, row: u64, out: &mut Vec<Access>, words: &mut Vec<u64>) {
        let dur = dur.max(1);
        let mut push = |due: u64, f: &mut dyn FnMut(&mut Vec<u64>)| {
            let from = words.len() as u32;
            f(words);
            out.push(Access {
                due,
                dir: self.dir,
                elastic: self.elastic,
                from,
                to: words.len() as u32,
            });
        };
        // The words of `n` bytes at `a`.
        let run = |w: &mut Vec<u64>, a: u64, n: u64| {
            if n > 0 {
                w.extend((a / width..=(a + n - 1) / width).map(|i| i * width));
            }
        };
        match self.pattern {
            Pattern::Rows {
                base,
                count,
                bytes,
                stride,
            } => {
                let mut seen = None;
                for j in 0..count {
                    push(j * dur / count, &mut |w| {
                        let from = w.len();
                        run(w, base + j * stride, bytes);
                        if stride == bytes && seen.is_some() && w.get(from).copied() == seen {
                            w.remove(from);
                        }
                        if let Some(&l) = w.last() {
                            seen = Some(l);
                        }
                    });
                }
            }
            Pattern::Stream { base, bytes } => {
                let end = base + bytes;
                let n = if bytes == 0 {
                    0
                } else {
                    (end - 1) / row - base / row + 1
                };
                for j in 0..n {
                    let a = if j == 0 { base } else { (base / row + j) * row };
                    let len = ((base / row + j + 1) * row).min(end) - a;
                    push(j * dur / n, &mut |w| run(w, a, len));
                }
            }
            Pattern::Lanes {
                base,
                bytes,
                lanes,
                word,
                pitch,
                span,
            } => {
                let pitch = pitch.max(word);
                let cols = pitch / word;
                let warps = bytes.div_ceil(lanes * word);
                let slots = (span / word).max(1);
                for j in 0..warps {
                    let (rb, c) = (j / cols, j % cols);
                    // Lanes in one word share its access.
                    push(j * dur / warps, &mut |w| {
                        let from = w.len();
                        for i in 0..lanes {
                            let a = if span > 0 && pitch > word {
                                // Rows of `pitch` bytes at random rows of the span,
                                // contiguous within a row (a row gather).
                                let o = (j * lanes + i) * word;
                                let rows = (span / pitch).max(1);
                                base + mix(base ^ (o / pitch)) % rows * pitch + o % pitch
                            } else if span > 0 {
                                base + mix(base ^ (j << 20) ^ i) % slots * word
                            } else {
                                base + (rb * lanes + i) * pitch + c * word
                            };
                            // A lane word wider than a macro word takes each one it covers.
                            w.extend((a / width..=(a + word - 1) / width).map(|k| k * width));
                        }
                        w[from..].sort_unstable();
                        let mut n = from;
                        for k in from..w.len() {
                            if n == from || w[k] != w[n - 1] {
                                w[n] = w[k];
                                n += 1;
                            }
                        }
                        w.truncate(n);
                    });
                }
            }
        }
    }
}

/// A 64-bit mix (splitmix64's finalizer): the scatter addresses of `Lanes`.
fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// One expanded access: its due offset in the chunk and its words.
#[derive(Debug, Clone, Copy)]
struct Access {
    due: u64,
    dir: Dir,
    elastic: bool,
    from: u32,
    to: u32,
}

/// The busy cycles of one port: per cycle from `base` (a multiple of 64),
/// one bit for a high-priority (Atlas) access and one for a low-priority
/// one.
#[derive(Debug, Clone, Default)]
struct Cal {
    base: Cycle,
    hi: VecDeque<u64>,
    lo: VecDeque<u64>,
}

impl Cal {
    /// The first cycle at or after `t` that is free of the accesses in the
    /// mask `busy(hi, lo)`, taken in `hi` (or `lo`).
    fn take_where(&mut self, t: Cycle, high: bool, busy: impl Fn(u64, u64) -> u64) -> Cycle {
        let t = t.max(self.base);
        let mut i = ((t - self.base) / 64) as usize;
        let mut mask = !0u64 << ((t - self.base) % 64);
        loop {
            if i >= self.hi.len() {
                self.hi.resize(i + 1, 0);
                self.lo.resize(i + 1, 0);
            }
            let free = !busy(self.hi[i], self.lo[i]) & mask;
            if free != 0 {
                let b = free.trailing_zeros();
                if high {
                    self.hi[i] |= 1 << b;
                } else {
                    self.lo[i] |= 1 << b;
                }
                return self.base + i as u64 * 64 + b as u64;
            }
            i += 1;
            mask = !0;
        }
    }

    /// A low-priority access: the first cycle at or after `t` that is
    /// free.
    fn take(&mut self, t: Cycle) -> Cycle {
        self.take_where(t, false, |h, l| h | l)
    }

    /// A high-priority access: the first cycle at or after `t` with no
    /// high-priority access, and whether a low-priority one held it (it
    /// is then the caller's to move: the cycle's low bit is cleared).
    fn take_high(&mut self, t: Cycle) -> (Cycle, bool) {
        let c = self.take_where(t, true, |h, _| h);
        let (i, b) = (((c - self.base) / 64) as usize, (c - self.base) % 64);
        let held = self.lo[i] >> b & 1 == 1;
        self.lo[i] &= !(1 << b);
        (c, held)
    }

    /// Forgets the cycles before `now` (no access is booked before it).
    fn prune(&mut self, now: Cycle) {
        while now >= self.base + 64 && !self.hi.is_empty() {
            self.hi.pop_front();
            self.lo.pop_front();
            self.base += 64;
        }
        if self.hi.is_empty() {
            self.base = self.base.max(now / 64 * 64);
        }
    }
}

/// Who issued a chunk, for the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Requester {
    Atlas,
    Dma,
    Muon,
}

/// Counters of one macro array, by requester (Atlas, DMA, Muon).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
pub struct MacroStats {
    pub name: String,
    pub macros: u64,
    /// Accesses (an Atlas or partial-sum row, a DMA cycle, a Muon warp).
    pub accesses: [u64; 3],
    /// Words moved (one port-cycle each).
    pub words: [u64; 3],
    /// Cycles the requesters' accesses waited here for a port: the delays
    /// of lockstep accesses past their due cycles (with a DMA's whole chunk
    /// due at once, its row-by-row serialization too), and the cycles an
    /// elastic part here ran past the rest of its chunk.
    pub stall_cycles: [u64; 3],
}

/// One macro array: its configuration, a calendar per macro and port
/// (read, write), the owners of its low-priority cycles, and its
/// counters.
#[derive(Debug, Clone)]
pub(crate) struct MacroArray {
    cfg: MacroConfig,
    ports: Vec<[Cal; 2]>,
    /// (macro, port, cycle) -> the task (and its requester) whose
    /// low-priority access holds it.
    owners: HashMap<(u32, u8, Cycle), (u64, Requester)>,
    stats: MacroStats,
}

impl MacroArray {
    pub fn new(cfg: MacroConfig) -> Self {
        assert!(cfg.subbanks.is_power_of_two() || cfg.swizzle.is_empty());
        let n = (cfg.banks * cfg.subbanks) as usize;
        Self {
            stats: MacroStats {
                name: cfg.name.clone(),
                macros: n as u64,
                ..Default::default()
            },
            ports: vec![Default::default(); n],
            owners: HashMap::new(),
            cfg,
        }
    }

    pub fn stats(&self) -> MacroStats {
        self.stats.clone()
    }
}

/// Scratch buffers of [`book`], kept across chunks.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    access: Vec<(usize, Access)>,
    part: Vec<Access>,
    words: Vec<u64>,
    count: Vec<(usize, u32)>,
    /// By task: cycles its end moved because Atlas accesses moved its
    /// low-priority accesses past it, not yet added to its end event.
    debt: HashMap<u64, u64>,
    /// By task with low-priority accesses: the latest end of its chunks
    /// (with the moves).
    ends: HashMap<u64, Cycle>,
    /// By in-order pipeline (PE): the end of its last chunk's accesses.
    pipes: HashMap<u32, Cycle>,
}

impl Scratch {
    /// The cycles task `gid`'s end moves (and forgets them).
    pub fn take_debt(&mut self, gid: u64) -> u64 {
        self.debt.remove(&gid).unwrap_or(0)
    }
}

/// A low-priority access of task `g` moved to cycle `to`: the task ends
/// after it; returns the cycles its end moved.
fn moved(ends: &mut HashMap<u64, Cycle>, debt: &mut HashMap<u64, u64>, g: u64, to: Cycle) -> u64 {
    let e = ends.entry(g).or_insert(to + 1);
    let d = (to + 1).saturating_sub(*e);
    *e += d;
    if d > 0 {
        *debt.entry(g).or_default() += d;
    }
    d
}

/// Books the parts of a chunk granted `[start, end)` on the macro arrays
/// that hold them; returns the end of the chunk's last access (`end` when
/// no part is in a macro array).
#[allow(clippy::too_many_arguments)]
pub(crate) fn book(
    arrays: &mut [MacroArray],
    parts: &[Part],
    start: Cycle,
    end: Cycle,
    now: Cycle,
    who: Requester,
    gid: u64,
    pipe: Option<u32>,
    s: &mut Scratch,
) -> Cycle {
    s.access.clear();
    s.words.clear();
    let dur = end.saturating_sub(start);
    let mut tmp = std::mem::take(&mut s.part);
    for p in parts {
        let Some(ai) = arrays.iter().position(|a| a.cfg.holds(p.base())) else {
            continue;
        };
        tmp.clear();
        let c = &arrays[ai].cfg;
        p.expand(dur, c.width, c.subbanks * c.width, &mut tmp, &mut s.words);
        s.access.extend(tmp.iter().map(|&a| (ai, a)));
    }
    s.part = tmp;
    if s.access.is_empty() {
        return end;
    }
    for a in arrays.iter_mut() {
        for p in &mut a.ports {
            p[0].prune(now);
            p[1].prune(now);
        }
        if a.owners.len() > 1 << 16 {
            a.owners.retain(|k, _| k.2 >= now);
        }
    }
    let high = who == Requester::Atlas;
    if s.ends.len() > 1 << 12 {
        s.ends.retain(|_, e| *e >= now);
    }
    // The lockstep accesses in due order (at one due cycle, in part
    // order), then the elastic ones.
    s.access.sort_by_key(|x| (x.1.elastic, x.1.due));
    // An in-order pipeline (an Atlas, a Muon core) starts a chunk's
    // accesses once its previous chunk's are done: the flow plane does not
    // see a chunk that the macros made longer.
    let shift = pipe
        .and_then(|p| s.pipes.get(&p))
        .map_or(0, |&free| free.saturating_sub(start));
    let start = start + shift;
    let w = who as usize;
    let mut slip = 0u64;
    let mut last = end + shift;
    let mut stalled = vec![0u64; arrays.len()];
    for &(ai, a) in &s.access {
        let arr = &mut arrays[ai];
        let ready = if a.elastic {
            start
        } else {
            start + a.due + slip
        };
        // Words per macro.
        s.count.clear();
        for &word in &s.words[a.from as usize..a.to as usize] {
            let m = arr.cfg.macro_of(word);
            match s.count.iter_mut().find(|c| c.0 == m) {
                Some(c) => c.1 += 1,
                None => s.count.push((m, 1)),
            }
        }
        let port = (a.dir == Dir::Write) as usize;
        let mut done = ready;
        for &(m, k) in &s.count {
            for _ in 0..k {
                let c = if high {
                    let (c, held) = arr.ports[m][port].take_high(ready);
                    // An Atlas access moves the low-priority one that held
                    // its cycle to the next free cycle: its task ends that
                    // much later.
                    if held {
                        let (g, wq) = arr
                            .owners
                            .remove(&(m as u32, port as u8, c))
                            .expect("owner");
                        let to = arr.ports[m][port].take(c + 1);
                        arr.owners.insert((m as u32, port as u8, to), (g, wq));
                        let d = moved(&mut s.ends, &mut s.debt, g, to);
                        arr.stats.stall_cycles[wq as usize] += d;
                    }
                    c
                } else {
                    let c = arr.ports[m][port].take(ready);
                    arr.owners.insert((m as u32, port as u8, c), (gid, who));
                    c
                };
                done = done.max(c);
            }
        }
        if a.elastic {
            // The lockstep accesses come first: `last` is their end.
            stalled[ai] += (done + 1).saturating_sub(last);
        } else {
            slip += done - ready;
            stalled[ai] += done - ready;
        }
        last = last.max(done + 1);
        arr.stats.accesses[w] += 1;
        arr.stats.words[w] += (a.to - a.from) as u64;
    }
    for (a, st) in arrays.iter_mut().zip(stalled) {
        a.stats.stall_cycles[w] += st;
    }
    if !high {
        let e = s.ends.entry(gid).or_insert(last);
        *e = (*e).max(last);
    }
    if let Some(p) = pipe {
        s.pipes.insert(p, last);
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    fn array(subbanks: u64, swizzle: bool) -> MacroArray {
        MacroArray::new(MacroConfig {
            name: "smem".into(),
            range: (0, 1 << 20),
            banks: 1,
            subbanks,
            width: 32,
            bank_bytes: 1 << 20,
            swizzle: if swizzle { vec![(0, 1 << 20)] } else { vec![] },
        })
    }

    fn run(a: &mut [MacroArray], parts: &[Part], start: Cycle, end: Cycle) -> Cycle {
        book(
            a,
            parts,
            start,
            end,
            0,
            Requester::Muon,
            1,
            None,
            &mut Scratch::default(),
        )
    }

    #[test]
    fn full_width_stream_fits_its_grant() {
        // 8 macros x 32 B: 4 KiB in 16 cycles is 256 B per cycle.
        let mut a = [array(8, false)];
        let p = Part::write(Pattern::Stream {
            base: 0,
            bytes: 4096,
        });
        assert_eq!(run(&mut a, &[p], 0, 16), 16);
        assert_eq!(a[0].stats.stall_cycles[2], 0);
    }

    #[test]
    fn two_streams_on_the_same_macros_serialize() {
        let mut a = [array(8, false)];
        let p = Part::write(Pattern::Stream {
            base: 0,
            bytes: 4096,
        });
        assert_eq!(run(&mut a, &[p], 0, 16), 16);
        // The second stream finds every write port busy until cycle 16.
        assert_eq!(run(&mut a, &[p], 0, 16), 32);
        // Reads use the other port: no conflict.
        let r = Part::read(Pattern::Stream {
            base: 0,
            bytes: 4096,
        });
        assert_eq!(run(&mut a, &[r], 0, 16), 16);
    }

    #[test]
    fn column_warps_conflict_and_the_swizzle_spreads_them() {
        // 16 lanes x 4 B down a column of 16-word (64 B) rows: words 2i,
        // on macros 0, 2, 4, 6 only: 4 words per macro, 4 cycles a warp.
        let col = Part::write(Pattern::Lanes {
            base: 0,
            bytes: 64 * 16,
            lanes: 16,
            word: 4,
            pitch: 64,
            span: 0,
        });
        let mut a = [array(8, false)];
        // 16 warps due one per cycle.
        assert_eq!(run(&mut a, &[col], 0, 16), 64);
        // XOR with the 256 B line: two words per macro, 2 cycles a warp.
        let mut a = [array(8, true)];
        assert_eq!(run(&mut a, &[col], 0, 16), 32);
        // A row warp (64 B contiguous) takes 2 macros once: 1 cycle.
        let row = Part::write(Pattern::Lanes {
            base: 0,
            bytes: 64 * 16,
            lanes: 16,
            word: 4,
            pitch: 4,
            span: 0,
        });
        let mut a = [array(8, false)];
        assert_eq!(run(&mut a, &[row], 0, 16), 16);
    }

    #[test]
    fn the_swizzle_spreads_columns_with_banks_interleaved_by_row() {
        // 8 x 32 B, bank_bytes one 256 B row (the "flat" map), 16 lanes
        // 256 B apart: unswizzled every lane is on macro 0, 16 cycles a
        // warp; swizzled the 16 rows cover the 8 macros twice, 2 cycles.
        let cfg = |banks: u64, swizzle: bool| MacroConfig {
            name: "smem".into(),
            range: (0, 1 << 20),
            banks,
            subbanks: 8,
            width: 32,
            bank_bytes: 256,
            swizzle: if swizzle { vec![(0, 1 << 20)] } else { vec![] },
        };
        let col = Part::write(Pattern::Lanes {
            base: 0,
            bytes: 64 * 16,
            lanes: 16,
            word: 4,
            pitch: 256,
            span: 0,
        });
        assert_eq!(run(&mut [MacroArray::new(cfg(1, false))], &[col], 0, 16), 256);
        assert_eq!(run(&mut [MacroArray::new(cfg(1, true))], &[col], 0, 16), 32);
        // Two banks, rows alternating: each bank sees every other row, 8
        // lanes on 8 different macros after the swizzle, 1 cycle a warp.
        assert_eq!(run(&mut [MacroArray::new(cfg(2, true))], &[col], 0, 16), 16);
    }

    #[test]
    fn scattered_lanes_land_on_random_macros() {
        // 16 lanes x 4 B at random words of 64 KiB on 8 x 32 B macros:
        // about 2 lanes a macro, the busiest one sets the warp (3-5 cycles,
        // the most loaded of 8 bins of 16 balls); more macros, fewer cycles.
        let gather = Part::read(Pattern::Lanes {
            base: 0,
            bytes: 64 * 64,
            lanes: 16,
            word: 4,
            pitch: 4,
            span: 64 << 10,
        });
        let n8 = run(&mut [array(8, false)], &[gather], 0, 64);
        assert!((3 * 64..=5 * 64).contains(&n8), "{n8}");
        let n32 = run(&mut [array(32, false)], &[gather], 0, 64);
        assert!(n32 < n8 && n32 >= 2 * 64, "{n32} vs {n8}");
    }

    #[test]
    fn row_gathers_are_contiguous_within_a_row() {
        // 256 B rows at random rows of 64 KiB, 16 lanes x 4 B: each warp
        // reads 64 B of one row, 2 macros, 1 cycle, as a contiguous read.
        let rows = Part::read(Pattern::Lanes {
            base: 0,
            bytes: 64 * 64,
            lanes: 16,
            word: 4,
            pitch: 256,
            span: 64 << 10,
        });
        assert_eq!(run(&mut [array(8, false)], &[rows], 0, 64), 64);
    }

    #[test]
    fn vertical_banks_are_separate_macros() {
        let mut a = [MacroArray::new(MacroConfig {
            name: "smem".into(),
            range: (0, 1 << 20),
            banks: 2,
            subbanks: 8,
            width: 32,
            bank_bytes: 1 << 19,
            swizzle: vec![],
        })];
        let lo = Part::write(Pattern::Stream {
            base: 0,
            bytes: 4096,
        });
        let hi = Part::write(Pattern::Stream {
            base: 1 << 19,
            bytes: 4096,
        });
        assert_eq!(run(&mut a, &[lo], 0, 16), 16);
        assert_eq!(run(&mut a, &[hi], 0, 16), 16);
    }

    #[test]
    fn an_elastic_part_fills_free_cycles() {
        // A lockstep stream on macros 0-3 every cycle and an elastic one
        // on the same words: the elastic words wait for free cycles but
        // never delay the lockstep stream.
        let mut a = [array(8, false)];
        let lock = Part::read(Pattern::Rows {
            base: 0,
            count: 16,
            bytes: 128,
            stride: 256,
        });
        let el = Part::read(Pattern::Rows {
            base: 0,
            count: 16,
            bytes: 128,
            stride: 256,
        })
        .elastic();
        assert_eq!(run(&mut a, &[lock, el], 0, 16), 32);
        // On the free macros 4-7 it fits in the grant.
        let mut a = [array(8, false)];
        let el = Part::read(Pattern::Rows {
            base: 128,
            count: 16,
            bytes: 128,
            stride: 256,
        })
        .elastic();
        assert_eq!(run(&mut a, &[lock, el], 0, 16), 16);
    }

    #[test]
    fn an_atlas_access_moves_a_muon_access_and_its_task_pays() {
        let mut a = [array(8, false)];
        let mut s = Scratch::default();
        let p = Part::read(Pattern::Stream {
            base: 0,
            bytes: 256,
        });
        // Muon (task 7) holds every macro's read port at cycle 0.
        assert_eq!(book(&mut a, &[p], 0, 1, 0, Requester::Muon, 7, None, &mut s), 1);
        // Atlas takes cycle 0 anyway; the Muon access moves to cycle 1.
        assert_eq!(book(&mut a, &[p], 0, 1, 0, Requester::Atlas, 8, None, &mut s), 1);
        assert_eq!(s.take_debt(7), 1);
        assert_eq!(s.take_debt(7), 0);
        // A DMA (low priority) now finds cycles 0 and 1 busy.
        assert_eq!(book(&mut a, &[p], 0, 1, 0, Requester::Dma, 9, None, &mut s), 3);
    }

    #[test]
    fn outside_every_array_is_untimed() {
        let mut a = [array(8, false)];
        let p = Part::write(Pattern::Stream {
            base: 2 << 20,
            bytes: 1 << 20,
        });
        assert_eq!(run(&mut a, &[p], 3, 5), 5);
    }

    #[test]
    fn contiguous_rows_share_their_boundary_word() {
        // 17 B rows back to back: 32 rows are 544 B, 17 words, not 32+.
        let mut a = [array(8, false)];
        let p = Part::read(Pattern::Rows {
            base: 0,
            count: 32,
            bytes: 17,
            stride: 17,
        });
        run(&mut a, &[p], 0, 32);
        assert_eq!(a[0].stats.words[2], 17);
    }

    #[test]
    fn calendar_prunes_and_takes_free_cycles() {
        let mut c = Cal::default();
        assert_eq!(c.take(5), 5);
        assert_eq!(c.take(5), 6);
        assert_eq!(c.take(200), 200);
        c.prune(130);
        assert_eq!(c.base, 128);
        assert_eq!(c.take(130), 130);
        assert_eq!(c.take(199), 199);
        assert_eq!(c.take(199), 201);
    }
}
