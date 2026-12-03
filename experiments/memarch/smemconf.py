"""Cycle model of every requester of a banked smem at once (options B and C).

The flow simulator sees smem as pooled read and write bandwidth; this model
places every access on a macro and gives two efficiencies that the
simulator then applies as caps:

  atlas: Atlas operand bytes per cycle / W_a, with Atlas reading as fast as
         its port allows and everything else at its full-rate demand.
  muon:  Muon warp accesses per cycle per core (1.0 = 64 B/cycle), with
         Muon issuing as fast as it can and everything else at demand.

Requesters (rates in bytes per cycle at full Atlas rate, archs.smem_streams):
  atlas   reads the ping halves of the A and B chunk buffers, lines in the
          ratio of their bytes (a_share lines of A per line of B), up to
          W_a bytes per cycle (the Atlas port).
  dma     writes the pong halves (the next chunks) sequentially, up to W_a.
  acc     B only: partial-sum spills and S/C writes, read and written
          sequentially in the accumulator region, up to W_a each way.
  muon    2 cores x 16 lanes through the Muon crossbar (muonxbar's Omega
          routing and address patterns), alternating a read warp and a write
          warp of the workload's patterns.

Address map, two directions: a bank is a high-order address field (one
contiguous range per bank); inside a bank, lines of `width` bits interleave
over its S subbanks (low-order), with the optional XOR swizzle
(subbank ^= row mod S). The allocator puts the buffers round-robin on banks
in the order a0 b0 a1 b1 acc m0 m1 (A, B ping/pong, accumulators, Muon
per core) and staggers the buffers that share a bank across its subbanks.
With `layout="flat"` every bank is low-order interleave too, and buffers
are staggered the same way over all columns. A macro serves one
row per cycle per port: `ports="1r1w"` (default, the catalogue's macros):
reads and writes have separate ports; `"1rw"`: one port for both (a
single-port macro), so double buffering only works when ping and pong land
in different macros.

Each cycle, Atlas is served first (`prio="atlas"`, default; "fair": every
requester in a rotating order) and the others in a rotating order behind
it; within a requester, its oldest lines first. Unserved lines wait (in order) for the next cycle.
"""

from __future__ import annotations

import random

import muonxbar

BANK_SPAN = 1 << 24        # bytes of address space per bank (high-order bank field)
CYCLES = 1500
WARMUP = 300
LAST: dict = {}            # served fraction of each rate-limited stream in the last simulate()


def placer(d, layout: str):
    """word address -> (macro, row)."""
    wpr = max(1, d.width // 32)
    S = d.subbanks
    if layout == "flat":
        return lambda w: muonxbar.place(w, d.banks, d.subbanks, wpr, d.swizzle)

    def place(w):
        bank, local = divmod(w * 4, BANK_SPAN)
        line = local // (wpr * 4)
        sb, row = line % S, line // S
        if d.swizzle:
            sb ^= row % S
        return bank % d.banks * S + sb, row
    return place


def allocate(d, sizes: dict, line: int, layout: str) -> dict:
    """name -> (base byte address, size)."""
    regs = {}
    row_bytes = d.banks * d.subbanks * line
    foot = max(1, d.atlas_port // 2 // line)
    if layout == "flat":
        # One address range; each buffer starts on a fresh row, shifted by one
        # Atlas stream footprint (W_a / 2) from the previous buffer, so the
        # streams that run together (A and B ping, then pong) start on
        # different columns.
        base = 0
        for j, name in enumerate(sizes):
            size = max(line, -(-sizes[name] // line) * line)
            start = -(-base // row_bytes) * row_bytes + (j * foot % (d.banks * d.subbanks)) * line
            regs[name] = (start, size)
            base = start + size
        return regs
    # Banks round-robin in the order the buffers are read together (a0 b0 acc),
    # then the DMA's (a1 b1), then Muon's. In a shared bank the allocator
    # shifts each next buffer by one Atlas stream's footprint (W_a / 2 per
    # cycle) so streams that run together start on different subbanks.
    names = [n for n in ("a0", "b0", "acc", "a1", "b1", "m0", "m1") if n in sizes]
    per_bank = {}
    for i, name in enumerate(names):
        per_bank.setdefault(i % d.banks, []).append(name)
    row_bytes = d.subbanks * line
    for bank, group in per_bank.items():
        base = bank * BANK_SPAN
        for j, name in enumerate(group):
            size = max(line, -(-sizes[name] // line) * line)
            stagger = (j * foot % d.subbanks) * line
            start = -(-base // row_bytes) * row_bytes + stagger
            regs[name] = (start, size)
            base = start + size
    return regs


class Stream:
    """A sequential line stream over a region: `rate` bytes per cycle
    (None: as fast as `port` allows), at most `port` bytes per cycle."""

    def __init__(self, name, regions, line, rate, port, write, place, order=None):
        self.name, self.regions, self.line, self.write = name, regions, line, write
        self.rate, self.port, self.place = rate, port, place
        self.ptr = [0] * len(regions)
        self.order = order or list(range(len(regions)))   # region of each next line, cyclic
        self.turn = 0
        self.tokens = 0.0
        self.pending = []           # (macro, row)
        self.done = 0               # bytes served after warm-up

    def fill(self):
        cap = self.port // self.line if self.port >= self.line else 1
        if self.rate is None:
            want = cap
        else:
            self.tokens = min(self.tokens + self.rate, 4 * self.port)
            want = min(cap, int(self.tokens // self.line))
        while len(self.pending) < want:
            r = self.order[self.turn]
            base, size = self.regions[r]
            addr = base + self.ptr[r]
            self.ptr[r] = (self.ptr[r] + self.line) % size
            self.turn = (self.turn + 1) % len(self.order)
            self.pending.append(self.place(addr // 4))
            if self.rate is not None:
                self.tokens -= self.line

    def step(self, rd, wr, ports, count):
        busy = wr if self.write else rd
        other = rd if self.write else wr
        served = 0
        budget = max(1, self.port // self.line)
        keep = []
        for m, row in self.pending:
            ok = served < budget and busy.get(m, row) == row and (ports == "1r1w" or other.get(m, row) == row)
            if ok:
                busy[m] = row
                if ports != "1r1w":
                    other[m] = row
                served += 1
            else:
                keep.append((m, row))
        self.pending = keep
        if count:
            self.done += served * self.line


class Muon:
    """Two cores of 16 lanes through the crossbar, alternating a read warp
    (pattern rpat) and a write warp (wpat); `rate` bytes per cycle per core
    (None: as fast as possible)."""

    def __init__(self, d, rpat, wpat, rate, regions, place, rng):
        self.lanes, self.cores = 16, 2
        self.d, self.rpat, self.wpat, self.rate = d, rpat, wpat, rate
        self.regions, self.place, self.rng = regions, place, rng
        macros = d.banks * d.subbanks
        n_in = self.lanes * self.cores
        r = d.radix if d.radix and d.radix < max(n_in, macros) else None
        self.k, self.n = muonxbar._shape(n_in, macros, r)
        self.radix = r
        self.pending = [[] for _ in range(self.cores)]
        self.write = [False] * self.cores
        self.issued = [0] * self.cores
        self.tokens = [0.0] * self.cores
        self.done = 0               # warps completed after warm-up
        pats = [p for p in (rpat, wpat) if p]
        self.only = pats[0] if len(pats) == 1 else None

    def fill(self):
        for c in range(self.cores):
            if self.pending[c]:
                continue
            if self.rate is not None:
                self.tokens[c] = min(self.tokens[c] + self.rate, 256)
                if self.tokens[c] < 64:
                    continue
                self.tokens[c] -= 64
            if self.only:
                wr = self.only == self.wpat and not self.rpat
                pat = self.only
            else:
                wr = self.write[c]
                pat = self.wpat if wr else self.rpat
                self.write[c] = not wr
            ws = muonxbar.addresses(pat, self.lanes, self.issued[c], self.regions[c], self.rng)
            self.issued[c] += 1
            d = self.d
            self.pending[c] = [(c * self.lanes + l, *self.place(w), wr)
                               for l, w in enumerate(ws)]

    def step(self, rd, wr, ports, count, prio):
        busy_link = {}
        order = [(c, i) for c in range(self.cores) for i in range(len(self.pending[c]))]
        if order:
            p = prio % len(order)
            order = order[p:] + order[:p]
        granted = {c: set() for c in range(self.cores)}
        for c, i in order:
            src, m, row, w = self.pending[c][i]
            busy, other = (wr, rd) if w else (rd, wr)
            if busy.get(m, row) != row or (ports != "1r1w" and other.get(m, row) != row):
                continue
            path = muonxbar.links(src, m, self.k, self.n, self.radix) if self.k else []
            if any(busy_link.get(l, (m, row)) != (m, row) for l in path):
                continue
            busy[m] = row
            if ports != "1r1w":
                other[m] = row
            for l in path:
                busy_link[l] = (m, row)
            granted[c].add(i)
        for c in range(self.cores):
            if granted[c]:
                self.pending[c] = [x for j, x in enumerate(self.pending[c]) if j not in granted[c]]
                if not self.pending[c] and count:
                    self.done += 1


def simulate(d, st: dict, greedy: str, ports: str = "1r1w", layout: str = "banked", seed: int = 1,
             prio: str = "atlas") -> float:
    """Efficiency of the `greedy` requester ('atlas' or 'muon') with the
    others at their demand rates `st` (archs.smem_streams)."""
    rng = random.Random(seed)
    wpr = max(1, d.width // 32)
    line = d.width // 8
    place = placer(d, layout)
    sizes = {"a0": st["a_buf"], "b0": st["b_buf"], "a1": st["a_buf"], "b1": st["b_buf"],
             "acc": st["acc_buf"], "m0": 64 << 10, "m1": 64 << 10}
    regs = allocate(d, sizes, line, layout)
    wa = d.atlas_port
    # A and B lines in the ratio of their bytes (inner product: A feeds 32
    # columns, B the tile's rows: a_share = rows / 32 lines of A per line of B).
    share = max(1, round(st.get("a_share", 1)))
    streams = [Stream("atlas", [regs["a0"], regs["b0"]], line, None if greedy == "atlas" else st["atlas"] or None,
                      wa, False, place, order=[0] * share + [1])]
    if greedy != "atlas" and not st["atlas"]:
        streams = []
    if st["dma"]:
        streams.append(Stream("dma", [regs["a1"], regs["b1"]], line, st["dma"], wa, True, place))
    if st["acc_rd"]:
        streams.append(Stream("acc_rd", [regs["acc"]], line, st["acc_rd"], wa, False, place))
    if st["acc_wr"]:
        streams.append(Stream("acc_wr", [regs["acc"]], line, st["acc_wr"], wa, True, place))
    muon = None
    if st["muon_rpat"] or st["muon_wpat"]:
        rate = None if greedy == "muon" else st["muon"]
        if rate is None or rate > 0:
            muon = Muon(d, st["muon_rpat"], st["muon_wpat"], rate, [regs["m0"][0] // 4, regs["m1"][0] // 4], place, rng)
    if greedy == "muon" and muon is None:
        return 1.0
    actors = streams + ([muon] if muon else [])
    for cyc in range(CYCLES):
        count = cyc >= WARMUP
        for a in actors:
            a.fill()
        rd, wr = {}, {}
        # Atlas first when it has priority; the others rotate behind it.
        first = [actors[0]] if prio == "atlas" and streams and streams[0].name == "atlas" else []
        rest = actors[len(first):]
        p = cyc % max(1, len(rest))
        for a in first + rest[p:] + rest[:p]:
            if a is muon:
                a.step(rd, wr, ports, count, cyc)
            else:
                a.step(rd, wr, ports, count)
    n = CYCLES - WARMUP
    # Served fraction of every rate-limited stream (1.0: it keeps up with its demand).
    LAST.clear()
    LAST.update({a.name: min(1.0, a.done / n / a.rate) for a in streams if a.rate})
    if greedy == "atlas":
        return min(1.0, streams[0].done / n / wa)
    return min(1.0, muon.done / n / muon.cores)


def efficiencies(d, st: dict, ports: str = "1r1w", layout: str = "banked", prio: str = "atlas") -> dict:
    return {"atlas": simulate(d, st, "atlas", ports, layout, prio=prio) if st["atlas"] else 1.0,
            "muon": simulate(d, st, "muon", ports, layout, prio=prio)}
