"""Area model of the SM memory architectures: SRAM macros, crossbars, logic.

SRAM macros are the two-port (1R1W) register files of the memory compiler
at hand. Its quick-reference table (under NDA, not in this repository) is
exactly linear per column mux, so the table *is* the formula below, and
only its fitted coefficients live here (`Catalogue`; the fit is
`python/r2sim/memsearch/fit_catalogue.py` on the memsearch branch, which
reproduces every entry to better than 0.01 %). For a macro of `words`
words of `io` bits with column mux `mux` (1, 2 or 4):

    area = cell * words * io + col[mux] * io * mux + row[mux] * words / mux + fixed[mux]

cells, a column periphery per physical column (io * mux), a row periphery
per physical row (words / mux) and a fixed block. The compiler offers 8 to
256 physical rows and 16 to 288 columns, so the deepest macro of 32 bits
is 1024 words (mux 4, 32 Kbit), of 64 bits 1024 words (64 Kbit), of 128
bits 512 words and of 256 bits 256 words; deeper arrays stack macros and
one is active per access. Below a few Kbit the periphery dominates and the
area per bit climbs steeply.

Crossbar and logic constants come from params/logic.yaml (placeholders).
`python3 area.py` prints the catalogue and the area per bit of the macro
shapes the designs use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

PARAMS = Path(__file__).parent / "params"


def load_logic(path: Path = PARAMS / "logic.yaml") -> dict:
    """Flat `key: value` YAML (no dependency on PyYAML)."""
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            out[k] = v == "true" if v in ("true", "false") else float(v)
    return out


# ------------------------------------------------------------------ SRAM
@dataclass(frozen=True)
class Macro:
    """One compiler instance: `words` words of `io` bits, column mux `mux`."""

    words: int
    io: int
    mux: int
    area: float  # um^2

    @property
    def bits(self) -> int:
        return self.words * self.io


@dataclass(frozen=True)
class Array:
    """A bank's storage: `slices` macros side by side (driven together to
    make the bank's width) times `stacks` macros in depth (one active per
    access), all of one shape."""

    slices: int
    stacks: int
    macro: Macro

    @property
    def macros(self) -> int:
        return self.slices * self.stacks

    @property
    def area(self) -> float:
        return self.macros * self.macro.area

    @property
    def bits(self) -> int:
        return self.macros * self.macro.bits

    def describe(self) -> str:
        return f"{self.slices}x{self.stacks} of {self.macro.words}x{self.macro.io} mux{self.macro.mux}"


@dataclass(frozen=True)
class Catalogue:
    """The fitted compiler (see the module docstring)."""

    cell: float = 0.0907  # um^2 per bit
    col: tuple[float, float, float] = (10.8002, 8.5322, 7.8518)  # per physical column, mux 1, 2, 4
    row: tuple[float, float, float] = (3.9053, 3.9226, 3.9226)  # per physical row
    fixed: tuple[float, float, float] = (464.92, 368.92, 339.50)  # per macro
    muxes: tuple[int, int, int] = (1, 2, 4)
    rows: tuple[int, int] = (8, 256)  # physical rows the compiler offers
    cols: tuple[int, int] = (16, 288)  # physical columns
    slice_bits: int = 256  # the widest slice this model uses (a power of two; the compiler goes to 288)

    def macro(self, words: int, io: int) -> Macro | None:
        """The cheapest legal macro of `words` x `io`, or None if the
        compiler has no such shape."""
        best = None
        for i, mux in enumerate(self.muxes):
            if words % mux:
                continue
            rows, cols = words // mux, io * mux
            if not (self.rows[0] <= rows <= self.rows[1] and self.cols[0] <= cols <= self.cols[1]):
                continue
            area = self.cell * words * io + self.col[i] * cols + self.row[i] * rows + self.fixed[i]
            if best is None or area < best.area:
                best = Macro(words, io, mux, area)
        return best

    def max_words(self, io: int) -> int:
        """The deepest macro of `io` bits."""
        return max((self.rows[1] * mux for mux in self.muxes if io * mux <= self.cols[1]), default=0)

    def build(self, width_bits: int, words: int) -> Array:
        """A bank `width_bits` wide and `words` deep from the cheapest
        arrangement of one macro shape: slices of `io` bits side by side
        (every power of two from the compiler's narrowest column count to
        `slice_bits`), stacked as deep as the compiler allows, the depth
        rounded up to a power of two as the compiler's word counts are."""
        best = None
        io = self.cols[0]
        while io <= self.slice_bits:
            if io >= width_bits or width_bits % io == 0:
                slices = max(1, -(-width_bits // io))
                deepest = self.max_words(io)
                if deepest:
                    stacks = -(-words // deepest)
                    per = max(-(-words // stacks), self.rows[0])
                    p = 1
                    while p < per:
                        p *= 2
                    macro = self.macro(p, io)
                    if macro is not None:
                        a = Array(slices, stacks, macro)
                        if best is None or (a.area, a.macros) < (best.area, best.macros):
                            best = a
            io *= 2
        if best is None:
            raise ValueError(f"no macro for a bank of {width_bits} bits x {words} words")
        return best


CATALOGUE = Catalogue()
MIN_W, MAX_W = CATALOGUE.cols[0], CATALOGUE.slice_bits  # bank widths this model builds


def bank(width_bits: int, words: int) -> Array | None:
    """The cheapest array for a bank, or None if no macro shape fits."""
    if not MIN_W <= width_bits <= MAX_W:
        return None
    try:
        return CATALOGUE.build(width_bits, words)
    except ValueError:
        return None


# ----------------------------------------------------------- crossbars, logic
def xbar_area(n_in: int, n_out: int, w: int, radix: int | None, logic: dict,
              pipelined: bool = False) -> float:
    """Crossbar of `w`-bit ports. radix None (or >= N): full crossbar."""
    k_xp, k_reg = logic["k_xp"], logic["k_reg"]
    n = max(n_in, n_out)
    if radix is None or radix >= n:
        area, stages = k_xp * n_in * n_out * w, 1
    else:
        stages = math.ceil(math.log(n, radix) - 1e-9)
        area = k_xp * stages * math.ceil(n / radix) * radix * radix * w
    if pipelined:
        area += k_reg * n * w * stages
    return area


def rotator_area(lanes: int, w: int, logic: dict) -> float:
    """Log-depth barrel rotator / XOR swizzle on a port of `lanes` x `w` bits:
    log2(lanes) stages of one MUX2 per bit."""
    return logic["k_xp"] * lanes * w * math.ceil(math.log2(max(2, lanes)))


def arbiter_area(requesters: int, banks: int, logic: dict) -> float:
    return logic["k_arb"] * requesters * banks


if __name__ == "__main__":
    c = CATALOGUE
    print(f"catalogue: cell {c.cell} um^2/bit; per mux {c.muxes}: col {c.col}, row {c.row}, fixed {c.fixed}")
    print(f"{'width':>6} " + " ".join(f"{d:>7}" for d in (64, 256, 1024, 4096, 16384)) + "   um^2/bit of a bank, words deep")
    for w in (32, 64, 128, 256):
        cells = []
        for d in (64, 256, 1024, 4096, 16384):
            a = bank(w, d)
            cells.append(f"{a.area / (w * d):7.3f}" if a else f"{'-':>7}")
        print(f"{w:6d} " + " ".join(cells) + f"   deepest macro {c.max_words(w)} words")
