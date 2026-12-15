"""Area and energy model of the SM memory architectures: SRAM macros,
crossbars, logic.

SRAM macros are the two-port (1R1W) register files of the memory compiler
at hand. Its quick-reference table (under NDA, not in this repository) is
exactly linear per column mux and periphery Vt, so the table *is* the
formula below, and only its fitted coefficients live here (`Catalogue`;
the fit is `fit_catalogue.py`, which reproduces every area, energy and
leakage entry to better than 0.1 %). For a macro of `words` words of `io`
bits with column mux `mux` (1, 2 or 4):

    y = cell * words * io + col[mux] * io * mux + row[mux] * words / mux + fixed[mux]

for y the area (um^2), the energy of one read or write access (pJ, the
table's charge per access at the corner's supply) and the leakage (uW):
cells, a column periphery per physical column (io * mux), a row periphery
per physical row (words / mux) and a fixed block. The energy and leakage
are at the corner `Catalogue.corner` with the periphery Vt
`Catalogue.vt`: lvt meets a 1 GHz cycle at tt 0.8 V 85 C in every shape
with a tenth of ulvt's leakage. The compiler offers 8 to 256 physical
rows and 16 to 288 columns, so the deepest macro of 32 bits is 1024 words
(mux 4, 32 Kbit), of 64 bits 1024 words (64 Kbit), of 128 bits 512 words
and of 256 bits 256 words; deeper arrays stack macros and one is active
per access. Below a few Kbit the periphery dominates and the area and
energy per bit climb steeply.

Crossbar and logic constants come from params/logic.yaml (placeholders).
`python3 area.py` prints the catalogue and the area, energy and leakage
per bit of the macro shapes the designs use.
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
    """One compiler instance: `words` words of `io` bits, column mux `mux`;
    its area (um^2), energy per read and per write access (pJ) and leakage
    (uW) at the catalogue's corner."""

    words: int
    io: int
    mux: int
    area: float
    e_read: float = 0.0
    e_write: float = 0.0
    leak: float = 0.0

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

    @property
    def e_read(self) -> float:
        """pJ of one access of the bank: every slice's macro, one stack."""
        return self.slices * self.macro.e_read

    @property
    def e_write(self) -> float:
        return self.slices * self.macro.e_write

    @property
    def leak(self) -> float:
        """uW of every macro, active or not."""
        return self.macros * self.macro.leak

    def describe(self) -> str:
        return f"{self.slices}x{self.stacks} of {self.macro.words}x{self.macro.io} mux{self.macro.mux}"


@dataclass(frozen=True)
class Catalogue:
    """The fitted compiler (see the module docstring). Every coefficient
    tuple is per column mux (1, 2, 4)."""

    cell: float = 0.0907  # um^2 per bit
    col: tuple[float, float, float] = (10.8002, 8.5322, 7.8518)  # per physical column, mux 1, 2, 4
    row: tuple[float, float, float] = (3.9053, 3.9226, 3.9226)  # per physical row
    fixed: tuple[float, float, float] = (464.92, 368.92, 339.50)  # per macro
    # energy per access, pJ, and leakage, uW, at `corner` with periphery `vt`
    corner: str = "tt0p8v85c"
    vt: str = "lvt"
    e_read_cell: tuple[float, float, float] = (2.6434e-05, 2.1195e-05, 1.8485e-05)
    e_read_col: tuple[float, float, float] = (0.026000, 0.016075, 0.012360)
    e_read_row: tuple[float, float, float] = (0.00028796, 0.00033827, 0.00034418)
    e_read_fixed: tuple[float, float, float] = (0.37249, 0.34690, 0.33032)
    e_write_cell: tuple[float, float, float] = (4.2932e-05, 2.7264e-05, 2.3676e-05)
    e_write_col: tuple[float, float, float] = (0.012168, 0.010218, 0.0086355)
    e_write_row: tuple[float, float, float] = (0.00037136, 0.00040441, 0.00042724)
    e_write_fixed: tuple[float, float, float] = (0.38885, 0.37153, 0.36211)
    leak_cell: tuple[float, float, float] = (0.00024467, 0.00024525, 0.00024570)
    leak_col: tuple[float, float, float] = (0.093120, 0.062402, 0.040829)
    leak_row: tuple[float, float, float] = (0.021909, 0.021791, 0.021809)
    leak_fixed: tuple[float, float, float] = (2.2288, 2.0394, 2.1479)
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
            def lin(cell, col, row, fixed):
                return cell * words * io + col[i] * cols + row[i] * rows + fixed[i]

            area = lin(self.cell, self.col, self.row, self.fixed)
            if best is None or area < best.area:
                best = Macro(words, io, mux, area,
                             lin(self.e_read_cell[i], self.e_read_col, self.e_read_row, self.e_read_fixed),
                             lin(self.e_write_cell[i], self.e_write_col, self.e_write_row, self.e_write_fixed),
                             lin(self.leak_cell[i], self.leak_col, self.leak_row, self.leak_fixed))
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
MIN_W = CATALOGUE.cols[0]   # narrowest bank; a bank wider than slice_bits is that many macros side by side


def bank(width_bits: int, words: int) -> Array | None:
    """The cheapest array for a bank, or None if no macro shape fits."""
    if width_bits < MIN_W:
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


@dataclass(frozen=True)
class Xbar:
    """One port crossbar: n inputs x m outputs of w bits, `dirs` directions
    (1: one way, 2: separate read and write networks), radix None = full."""

    name: str
    n: int
    m: int
    w: int
    dirs: int = 1
    radix: int | None = None
    copies: int = 1
    slice: int = 0            # bits per slice (bit-sliced into w / slice grids); 0: unsliced

    def _k(self, logic: dict) -> float:
        s = int(logic.get("xbar_slice_bits", 0)) or self.slice
        return self.w / s if s and s < self.w else 1.0

    def wire_area(self, logic: dict) -> float:
        """Wire grid, um^2 per direction: (n w p) x (m w p) / k for a full
        crossbar; a multistage one: its r x r switch grids (inter-stage
        shuffle wiring not counted)."""
        p, k = logic["wire_pitch_um"], self._k(logic)
        n = max(self.n, self.m)
        if self.radix is None or self.radix >= n:
            return self.n * self.m * (self.w * p) ** 2 / k
        stages = math.ceil(math.log(n, self.radix) - 1e-9)
        return stages * math.ceil(n / self.radix) * (self.radix * self.w * p) ** 2 / k

    def area(self, logic: dict) -> float:
        return self.copies * self.dirs * max(self.wire_area(logic),
                                             xbar_area(self.n, self.m, self.w, self.radix, logic))

    def pj_per_bit(self, logic: dict) -> float:
        """Energy of one bit through it: a wire (n + m) w p long."""
        length_mm = (self.n + self.m) * self.w * logic["wire_pitch_um"] / self._k(logic) / 1000
        return length_mm * logic["wire_pj_per_bit_mm"]


def rotator_area(lanes: int, w: int, logic: dict) -> float:
    """Log-depth barrel rotator / XOR swizzle on a port of `lanes` x `w` bits:
    log2(lanes) stages of one MUX2 per bit."""
    return logic["k_xp"] * lanes * w * math.ceil(math.log2(max(2, lanes)))


def arbiter_area(requesters: int, banks: int, logic: dict) -> float:
    return logic["k_arb"] * requesters * banks


if __name__ == "__main__":
    c = CATALOGUE
    print(f"catalogue: cell {c.cell} um^2/bit; per mux {c.muxes}: col {c.col}, row {c.row}, fixed {c.fixed}; "
          f"energy and leakage at {c.corner} {c.vt}")
    depths = (64, 256, 1024, 4096, 16384)
    for what, f in (("um^2 per bit", lambda a: a.area / a.bits),
                    ("fJ per bit read (one access)", lambda a: 1e3 * a.e_read / a.macro.io / a.slices),
                    ("fJ per bit written", lambda a: 1e3 * a.e_write / a.macro.io / a.slices),
                    ("nW per bit leakage", lambda a: 1e3 * a.leak / a.bits)):
        print(f"\n{'width':>6} " + " ".join(f"{d:>7}" for d in depths) + f"   {what}, bank words deep")
        for w in (32, 64, 128, 256):
            cells = []
            for d in depths:
                a = bank(w, d)
                cells.append(f"{f(a):7.3f}" if a else f"{'-':>7}")
            print(f"{w:6d} " + " ".join(cells))
