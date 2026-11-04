"""fp64 references of the Muon kernels of the registry (kernels.yaml), for
the conformance tests of the backends. Each function takes and returns
NumPy arrays (bf16 inputs as float values), computes in fp64, and leaves
the final rounding to the caller: a backend computes in fp32 and rounds
once to bf16, so the tests compare within a tolerance.
"""

import numpy as np


def row_stats(src: np.ndarray, stats: np.ndarray, count: int) -> np.ndarray:
    """src [rows][cols]; stats [rows][2] (mean, M2) before this chunk.
    Returns the merged (mean, M2) after the chunk (Chan et al.)."""
    x = src.astype(np.float64)
    mean_c = x.mean(1)
    m2_c = ((x - mean_c[:, None]) ** 2).sum(1)
    if count == 0:
        return np.stack([mean_c, m2_c], 1)
    cols = x.shape[1]
    mean, m2 = stats[:, 0].astype(np.float64), stats[:, 1].astype(np.float64)
    n = count + cols
    d = mean_c - mean
    return np.stack([mean + d * cols / n, m2 + m2_c + d * d * count * cols / n], 1)


def gelu_tanh(y: np.ndarray) -> np.ndarray:
    return 0.5 * y * (1 + np.tanh(np.sqrt(2 / np.pi) * (y + 0.044715 * y ** 3)))


NORM, BIAS, RES, GELU_TANH, C_F32 = 1, 2, 4, 8, 16


def epilogue(c, flags, res=None, bias=None, u=None, stats=None, k=0, eps=0.0) -> np.ndarray:
    """One out tile: c [rows][cols]; res [rows][cols]; bias, u [cols];
    stats [rows][2] (mean, M2). Returns y before the bf16 rounding."""
    y = c.astype(np.float64)
    if flags & NORM:
        mean, m2 = stats[:, 0:1].astype(np.float64), stats[:, 1:2].astype(np.float64)
        rstd = 1 / np.sqrt(m2 / k + eps)
        y = rstd * (y - mean * u[None, :].astype(np.float64))
    if flags & BIAS:
        y = y + bias[None, :]
    if flags & GELU_TANH:
        y = gelu_tanh(y)
    if flags & RES:
        y = y + res
    return y


def softmax_stats(s0: np.ndarray, s1: np.ndarray, scale: float) -> np.ndarray:
    """Both halves [rows][cols]. Returns [rows][2] (m, l)."""
    s = np.concatenate([s0, s1], 1).astype(np.float64) * scale
    m = s.max(1)
    return np.stack([m, np.exp(s - m[:, None]).sum(1)], 1)


def softmax_apply(src: np.ndarray, stats: np.ndarray, scale: float) -> np.ndarray:
    """One half [rows][cols] and the stats of both halves. Returns p."""
    m, l = stats[:, 0:1].astype(np.float64), stats[:, 1:2].astype(np.float64)
    return np.exp(src.astype(np.float64) * scale - m) / l


def rms_norm(x, scale, eps, shift=None) -> np.ndarray:
    """x [rows][cols]; scale, shift [cols]. Returns y before the bf16
    rounding: x r (1 + scale) (+ shift), r = 1 / sqrt(sum(x^2) / cols + eps)."""
    x = x.astype(np.float64)
    r = 1 / np.sqrt((x * x).sum(1, keepdims=True) / x.shape[1] + eps)
    y = x * r * (1 + scale.astype(np.float64))
    return y if shift is None else y + shift.astype(np.float64)


def rope(x, pos0: int, base: float) -> np.ndarray:
    """x [rows][heads][d]: row i at position pos0 + i, each head's halves
    rotated by (pos0 + i) / base^(2 j / d). Returns y before the bf16
    rounding."""
    x = x.astype(np.float64)
    rows, _, d = x.shape
    h = d // 2
    angle = (pos0 + np.arange(rows))[:, None] / float(base) ** (2 * np.arange(h) / d)[None, :]
    cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def softmax_merge(s, scale: float, stats=None) -> np.ndarray:
    """One chunk of scores s [rows][cols] merged into stats [rows][2] (m,
    l), or the chunk's own (m, l) when stats is None (FIRST)."""
    t = s.astype(np.float64) * scale
    mc = t.max(1)
    lc = np.exp(t - mc[:, None]).sum(1)
    if stats is None:
        return np.stack([mc, lc], 1)
    m, l = stats[:, 0].astype(np.float64), stats[:, 1].astype(np.float64)
    m2 = np.maximum(m, mc)
    return np.stack([m2, l * np.exp(m - m2) + lc * np.exp(mc - m2)], 1)


def softmax_probs(s, stats, scale: float) -> np.ndarray:
    """One chunk [rows][cols] and (m, l) [rows][2]. Returns p."""
    m, l = stats[:, 0:1].astype(np.float64), stats[:, 1:2].astype(np.float64)
    return np.exp(s.astype(np.float64) * scale - m) / l


# The flags of epilogue_x (kernel 9).
X_BIAS, X_GELU_TANH, X_RES, X_C_F32 = 2, 8, 4, 16
X_SWISH, X_MUL, X_GATE, X_ALPHA, X_RES_F32, X_OUT_F32 = 512, 1024, 2048, 4096, 8192, 16384


def epilogue_x(c, flags, res=None, bias=None, mul=None, gate=None, alpha=1.0) -> np.ndarray:
    """One out tile: c, res, mul [rows][cols]; bias, gate [cols]. Returns
    y before the rounding of out."""
    y = c.astype(np.float64)
    if flags & X_BIAS:
        y = y + bias[None, :].astype(np.float64)
    if flags & X_GELU_TANH:
        y = gelu_tanh(y)
    if flags & X_SWISH:
        y = y / (1 + np.exp(-y))
    if flags & X_MUL:
        y = y * mul.astype(np.float64)
    if flags & X_GATE:
        y = y * gate[None, :].astype(np.float64)
    if flags & X_ALPHA:
        y = y * float(alpha)
    if flags & X_RES:
        y = y + res.astype(np.float64)
    return y


def _self_check() -> None:
    """The chunked statistics equal the statistics of the whole row, the
    softmax of both halves sums to one per row, the merged softmax
    statistics equal those of the whole row, and rope keeps the norm of
    each pair of halves."""
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, (8, 300))
    st = row_stats(x[:, :128], None, 0)
    st = row_stats(x[:, 128:256], st, 128)
    st = row_stats(x[:, 256:], st, 256)
    assert np.allclose(st[:, 0], x.mean(1)) and np.allclose(st[:, 1], x.var(1) * 300)
    s0, s1 = rng.normal(size=(4, 128)), rng.normal(size=(4, 128))
    ml = softmax_stats(s0, s1, 0.12)
    p = np.concatenate([softmax_apply(s0, ml, 0.12), softmax_apply(s1, ml, 0.12)], 1)
    assert np.allclose(p.sum(1), 1)
    # softmax_merge over three chunks gives the statistics of the row.
    s = rng.normal(size=(4, 300))
    st = softmax_merge(s[:, :128], 0.1)
    for c0, c1 in [(128, 256), (256, 300)]:
        st = softmax_merge(s[:, c0:c1], 0.1, st)
    assert np.allclose(st, softmax_merge(s, 0.1))
    # rope keeps the norm of each half pair.
    x = rng.normal(size=(5, 2, 8))
    y = rope(x, 3, 1e4)
    assert np.allclose(np.square(y).sum(-1), np.square(x).sum(-1))
    print("reference self-check ok")


if __name__ == "__main__":
    _self_check()
