"""Statistics, following the conventions each paper table actually used."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


def sem0(x) -> float:
    """Standard error from the population SD (ddof=0). Used by the figures,
    Tables 2 and D1, and the superadditivity rows of Table C2."""
    x = np.asarray(x, float)
    return float(x.std() / np.sqrt(len(x)))


def one_sample(x, ddof: int = 1) -> dict:
    """t-test against zero. `ddof` sets the SD behind d and the 95% CI: Table C1
    used ddof=0, Table C2 and Figure 1 ddof=1. t and p do not depend on it."""
    x = np.asarray(x, float)
    n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=ddof))
    t, p = sps.ttest_1samp(x, 0.0)
    lo, hi = sps.t.interval(0.95, n - 1, loc=mean, scale=sd / np.sqrt(n))
    return {"n": n, "mean": mean, "sd": sd, "d": mean / sd, "t": float(t),
            "p": float(p), "ci": [float(lo), float(hi)]}


def paired(a, b, one_tailed: bool = False) -> dict:
    """Paired t-test of a - b (one-tailed: a > b)."""
    out = one_sample(np.asarray(a, float) - np.asarray(b, float))
    if one_tailed:
        out["p"] = out["p"] / 2 if out["t"] > 0 else 1 - out["p"] / 2
    return out


def bh_qvalues(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    from statsmodels.stats.multitest import multipletests

    return multipletests(np.asarray(p, float), method="fdr_bh")[1]


def stars(p: float) -> str:
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def two_sample(a, b) -> dict:
    """Independent t-test with pooled-SD Cohen's d (the brackets in Figure 1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = sps.ttest_ind(a, b)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
    return {"t": float(t), "p": float(p), "d": float((a.mean() - b.mean()) / pooled)}
