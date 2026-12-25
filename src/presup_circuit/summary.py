"""Turn saved per-item results into every number the paper reports.

Tables, figures and the comparison report all read from `summarize`, so a
statistic is computed in exactly one place. Recoveries are in percent here.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .circuit import CIRCUIT, STAGE1, STAGE2, label
from .stats import one_sample, paired, sem0, two_sample


def _col(rows, key, scale=1.0):
    return np.array([r[key] for r in rows], float) * scale


def _behavior(sets, key, ddof):
    out = {}
    for category, rows in sets.items():
        x = _col(rows, key)
        out[category] = {**one_sample(x, ddof), "sem": sem0(x)}
    return out


def _figure1(sets, key):
    x = {c: _col(rows, key) for c, rows in sets.items()}
    return {**_behavior(sets, key, ddof=1),
            "cessation_vs_continuation": two_sample(x["cessation"], x["continuation"]),
            "cessation_vs_habitual": two_sample(x["cessation"], x["habitual"])}


def summarize(results: dict) -> dict:
    s: dict = {}
    r = results

    # Behavior
    beh = r["behavioral"]
    s["fig1"] = _figure1(beh["11"], "effect")
    s["c1"] = _behavior(beh["12"], "effect", ddof=0)

    # Heads. Tables use 11 items; Figures 2, 6 and 8 the first 10.
    s["heads"], s["heads10"] = {}, {}
    for head in map(label, CIRCUIT):
        rec = np.array(r["circuit_heads"][head]["recovery"]) * 100
        dla = np.array(r["circuit_heads"][head]["dla"])
        s["heads"][head] = {
            "recovery": rec.mean(), "recovery_sem": sem0(rec), "recovery_p": one_sample(rec)["p"],
            "dla": dla.mean(), "dla_sem": sem0(dla), "dla_p": one_sample(dla)["p"],
            "n": len(rec)}
        s["heads10"][head] = {"recovery": rec[:10].mean(), "dla": dla[:10].mean()}

    # Superadditivity
    s["super"] = {}
    for verb in ("stopped", "quit", "ceased"):
        c = _col(r["superadditivity"][verb], "combined", 100)
        t = _col(r["superadditivity"][verb], "sum", 100)
        s["super"][verb] = {
            **paired(c, t, one_tailed=True),
            "combined": c.mean(), "sum": t.mean(), "ratio": c.mean() / t.mean(),
            "combined_sem": sem0(c), "sum_sem": sem0(t)}
    c = _col(r["superadditivity"]["stopped"][:10], "combined", 100).mean()
    t = _col(r["superadditivity"]["stopped"][:10], "sum", 100).mean()
    s["fig3"] = {"combined": c, "sum": t, "ratio": c / t, "gain": c - t}

    # Random baseline
    rb = r["random_baseline"]
    circuit = np.array(rb["circuit"]) * 100
    ten, hundred = np.array(rb["figure_means"]) * 100, np.array(rb["all_means"]) * 100
    s["fig4"] = {
        "circuit": circuit.mean(), "circuit_sem": sem0(circuit), "random": ten.tolist(),
        "random_mean": ten.mean(), "random_max": ten.max(),
        "p": float(sps.ttest_1samp(ten, circuit.mean()).pvalue),
        "random100_mean": hundred.mean(), "random100_max": hundred.max(),
        "random100_n": len(hundred)}

    # Necessity and sufficiency
    ns = r["necessity_sufficiency"]
    fig = ns["items"][:ns["n_figure"]]
    s["fig5"] = {
        "necessity": _col(fig, "necessity", 100).mean(),
        "necessity_sem": sem0(_col(fig, "necessity", 100)),
        "sufficiency": abs(_col(fig, "penalty", 100).mean()),
        "sufficiency_sem": sem0(_col(fig, "penalty", 100))}
    s["reverse_c2"] = one_sample(_col(ns["table_c2"], "penalty"))

    # Stage 2 attention
    att = r["stage2_attention"]
    s["fig7"] = {h: {side: float(np.mean(v[:att["n_figure"]])) * 100 for side, v in x.items()}
                 for h, x in att["heads"].items()}

    # Feature movement
    fm = r["feature_movement"]
    s["fig9"] = {"roles": fm["roles"], "grid": np.array(fm["recovery"]) * 100}

    # Sequential dependency
    sd = r["sequential_dependency"]

    def dependency(condition, n):
        out = {}
        for head in map(label, STAGE2):
            base = np.mean(sd["baseline"][head][:n])
            after = np.mean(sd["patched"][condition][head][:n])
            out[head] = {"baseline": base, "after": after,
                         "change": (base - after) / abs(base) * 100}
        return out

    s["fig10"] = dependency("all", sd["n_figure"])
    s["dependency_matrix"] = {c: dependency(c, None) for c in map(label, STAGE1)}

    # Specificity
    sp = r["specificity"]
    s["fig11"] = {c: _col(rows, "recovery", 100).mean() for c, rows in sp["figure"].items()}
    s["cessation_c2"] = one_sample(_col(sp["table_c2"]["stopped"], "recovery", 100))
    s["habitual_c2"] = one_sample(_col(sp["table_c2"]["used to"], "recovery", 100))
    still = sp["figure"]["still"]
    s["still_effect"] = one_sample(_col(still, "effect"))
    s["still_shift"] = paired(_col(still, "patched_effect"), _col(still, "effect"))
    s["still_recovery"] = one_sample(_col(still, "recovery", 100))
    return s
