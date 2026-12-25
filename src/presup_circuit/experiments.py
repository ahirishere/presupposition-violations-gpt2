"""Every analysis in the paper. Each function returns a JSON-ready dict of
per-item values; tables, figures and the comparison report are built from those.

Item subsets follow the original scripts.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from tqdm import tqdm

from . import core
from .circuit import CIRCUIT, STAGE1, STAGE2, label
from .stats import bh_qvalues, one_sample
from .stimuli import CESSATION, CONTINUATION, make_pairs, pooled_pairs

CATEGORIES = {
    "cessation": CESSATION,
    "continuation": CONTINUATION,
    "habitual": ("used to",),
    "still": ("still",),
}


def _items(model, condition="stopped", n_activities=11, limit=None, **kw):
    return [core.prepare(model, p, **kw)
            for p in make_pairs(condition, n_activities)[:limit]]


def _progress(iterable, desc):
    return tqdm(iterable, desc=desc, leave=False)


# --- 3.3 behavior: Figure 1, Table C1 ----------------------------------------

def behavioral(model) -> dict:
    out: dict = {}
    for n_act in (12, 11):  # 12 activities: Table C1. 11: Figure 1.
        for category, verbs in CATEGORIES.items():
            rows = []
            for pair in _progress(pooled_pairs(verbs, n_act), f"{category} ({n_act})"):
                rows.append({"verb": pair.condition, "activity": pair.activity,
                             "effect": core.prepare(model, pair).effect})
            out.setdefault(str(n_act), {})[category] = rows
    return out


# --- 3.4, 3.8, 3.10, 3.14: Figures 2, 6, 8; Tables 2, D1 ---------------------

def _dla(model, item, heads, z_p=None, z_c=None):
    layers = {l for l, _ in heads}
    if z_p is None:
        z_p = core.cache_hooks(model, item.p_tok, "attn.hook_z", layers)
    if z_c is None:
        z_c = core.cache_hooks(model, item.c_tok, "attn.hook_z", layers)
    return [core.head_logit(model, z_p[h[0]][item.p_pos], h, item.p_target)
            - core.head_logit(model, z_c[h[0]][item.c_pos], h, item.p_target)
            for h in heads]


def circuit_heads(model) -> dict:
    """Recovery and DLA for the 12 circuit heads, 11 "stopped" items each."""
    out = {label(h): {"recovery": [], "dla": []} for h in CIRCUIT}
    for item in _progress(_items(model), "circuit heads"):
        recoveries = core.patch_recoveries(model, item, [[h] for h in CIRCUIT])
        for head, rec, dla in zip(CIRCUIT, recoveries, _dla(model, item, CIRCUIT)):
            out[label(head)]["recovery"].append(rec)
            out[label(head)]["dla"].append(dla)
    return out


# --- 3.5 superadditivity: Figure 3, Table C2 ---------------------------------

def superadditivity(model) -> dict:
    out = {}
    for verb in CESSATION:
        rows = []
        for item in _progress(_items(model, verb), f"superadditivity ({verb})"):
            *single, combined = core.patch_recoveries(
                model, item, [[h] for h in STAGE1] + [STAGE1])
            rows.append({"activity": item.pair.activity, "sum": sum(single),
                         "combined": combined})
        out[verb] = rows
    return out


# --- 3.6 random baseline: Figure 4 -------------------------------------------

def random_baseline(model, n_figure=10, n_sets=100, seed=0) -> dict:
    """Same sampling rule as the original (7 heads outside the 12-head circuit).
    Seeded, so repeated runs draw the same sets."""
    rng = random.Random(seed)
    sets = []
    for _ in range(n_sets):
        heads: list[tuple[int, int]] = []
        while len(heads) < len(STAGE1):
            head = (rng.randrange(model.cfg.n_layers), rng.randrange(model.cfg.n_heads))
            if head not in heads and head not in CIRCUIT:
                heads.append(head)
        sets.append(heads)
    recoveries = np.array([
        core.patch_recoveries(model, item, [STAGE1] + sets)
        for item in _progress(_items(model, limit=10), "random baseline")
    ])
    means = recoveries[:, 1:].mean(axis=0)
    return {
        "seed": seed,
        "circuit": recoveries[:, 0].tolist(),
        "figure_sets": [[label(h) for h in s] for s in sets[:n_figure]],
        "figure_means": means[:n_figure].tolist(),
        "all_means": means.tolist(),
    }


# --- 3.7 necessity and sufficiency: Figure 5, Table C2 -----------------------

def necessity_sufficiency(model) -> dict:
    rows = []
    for item in _progress(_items(model), "necessity / sufficiency"):
        [necessity] = core.patch_recoveries(model, item, [STAGE1])
        rows.append({"activity": item.pair.activity, "effect": item.effect,
                     "necessity": necessity,
                     "penalty": core.reverse_patch_penalty(model, item, STAGE1)})

    # Table C2: first 10 of 12 activities, participle-search position, and items
    # with |effect| >= 0.1.
    table = []
    for item in _items(model, n_activities=12, limit=10, rule="participle"):
        if abs(item.effect) >= 0.1:
            table.append({"activity": item.pair.activity,
                          "penalty": core.reverse_patch_penalty(model, item, STAGE1)})
    return {"items": rows, "n_figure": 8, "table_c2": table}


# --- 3.9 Stage 2 attention: Figure 7 -----------------------------------------

def stage2_attention(model) -> dict:
    """Attention from "never" to all positions up to and including the verb."""
    out = {label(h): {"presup": [], "control": []} for h in STAGE2}
    for item in _progress(_items(model), "stage 2 attention"):
        layers = {l for l, _ in STAGE2}
        for side, toks, pos in (("presup", item.p_tok, item.p_pos),
                                ("control", item.c_tok, item.c_pos)):
            pattern = core.cache_hooks(model, toks, "attn.hook_pattern", layers)
            for layer, head in STAGE2:
                out[label((layer, head))][side].append(
                    pattern[layer][head, pos, :item.trigger + 1].sum().item())
    return {"heads": out, "n_figure": 8}


# --- 3.11 feature movement: Figure 9 -----------------------------------------

ROLES = ["<BOS>", "Mary", "stopped", "smoking", "'.'", "But", "she", "had",
         "never", "smoked", "before", "'.'"]


def feature_movement(model) -> dict:
    """Residual-stream patching at every layer and position, averaged by token index."""
    n_layers, n_roles = model.cfg.n_layers, len(ROLES)
    grids = []
    for item in _progress(_items(model), "feature movement"):
        n_pos = item.p_tok.shape[1]
        source = core.cache_hooks(model, item.c_tok, "hook_resid_post")
        grid = np.zeros((n_layers, n_pos))
        for layer in range(n_layers):
            def patch(resid, hook, layer=layer):
                for pos in range(n_pos):
                    resid[pos, pos] = source[layer][pos]
                return resid

            logits = model.run_with_hooks(
                item.p_tok.expand(n_pos, -1),
                fwd_hooks=[(f"blocks.{layer}.hook_resid_post", patch)])
            logp = torch.log_softmax(logits[:, item.p_pos], dim=-1)[:, item.p_target]
            grid[layer] = [item.recovery(x) for x in logp.tolist()]
        grids.append(grid[:, :n_roles])
    return {"roles": ROLES, "recovery": np.mean(grids, axis=0).tolist()}


# --- 3.12 sequential dependency: Figure 10, dependency matrix ----------------

def sequential_dependency(model) -> dict:
    """Stage 2 DLA with Stage 1 value-patched: all heads together, then each."""
    layers = {l for l, _ in STAGE2}
    conditions = {"all": STAGE1, **{label(h): [h] for h in STAGE1}}
    baseline = {label(h): [] for h in STAGE2}
    patched = {c: {label(h): [] for h in STAGE2} for c in conditions}
    for item in _progress(_items(model), "sequential dependency"):
        control_v = core.cache_hooks(model, item.c_tok, "attn.hook_v",
                                     {l for l, _ in STAGE1})
        z_c = core.cache_hooks(model, item.c_tok, "attn.hook_z", layers)
        for head, value in zip(STAGE2, _dla(model, item, STAGE2, z_c=z_c)):
            baseline[label(head)].append(value)

        z_p: dict[int, torch.Tensor] = {}

        def grab(z, hook):
            z_p[hook.layer()] = z.clone()

        model.run_with_hooks(
            item.p_tok.expand(len(conditions), -1),
            fwd_hooks=core.value_hooks(list(conditions.values()), control_v, item.trigger)
            + [(f"blocks.{l}.attn.hook_z", grab) for l in layers])
        for row, condition in enumerate(conditions):
            z_row = {l: z[row] for l, z in z_p.items()}
            for head, value in zip(STAGE2, _dla(model, item, STAGE2, z_row, z_c)):
                patched[condition][label(head)].append(value)
    return {"baseline": baseline, "patched": patched, "n_figure": 10}


# --- 3.13 trigger specificity: Figure 11, Table C2 ---------------------------

def specificity(model) -> dict:
    def run(condition, n_activities, limit):
        rows = []
        for item in _items(model, condition, n_activities, limit):
            [patched] = core.patched_effects(model, item, [STAGE1])
            rows.append({"activity": item.pair.activity, "effect": item.effect,
                         "patched_effect": patched,
                         "recovery": item.recovery(patched + item.base_c)})
        return rows

    return {
        # Figure 11 and the "still" rows of Table C2: first 10 of 11 activities.
        "figure": {c: run(c, 11, 10) for c in ("stopped", "still", "used to")},
        # Cessation and habitual rows of Table C2: first 10 of 12 (includes swim).
        "table_c2": {c: run(c, 12, 10) for c in ("stopped", "used to")},
    }


# --- 3.4 head scan, plus a 720-head DLA scan ---------------------------------

def head_scan(model) -> dict:
    """Value patching of all 720 heads on "stopped", with Benjamini-Hochberg
    q-values, and DLA for all 720 heads."""
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    recovery, dla = [], []
    items = _items(model)
    for item in _progress(items, "720-head scan"):
        control_v = core.cache_hooks(model, item.c_tok, "attn.hook_v")
        recovery.append(core.patch_recoveries(model, item, [[h] for h in heads], control_v))
        contrib = []
        for toks, pos in ((item.p_tok, item.p_pos), (item.c_tok, item.c_pos)):
            z = core.cache_hooks(model, toks, "attn.hook_z")
            z = torch.stack([z[l][pos] for l in range(n_layers)])
            contrib.append(torch.einsum("lhd,lhdm,m->lh", z, model.W_O,
                                        model.W_U[:, item.p_target]))
        dla.append((contrib[0] - contrib[1]).flatten().tolist())
    recovery = np.array(recovery)
    p = [one_sample(recovery[:, i])["p"] if recovery[:, i].std() > 0 else 1.0
         for i in range(len(heads))]
    return {
        "heads": [label(h) for h in heads],
        "recovery_mean": recovery.mean(axis=0).tolist(),
        "p": p,
        "q": bh_qvalues(p).tolist(),
        "dla_mean": np.mean(dla, axis=0).tolist(),
    }


def head_selection(model) -> dict:
    """Stage 1 selection: top 15 heads by mean recovery on 15 "stopped" activities,
    then those with p < .05, mean recovery above 0.5% for at least 4 of 5 trigger
    verbs, and a layer above 0."""
    heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]

    def usable(verb, limit=None):
        items = _items(model, verb, 15, limit, rule="participle")
        return [i for i in items if abs(i.effect) >= 0.1]

    items = usable("stopped")
    scan = np.array([
        core.patch_recoveries(model, item, [[h] for h in heads],
                              core.cache_hooks(model, item.c_tok, "attn.hook_v"))
        for item in _progress(items, "head selection")])
    top = sorted(range(len(heads)), key=lambda i: -scan[:, i].mean())[:15]
    by_verb = {
        verb: np.mean([core.patch_recoveries(model, item, [[heads[i]] for i in top])
                       for item in usable(verb, 10)], axis=0)
        for verb in CESSATION + CONTINUATION}
    rows = []
    for k, i in enumerate(top):
        n_verbs = sum(by_verb[v][k] > 0.005 for v in by_verb)
        p = one_sample(scan[:, i])["p"]
        rows.append({
            "head": label(heads[i]), "mean": float(scan[:, i].mean()), "p": p,
            "verbs_positive": int(n_verbs),
            "by_verb": {v: float(by_verb[v][k]) for v in by_verb},
            "selected": bool(heads[i][0] > 0 and p < 0.05 and n_verbs >= 4)})
    return {"n_items": len(items), "top15": rows}


# --- Appendix F: the two discarded setups ------------------------------------

def discarded_setups(model) -> dict:
    """Setup 1: patch the residual stream at every context position at once.
    Setup 2: score the whole continuation instead of the target word."""
    blanket = []
    for item in _progress(_items(model), "blanket residual patching"):
        context_end = item.p_pos - 3  # tokens before "But she had never"
        source = core.cache_hooks(model, item.c_tok, "hook_resid_post")
        row = []
        for layer in range(model.cfg.n_layers):
            def patch(resid, hook, layer=layer):
                resid[0, :context_end] = source[layer][:context_end]
                return resid

            logits = model.run_with_hooks(
                item.p_tok, fwd_hooks=[(f"blocks.{layer}.hook_resid_post", patch)])
            logp = torch.log_softmax(logits[0, item.p_pos], dim=-1)[item.p_target].item()
            row.append(item.recovery(logp))
        blanket.append(row)

    whole = {
        category: [
            core.continuation_logprob(model, p.test_context, p.continuation)
            - core.continuation_logprob(model, p.control_context, p.continuation)
            for p in _progress(pooled_pairs(verbs, 11), f"whole continuation: {category}")]
        for category, verbs in CATEGORIES.items()}
    return {"blanket_residual_by_layer": np.mean(blanket, axis=0).tolist(),
            "whole_continuation": whole}


EXPERIMENTS = {f.__name__: f for f in (
    behavioral, circuit_heads, superadditivity, random_baseline,
    necessity_sufficiency, stage2_attention, feature_movement,
    sequential_dependency, specificity, head_scan, head_selection,
    discarded_setups)}
