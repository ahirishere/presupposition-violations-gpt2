"""Tables 1, 2, A1, B1, C1, C2, D1 and E1, each as Markdown and CSV."""

from __future__ import annotations

import csv

from .circuit import STAGE1, STAGE2, label
from .stats import fmt_p, stars
from .stimuli import inventory

STILL = "still"


def _write(folder, name, title, header, rows, note="") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = [[str(c) for c in row] for row in rows]
    with open(folder / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    lines = [f"# {title}", "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in rows]
    if note:
        lines += ["", note]
    (folder / f"{name}.md").write_text("\n".join(lines) + "\n")


def _ci(x, digits, unit=""):
    return f"[{x['ci'][0]:.{digits}f}, {x['ci'][1]:.{digits}f}]{unit}"


def _table_1(folder, s, results):
    _write(folder, "table_1", "Table 1: Verb conditions and presuppositional status",
           ["Category", "Verbs", "Example", "Presupposition", "Compatibility w/ continuation"],
           [["Cessation", "stopped, quit, ceased", "stopped smoking", "Prior activity", "Contradiction"],
            ["Continuation", "continued, kept", "continued smoking", "Prior activity", "Contradiction"],
            ["Inception", "started, began", "started smoking", "Prior non-activity", "Compatible"],
            ["Habitual", "used to", "used to smoke", "None (assertion)", "Contradiction"]])


def _table_a1(folder, s, results):
    n = inventory()
    rows = [["Cessation", "stopped, quit, ceased", "gerund", "12 activities x 3 verbs", n["cessation"]],
            ["Continuation", "continued, kept", "gerund", "12 activities x 2 verbs", n["continuation"]],
            ["Inception controls", "started, began", "gerund", "12 activities x 2 verbs", n["inception"]],
            ["Habitual controls", "used to", "bare verb", "12 activities x 1 form", n["habitual"]],
            ['"Still" generalization', "still / now", "present finite verb",
             "12 activities x 2 forms", n["still"]]]
    _write(folder, "table_A1", "Table A1: Stimulus inventory by condition",
           ["Condition", "Verbs", "Predicate form", "Generation", "Total items"], rows)


def _table_b1(folder, s, results):
    b, heads = s["c1"], s["heads"]
    sp = results["specificity"]["figure"]
    rows = [[f"Behavioral: {c}", b[c]["n"], "Behavioral validation" if c in ("cessation", "continuation")
             else "Control" if c == "habitual" else "Generalization baseline"]
            for c in ("cessation", "continuation", "habitual", STILL)]
    rows += [["Head scan (stopped, 720 heads)", heads["L14.H12"]["n"], "Head selection"],
             ["Head summary table (stopped)", heads["L14.H12"]["n"], "Characterization"],
             ["Superadditivity (per cessation verb)", s["super"]["quit"]["n"], "Validation"],
             ["Trigger-specificity transfer (per condition)", len(sp["still"]), "Specificity"],
             ["Reverse patching (Table C2)", s["reverse_c2"]["n"], "Causal validation"]]
    _write(folder, "table_B1", "Table B1: Analysis and sample-size accounting",
           ["Analysis", "Items used (counted from the results)", "Role"], rows,
           "Counts are the items analysed. Head analyses exclude swim.")


def _table_2_and_d1(folder, s, results):
    two, d1 = [], []
    for stage, heads, function in ((1, STAGE1, "Writing"), (2, STAGE2, "Suppression")):
        for head in map(label, sorted(heads)):
            h = s["heads"][head]
            rec = f"{h['recovery']:.1f} ± {h['recovery_sem']:.1f}"
            dla = f"{h['dla']:.2f} ± {h['dla_sem']:.2f}"
            two.append([stage, head, rec + stars(h["recovery_p"]), dla + stars(h["dla_p"]), function])
            d1.append([stage, head, rec, fmt_p(h["recovery_p"]), dla, fmt_p(h["dla_p"]),
                       function, h["n"]])
    _write(folder, "table_2", "Table 2: Presupposition-sensitive circuit components in GPT-2 Large",
           ["Stage", "Head", "Recovery (%)", "DLA", "Function"], two,
           "Mean ± SEM over 11 \"stopped\" items. \\*\\*\\* p < .001, \\*\\* p < .01, \\* p < .05, "
           "one-sample t-test against 0, uncorrected.")
    _write(folder, "table_D1", "Table D1: Presupposition-sensitive circuit heads",
           ["Stage", "Head", "Recovery (%)", "Recovery p", "DLA", "DLA p", "Function", "n"], d1)


def _table_c1(folder, s, results):
    names = {"cessation": "Cessation (stopped/quit/ceased vs. started)",
             "continuation": "Continuation (continued/kept vs. started)",
             "habitual": "Habitual (used to vs. started)", STILL: '"Still" (still vs. now)'}
    data = s["c1"]
    _write(folder, "table_C1", "Table C1: Behavioral results",
           ["Comparison", "n", "Mean effect", "95% CI", "Cohen's d", "Test", "p"],
           [[names[c], data[c]["n"], f"{data[c]['mean']:.3f}", _ci(data[c], 3),
             f"{data[c]['d']:.3f}", "One-sample t", fmt_p(data[c]["p"])] for c in names])


def _table_c2(folder, s, results):
    def row(name, x, estimate, unc, effect="d", test="One-sample"):
        return [name, x["n"], estimate, unc, f"{effect} = {x['d']:.3f}",
                f"{test} t({x['n'] - 1}) = {x['t']:.3f}", fmt_p(x["p"])]

    pct = lambda x: f"{x['mean']:.2f}%"
    nat = lambda x: f"{x['mean']:.3f}"
    rows = [
        row("Combined Stage 1 recovery on cessation items", s["cessation_c2"],
            pct(s["cessation_c2"]), _ci(s["cessation_c2"], 2, "%")),
        row("Habitual transfer recovery", s["habitual_c2"],
            pct(s["habitual_c2"]), _ci(s["habitual_c2"], 2, "%")),
        row('"Still" baseline effect on the diagnostic subset', s["still_effect"],
            nat(s["still_effect"]), _ci(s["still_effect"], 3)),
        row('"Still" patch-induced shift toward zero', s["still_shift"],
            nat(s["still_shift"]), _ci(s["still_shift"], 3), "dz", "Paired"),
        row('"Still" signed recovery metric', s["still_recovery"],
            pct(s["still_recovery"]), _ci(s["still_recovery"], 2, "%")),
        row("Reverse patching induced penalty", s["reverse_c2"],
            nat(s["reverse_c2"]), _ci(s["reverse_c2"], 3)),
    ]
    for verb, x in s["super"].items():
        rows.append(row(
            f"Superadditivity ({verb})", x,
            f"Combined {x['combined']:.2f}% vs. sum {x['sum']:.2f}%; ratio {x['ratio']:.3f}x",
            f"Combined SEM {x['combined_sem']:.2f}%, sum SEM {x['sum_sem']:.2f}%",
            "dz", "Paired (one-tailed)"))
    _write(folder, "table_C2", "Table C2: Main circuit and intervention results",
           ["Analysis", "n", "Estimate", "Uncertainty", "Effect size", "Test", "p"], rows)


def _table_e1(folder, s, results):
    run = results["circuit_heads"]["_run"]
    published = {"python": "3.10.9", "torch": "2.10.0", "transformer-lens": "2.16.1",
                 "transformers": "5.0.0", "numpy": "1.26.4", "scipy": "1.15.3",
                 "statsmodels": "0.14.6"}
    _write(folder, "table_E1", "Table E1: Software versions",
           ["Component", "Paper", "This run"],
           [[k, v, run.get(k, "")] for k, v in published.items()],
           f"This run: {run['model']} on {run['device']}. The paper also lists pandas 2.3.3, "
           "which this package does not need.")


def _dependency_matrix(folder, s, results):
    heads = [label(h) for h in STAGE2]
    _write(folder, "dependency_matrix",
           "Reduction in Stage 2 DLA (%) when one Stage 1 head is patched, 11 items",
           ["Stage 1 head", *heads],
           [[one, *(f"{-row[h]['change']:.1f}" for h in heads)]
            for one, row in s["dependency_matrix"].items()],
           "Positive values mean the Stage 2 head suppresses less.")


def write_all(s, results, folder) -> None:
    for write in (_table_1, _table_a1, _table_b1, _table_2_and_d1, _table_c1, _table_c2, _table_e1, _dependency_matrix):
        write(folder, s, results)
