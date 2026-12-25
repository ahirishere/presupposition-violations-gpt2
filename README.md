# Sensitivity to Presupposition Violations in GPT-2

Code for *Sensitivity to Presupposition Violations in GPT-2: A Mechanistic Analysis* (Ahir Verma).
It reruns the paper's experiments on GPT-2 Large and rebuilds its figures and results tables.

## Run

Python 3.10 to 3.12 (tested on 3.10). The first run downloads GPT-2 Large (about 3 GB).

```bash
pip install -r requirements.txt && pip install -e .
python -m presup_circuit all
```

This takes about 5 minutes on an M4 Pro and prints time estimates as it goes. It writes:

- `results/`: per-item results (JSON)
- `figures/` and `tables/`: the paper's figures and tables

```bash
python -m presup_circuit run superadditivity   # one experiment
python -m presup_circuit report                # rebuild figures and tables from results/
pytest
```

## Experiments

| Paper | Experiment |
|---|---|
| Figure 1, Table C1 | `behavioral` |
| Figures 2, 6, 8; Tables 2, D1 | `circuit_heads` |
| Figure 3, Table C2 | `superadditivity` |
| Figure 4 | `random_baseline` |
| Figure 5, Table C2 | `necessity_sufficiency` |
| Figure 7 | `stage2_attention` |
| Figure 9 | `feature_movement` |
| Figure 10 | `sequential_dependency` |
| Figure 11, Table C2 | `specificity` |
| Head selection | `head_scan`, `head_selection` |
| Appendix F | `discarded_setups` |

All are defined in `src/presup_circuit/experiments.py`.
