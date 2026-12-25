"""Command line: `python -m presup_circuit {run,report,all}`."""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Seconds per experiment on an Apple M4 Pro (mps). Used for time estimates until
# this machine has timings of its own in the results folder.
REFERENCE_SECONDS = {
    "behavioral": 29, "circuit_heads": 5, "superadditivity": 7, "random_baseline": 9,
    "necessity_sufficiency": 4, "stage2_attention": 2, "feature_movement": 40,
    "sequential_dependency": 6, "specificity": 13, "head_scan": 59,
    "head_selection": 81, "discarded_setups": 25}


class Monitor:
    """Prints expected and remaining time, corrected by the pace so far."""

    def __init__(self, names, results: Path, device: str):
        self.names, self.expected, own = names, {}, 0
        for name in names:
            self.expected[name] = REFERENCE_SECONDS[name]
            try:
                previous = json.loads((results / f"{name}.json").read_text())["_run"]
            except (OSError, ValueError, KeyError):
                continue
            if previous["device"] == device:
                self.expected[name], own = previous["seconds"], own + 1
        self.done: dict[str, float] = {}
        source = ("from earlier runs on this device" if own == len(names) else
                  f"{own} of {len(names)} timed on this device, the rest on an M4 Pro")
        print(f"\nExpected total: {clock(sum(self.expected.values()))} ({source})")
        for name in names:
            print(f"  {name:24s} ~{clock(self.expected[name])}")
        print(flush=True)

    def remaining(self) -> float:
        left = sum(self.expected[n] for n in self.names if n not in self.done)
        planned = sum(self.expected[n] for n in self.done)
        return left * (sum(self.done.values()) / planned if planned else 1)

    def start(self, name) -> None:
        finish = time.strftime("%H:%M:%S", time.localtime(time.time() + self.remaining()))
        print(f"[{len(self.done) + 1}/{len(self.names)}] {name}: expect "
              f"~{clock(self.expected[name])} | all done in ~{clock(self.remaining())}, "
              f"at {finish}", flush=True)

    def finish(self, name, seconds) -> None:
        self.done[name] = seconds
        print(f"      done in {clock(seconds)}", flush=True)


def clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


def run(args) -> None:
    from .core import load_model
    from .experiments import EXPERIMENTS

    names = args.experiments or list(EXPERIMENTS)
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        raise SystemExit(f"unknown: {', '.join(sorted(unknown))}\n"
                         f"choose from: {', '.join(EXPERIMENTS)}")
    out = args.results
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.device)
    monitor = Monitor(names, args.previous or out, str(model.cfg.device))
    for name in names:
        monitor.start(name)
        start = time.time()
        data = EXPERIMENTS[name](model)
        data = {"_run": {
            "model": args.model, "device": str(model.cfg.device),
            "seconds": round(time.time() - start, 1),
            "python": platform.python_version(),
            **{p: version(p) for p in ("torch", "transformer-lens", "transformers",
                                       "numpy", "scipy", "statsmodels")}}, **data}
        (out / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
        monitor.finish(name, data["_run"]["seconds"])


def report(args) -> None:
    from . import figures, tables
    from .experiments import EXPERIMENTS
    from .summary import summarize

    results = {p.stem: json.loads(p.read_text()) for p in args.results.glob("*.json")}
    missing = set(EXPERIMENTS) - set(results)
    if missing:
        raise SystemExit(f"no results for: {', '.join(sorted(missing))}. Run them first.")
    summary = summarize(results)
    tables.write_all(summary, results, args.output / "tables")
    figures.write_all(summary, args.output / "figures")
    print(f"Wrote {args.output / 'tables'} and {args.output / 'figures'}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="presup_circuit", description=__doc__)
    parser.add_argument("command", choices=["run", "report", "all"])
    parser.add_argument("experiments", nargs="*", help="names to run (default: all)")
    parser.add_argument("--model", default="gpt2-large")
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--previous", type=Path,
                        help="folder whose timings seed the estimates (default: --results)")
    parser.add_argument("--output", type=Path, default=ROOT,
                        help="where tables/ and figures/ are written")
    args = parser.parse_args()
    if args.command in ("run", "all"):
        run(args)
    if args.command in ("report", "all"):
        report(args)


if __name__ == "__main__":
    main()
