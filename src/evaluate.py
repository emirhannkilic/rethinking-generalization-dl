"""
evaluate.py — Aggregation and summary utilities for experiment results.

Reads per-run JSON files produced by train.py, computes mean ± std across
seeds for key metrics, and prints a formatted summary table.

Usage:
    python -m src.evaluate --results-dir results/ --pattern "cnn_true*.json"
    python -m src.evaluate --e3 --latex report/e3_table.tex
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.train import E3_ROWS, E3_SEEDS
from src.utils import load_results


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_runs(
    results_dir: str | Path,
    pattern: str = "*.json",
) -> Dict[str, Any]:
    """Aggregate metrics across multiple seeded runs matching *pattern*.

    For each matched JSON file (one per run), extracts:
      - ``final_train_acc``: training accuracy at the last epoch.
      - ``final_test_acc``: test accuracy at the last epoch.
      - ``convergence_epoch``: first epoch where ``train_acc > 0.95``
        (``None`` if never reached).

    Then computes mean and std across all matched runs.

    Args:
        results_dir: Directory containing result JSON files.
        pattern:     Glob pattern relative to *results_dir*.

    Returns:
        Dict with keys:
          ``n_runs``, ``pattern``,
          ``final_train_acc_mean``, ``final_train_acc_std``,
          ``final_test_acc_mean``,  ``final_test_acc_std``,
          ``convergence_epoch_mean``, ``convergence_epoch_std``,
          ``runs``: list of per-file dicts.

    Raises:
        FileNotFoundError: If no files match *pattern* in *results_dir*.
    """
    results_dir = Path(results_dir)
    files = sorted(results_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No files matching '{pattern}' in '{results_dir}'"
        )

    per_run: List[Dict[str, Any]] = []

    for fp in files:
        data = load_results(fp)

        train_accs: List[float] = data.get("train_acc", [])
        test_accs:  List[float] = data.get("test_acc",  [])

        final_train = train_accs[-1] if train_accs else float("nan")
        final_test  = test_accs[-1]  if test_accs  else float("nan")

        # Convergence: first epoch index (1-based) where train_acc > 95 %.
        epochs = data.get("epochs", list(range(1, len(train_accs) + 1)))
        conv_epoch: Optional[int] = None
        for ep, acc in zip(epochs, train_accs):
            if acc > 0.95:
                conv_epoch = int(ep)
                break

        per_run.append(
            {
                "file": str(fp.name),
                "run_id": data.get("run_id", fp.stem),
                "config": data.get("config", {}),
                "final_train_acc": final_train,
                "final_test_acc": final_test,
                "convergence_epoch": conv_epoch,
            }
        )

    def _mean(vals: List[Optional[float]]) -> float:
        clean = [v for v in vals if v is not None and not (isinstance(v, float) and v != v)]
        return statistics.mean(clean) if clean else float("nan")

    def _std(vals: List[Optional[float]]) -> float:
        clean = [v for v in vals if v is not None and not (isinstance(v, float) and v != v)]
        return statistics.stdev(clean) if len(clean) > 1 else 0.0

    final_trains = [r["final_train_acc"]   for r in per_run]
    final_tests  = [r["final_test_acc"]    for r in per_run]
    conv_epochs  = [r["convergence_epoch"] for r in per_run]

    return {
        "n_runs":   len(per_run),
        "pattern":  pattern,
        "results_dir": str(results_dir),
        "final_train_acc_mean": _mean(final_trains),
        "final_train_acc_std":  _std(final_trains),
        "final_test_acc_mean":  _mean(final_tests),
        "final_test_acc_std":   _std(final_tests),
        "convergence_epoch_mean": _mean(conv_epochs),  # type: ignore[arg-type]
        "convergence_epoch_std":  _std(conv_epochs),   # type: ignore[arg-type]
        "runs": per_run,
    }


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def print_summary_table(stats: Dict[str, Any]) -> None:
    """Print a human-readable summary table for aggregated stats.

    Args:
        stats: Dict returned by :func:`aggregate_runs`.
    """
    sep = "─" * 72

    print(sep)
    print(f"  Results dir : {stats.get('results_dir', '?')}")
    print(f"  Pattern     : {stats.get('pattern', '?')}")
    print(f"  Runs matched: {stats.get('n_runs', 0)}")
    print(sep)
    print(
        f"  {'Metric':<30}  {'Mean':>10}  {'Std':>10}"
    )
    print(sep)
    print(
        f"  {'Final train accuracy':<30}  "
        f"{stats['final_train_acc_mean']:>9.4f}  "
        f"{stats['final_train_acc_std']:>9.4f}"
    )
    print(
        f"  {'Final test accuracy':<30}  "
        f"{stats['final_test_acc_mean']:>9.4f}  "
        f"{stats['final_test_acc_std']:>9.4f}"
    )
    ce_mean = stats["convergence_epoch_mean"]
    ce_std  = stats["convergence_epoch_std"]
    ce_str  = f"{ce_mean:>9.1f}" if ce_mean == ce_mean else "       N/A"  # nan check
    print(
        f"  {'Convergence epoch (>95% train)':<30}  "
        f"{ce_str}  "
        f"{ce_std:>9.1f}"
    )
    print(sep)
    print()

    # Per-run breakdown.
    print(f"  {'File':<40}  {'TrainAcc':>9}  {'TestAcc':>9}  {'ConvEp':>7}")
    print("  " + "─" * 68)
    for r in stats["runs"]:
        ce = r["convergence_epoch"]
        ce_disp = f"{ce:>7d}" if ce is not None else "    N/A"
        print(
            f"  {r['file']:<40}  "
            f"{r['final_train_acc']:>9.4f}  "
            f"{r['final_test_acc']:>9.4f}  "
            f"{ce_disp}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# E3: explicit regularizers
# ---------------------------------------------------------------------------

# Settings that must be identical in every E3 run, including rows 1 and 5.
E3_SHARED_KEYS = (
    "epochs", "lr", "batch_size", "model_type", "input_mode", "head_bn", "dropout",
)

# Final-epoch values reported per row.
E3_METRICS = ("train_acc", "test_acc", "train_loss", "test_loss", "dead_relu_frac")


def load_e3_runs(
    results_dir: str | Path,
    seeds: List[int] = E3_SEEDS,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Load the ``e3_*.json`` files and group them by row of the E3 matrix.

    Smoke-test files are ignored.

    Args:
        results_dir: Directory containing the ``e3_*.json`` files.
        seeds:       Seeds every row must have, exactly once each.

    Returns:
        One ``(row_definition, runs_sorted_by_seed)`` pair per row, in table order.

    Raises:
        FileNotFoundError: If no E3 result files exist.
        ValueError: If a row is incomplete or duplicated, a file matches no row,
            or the runs do not share the settings in :data:`E3_SHARED_KEYS`.
    """
    results_dir = Path(results_dir)
    runs = [load_results(fp) for fp in sorted(results_dir.glob("e3_*.json"))]
    runs = [r for r in runs if not r["config"].get("smoke_test")]
    if not runs:
        raise FileNotFoundError(f"No E3 result files in '{results_dir}'")

    for key in E3_SHARED_KEYS:
        values = {r["config"][key] for r in runs}
        if len(values) > 1:
            raise ValueError(f"E3 runs differ in '{key}': {sorted(values, key=str)}")
    for r in runs:
        if len(r["train_acc"]) != r["config"]["epochs"]:
            raise ValueError(f"{r['run_id']} has an incomplete history")

    fields = ("label_corruption", "augment", "weight_decay")
    grouped: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for row in E3_ROWS:
        group = sorted(
            (r for r in runs if all(r["config"][f] == row[f] for f in fields)),
            key=lambda r: r["config"]["seed"],
        )
        found = [r["config"]["seed"] for r in group]
        if found != sorted(seeds):
            raise ValueError(
                f"E3 row {row['row']}: expected seeds {sorted(seeds)}, found {found}"
            )
        grouped.append((row, group))

    unmatched = len(runs) - sum(len(group) for _, group in grouped)
    if unmatched:
        raise ValueError(f"{unmatched} E3 file(s) match no row of the matrix")
    return grouped


def e3_seed_values(runs: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Per-seed values of one E3 row: final-epoch metrics and last-10-epoch means."""
    values = {metric: [r[metric][-1] for r in runs] for metric in E3_METRICS}
    for metric in ("train_acc", "test_acc"):
        values[f"{metric}_last10"] = [statistics.mean(r[metric][-10:]) for r in runs]
    return values


def aggregate_e3(
    results_dir: str | Path,
    seeds: List[int] = E3_SEEDS,
) -> List[Dict[str, Any]]:
    """Mean and sample std over seeds for each row of the E3 matrix.

    The headline values are those of the final epoch; no epoch is selected on the
    test set.  ``train_acc_last10`` and ``test_acc_last10`` additionally average
    each run's accuracy over its last ten epochs, to show how much a row depends
    on where training stopped.  Smoke-test files are ignored.

    Args:
        results_dir: Directory containing the ``e3_*.json`` files.
        seeds:       Seeds every row must have, exactly once each.

    Returns:
        One dict per row, in table order: the row definition, ``epochs``,
        ``<metric>_mean`` / ``<metric>_std`` for every metric returned by
        :func:`e3_seed_values`, and ``fit_epochs`` (per seed, the first epoch
        with train accuracy above 99 %, or ``None``).

    Raises:
        FileNotFoundError, ValueError: See :func:`load_e3_runs`.
    """
    rows: List[Dict[str, Any]] = []
    for row, group in load_e3_runs(results_dir, seeds):
        entry: Dict[str, Any] = {**row, "epochs": group[0]["config"]["epochs"]}
        for metric, per_seed in e3_seed_values(group).items():
            entry[f"{metric}_mean"] = statistics.mean(per_seed)
            entry[f"{metric}_std"] = statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0
        entry["fit_epochs"] = [
            next((ep for ep, acc in zip(r["epochs"], r["train_acc"]) if acc > 0.99), None)
            for r in group
        ]
        rows.append(entry)
    return rows


def _fit_range(fit_epochs: List[Optional[int]]) -> str:
    """Range over seeds of the first epoch with > 99 % train accuracy."""
    reached = [e for e in fit_epochs if e is not None]
    if not reached:
        return "not reached"
    low, high = min(reached), max(reached)
    text = str(low) if low == high else f"{low}-{high}"
    if len(reached) < len(fit_epochs):
        text += f" ({len(reached)}/{len(fit_epochs)} seeds)"
    return text


def print_e3_table(rows: List[Dict[str, Any]]) -> None:
    """Print the E3 table (percentages, mean ± sample std)."""
    def pct(r: Dict[str, Any], metric: str) -> str:
        return f"{100 * r[metric + '_mean']:6.2f} ± {100 * r[metric + '_std']:.2f}"

    print(f"{'Row':<4}{'alpha':<7}{'aug':<5}{'wd':<8}{'Train acc %':<16}"
          f"{'Test acc %':<16}{'Last-10 test %':<16}{'Dead ReLU %':<16}{'>99% at epoch'}")
    for r in rows:
        print(
            f"{r['row']:<4}{r['label_corruption']:<7.1f}"
            f"{'on' if r['augment'] else 'off':<5}{r['weight_decay']:<8g}"
            f"{pct(r, 'train_acc'):<16}{pct(r, 'test_acc'):<16}"
            f"{pct(r, 'test_acc_last10'):<16}"
            f"{pct(r, 'dead_relu_frac'):<16}{_fit_range(r['fit_epochs'])}"
        )


def e3_latex_table(rows: List[Dict[str, Any]]) -> str:
    """LaTeX ``tabular`` of the E3 results, for ``\\input`` in the report."""
    def pct(r: Dict[str, Any], metric: str) -> str:
        return f"${100 * r[metric + '_mean']:.2f} \\pm {100 * r[metric + '_std']:.2f}$"

    lines = [
        "% Generated by: python -m src.evaluate --e3 --latex report/e3_table.tex",
        "\\begin{tabular}{rlllrrrrr}",
        "  \\toprule",
        "  Row & Labels & Crop & Weight decay & Train acc.\\ (\\%) & Test acc.\\ (\\%) "
        "& Test, last 10 (\\%) & Dead ReLU (\\%) & $>99\\%$ at epoch \\\\",
        "  \\midrule",
    ]
    for r in rows:
        if r["row"] == 5:
            lines.append("  \\midrule")
        wd = "$5\\times10^{-4}$" if r["weight_decay"] else "off"
        lines.append(
            f"  {r['row']} & {'random' if r['label_corruption'] else 'true'} & "
            f"{'on' if r['augment'] else 'off'} & {wd} & {pct(r, 'train_acc')} & "
            f"{pct(r, 'test_acc')} & {pct(r, 'test_acc_last10')} & "
            f"{pct(r, 'dead_relu_frac')} & "
            f"{_fit_range(r['fit_epochs'])} \\\\"
        )
    lines += ["  \\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aggregate and display experiment results."
    )
    p.add_argument(
        "--results-dir",
        dest="results_dir",
        default="results/",
        help="Directory containing result JSON files (default: results/)",
    )
    p.add_argument(
        "--pattern",
        default="*.json",
        help="Glob pattern for result files (default: '*.json')",
    )
    p.add_argument(
        "--eval-only",
        dest="eval_only",
        action="store_true",
        help="If set, only print evaluation and exit (no additional side effects)",
    )
    p.add_argument(
        "--e3",
        action="store_true",
        help="Aggregate the E3 regularizer table from e3_*.json",
    )
    p.add_argument(
        "--latex",
        default=None,
        help="With --e3: also write the table as a LaTeX tabular to this path",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        if args.e3:
            rows = aggregate_e3(args.results_dir)
            print_e3_table(rows)
            if args.latex:
                Path(args.latex).write_text(e3_latex_table(rows), encoding="utf-8")
                print(f"[evaluate] LaTeX table -> {args.latex}")
        else:
            stats = aggregate_runs(args.results_dir, args.pattern)
            print_summary_table(stats)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[evaluate] ERROR: {exc}")
        raise SystemExit(1)
