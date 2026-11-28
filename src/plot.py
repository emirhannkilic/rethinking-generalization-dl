"""
plot.py — Figure generation for the rethinking-generalization study.

Produces publication-quality plots reproducing key figures from
Zhang et al. (2017):
  - Learning curves (train / test accuracy vs epoch) grouped by corruption type,
    with ± 1 std shading across seeds.
  - Corruption sweep: test error vs label corruption rate.
  - E3 (explicit regularizers): learning curves and an ablation bar chart,
    mean ± sample std over seeds, computed from ``e3_*.json``.

All figures are saved as vector PDFs.

Usage:
    python -m src.plot --results-dir results/ --output-dir figures/
    python -m src.plot --e3
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from src.evaluate import e3_seed_values, load_e3_runs
from src.utils import load_results


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FONT_SIZE   = 12
FIG_SIZE    = (10, 6)
LINE_STYLES = ["-", "--", "-.", ":"]
COLORS      = plt.cm.tab10.colors  # type: ignore[attr-defined]

# Human-readable labels for input corruption modes.
MODE_LABELS: Dict[str, str] = {
    "true":           "True labels",
    "shuffled_pixels": "Shuffled pixels",
    "random_pixels":  "Random pixels",
    "gaussian_noise": "Gaussian noise",
}


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------

def plot_learning_curves(
    runs_data: List[Dict[str, Any]],
    output_path: str | Path,
    title: str = "Learning Curves",
    shaded_std: bool = True,
    group_by: str = "input_mode",
) -> None:
    """Plot train and test accuracy curves grouped by a config key.

    When multiple runs share the same group key (e.g. same ``input_mode`` but
    different seeds), their curves are averaged and ± 1 std is drawn as a
    shaded band.

    Args:
        runs_data:   List of result dicts (each from :func:`train_one_run`).
        output_path: Destination PDF path.
        title:       Figure title.
        shaded_std:  Draw ± 1 std shading across seeds when True.
        group_by:    Config key to group by (``"input_mode"`` or
                     ``"label_corruption"``).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Group runs by their config key value.
    groups: Dict[Any, List[Dict]] = collections.defaultdict(list)
    for run in runs_data:
        key = run.get("config", {}).get(group_by, run.get(group_by, "unknown"))
        groups[key].append(run)

    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE, sharey=False)
    fig.suptitle(title, fontsize=FONT_SIZE + 2)

    for ax in axes:
        ax.tick_params(labelsize=FONT_SIZE - 1)
        ax.set_xlabel("Epoch", fontsize=FONT_SIZE)

    axes[0].set_ylabel("Training Accuracy", fontsize=FONT_SIZE)
    axes[1].set_ylabel("Test Accuracy",     fontsize=FONT_SIZE)

    legend_handles = []

    for idx, (key, run_list) in enumerate(sorted(groups.items(), key=lambda x: str(x[0]))):
        color = COLORS[idx % len(COLORS)]
        ls    = LINE_STYLES[idx % len(LINE_STYLES)]

        # Determine the common epoch axis (use the shortest run to be safe).
        min_len = min(len(r["train_acc"]) for r in run_list)
        epochs_arr = np.array(run_list[0]["epochs"][:min_len])

        train_matrix = np.array([r["train_acc"][:min_len] for r in run_list])  # (seeds, E)
        test_matrix  = np.array([r["test_acc"][:min_len]  for r in run_list])

        train_mean = train_matrix.mean(axis=0)
        test_mean  = test_matrix.mean(axis=0)

        # Readable group label.
        if group_by == "input_mode":
            label = MODE_LABELS.get(str(key), str(key))
        elif group_by == "label_corruption":
            label = f"Corruption {float(key):.0%}"
        else:
            label = str(key)

        for ax, mean_arr, matrix in [
            (axes[0], train_mean, train_matrix),
            (axes[1], test_mean,  test_matrix),
        ]:
            ax.plot(epochs_arr, mean_arr, color=color, linestyle=ls, linewidth=2.0)
            if shaded_std and len(run_list) > 1:
                std_arr = matrix.std(axis=0)
                ax.fill_between(
                    epochs_arr,
                    mean_arr - std_arr,
                    mean_arr + std_arr,
                    color=color,
                    alpha=0.15,
                )

        legend_handles.append(
            mpatches.Patch(color=color, label=label)
        )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(len(legend_handles), 4),
        fontsize=FONT_SIZE - 1,
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved learning curves → {output_path}")


# ---------------------------------------------------------------------------
# Corruption sweep
# ---------------------------------------------------------------------------

def plot_corruption_sweep(
    sweep_data: List[Dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Plot test error (1 − accuracy) vs label corruption rate.

    *sweep_data* should contain one dict per (corruption_rate × seed)
    combination.  Runs are grouped by corruption rate and averaged across
    seeds.

    Args:
        sweep_data:  List of result dicts from a corruption sweep experiment.
        output_path: Destination PDF path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect final test accuracy per corruption rate.
    rate_to_errs: Dict[float, List[float]] = collections.defaultdict(list)
    for run in sweep_data:
        rate = float(run.get("config", {}).get("label_corruption", 0.0))
        final_test_acc = run["test_acc"][-1] if run["test_acc"] else float("nan")
        rate_to_errs[rate].append(1.0 - final_test_acc)

    rates = sorted(rate_to_errs.keys())
    means = [np.mean(rate_to_errs[r]) for r in rates]
    stds  = [np.std(rate_to_errs[r])  for r in rates]

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.errorbar(
        rates,
        means,
        yerr=stds,
        fmt="o-",
        color=COLORS[0],
        linewidth=2.0,
        capsize=4,
        markersize=6,
    )
    ax.set_xlabel("Label Corruption Rate", fontsize=FONT_SIZE)
    ax.set_ylabel("Test Error",            fontsize=FONT_SIZE)
    ax.set_title("Test Error vs Label Corruption Rate", fontsize=FONT_SIZE + 2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=0.0)
    ax.tick_params(labelsize=FONT_SIZE - 1)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved corruption sweep → {output_path}")


# ---------------------------------------------------------------------------
# E3: explicit regularizers
# ---------------------------------------------------------------------------

# Colour and marker identify labels/cropping, line style identifies weight decay,
# so the six conditions stay distinguishable in greyscale and for colour-blind
# readers.  The three colours pass an all-pairs colour-vision check on white.
E3_BLUE, E3_ORANGE, E3_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
E3_STYLES: Dict[int, Dict[str, Any]] = {
    1: {"color": E3_BLUE,   "linestyle": "-",  "marker": "o", "label": "1: true labels"},
    2: {"color": E3_ORANGE, "linestyle": "-",  "marker": "s", "label": "2: true, crop"},
    3: {"color": E3_BLUE,   "linestyle": "--", "marker": "o", "label": "3: true, WD"},
    4: {"color": E3_ORANGE, "linestyle": "--", "marker": "s", "label": "4: true, crop + WD"},
    5: {"color": E3_AQUA,   "linestyle": "-",  "marker": "^", "label": "5: random labels"},
    6: {"color": E3_AQUA,   "linestyle": "--", "marker": "^", "label": "6: random, WD"},
}
E3_BAR_FINAL, E3_BAR_LAST10 = "#1c5cab", "#86b6ef"   # one hue, two steps
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

# Sized for the report's text width (16 cm), so fonts print at their stated size.
E3_WIDTH = 6.3
E3_RC = {
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c3c2b7",
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
}


def _save_pdf(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # No creation date: the same results give the same file.
    fig.savefig(output_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[plot] Saved {output_path}")


def plot_e3_learning_curves(grouped: list, output_path: str | Path) -> None:
    """Train and test accuracy against epoch for the six E3 rows.

    Args:
        grouped:     Output of :func:`src.evaluate.load_e3_runs`.
        output_path: Destination PDF path.
    """
    with plt.rc_context(E3_RC):
        fig, axes = plt.subplots(1, 2, figsize=(E3_WIDTH, 3.35))

        # Zooms on the late epochs, where the true-label lines lie close together.
        zooms = (
            (axes[0], "train_acc", (85, 101), [85, 90, 95, 100]),
            (axes[1], "test_acc",  (70, 91),  [70, 75, 80, 85, 90]),
        )
        insets = [ax.inset_axes([0.45, 0.22, 0.52, 0.42]) for ax, *_ in zooms]
        first_zoom_epoch = 20

        for index, (row, runs) in enumerate(grouped):
            style = E3_STYLES[row["row"]]
            epochs = np.array(runs[0]["epochs"])
            targets = [(ax, metric) for ax, metric, *_ in zooms]
            targets += [(inset, metric) for inset, (_, metric, *_) in zip(insets, zooms)]
            for ax, metric in targets:
                values = 100 * np.array([r[metric] for r in runs])       # (seeds, epochs)
                mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
                zoomed = ax in insets
                shown = epochs >= (first_zoom_epoch if zoomed else epochs[0])
                ax.fill_between(epochs[shown], (mean - std)[shown], (mean + std)[shown],
                                color=style["color"], alpha=0.15, linewidth=0)
                ax.plot(
                    epochs[shown], mean[shown], color=style["color"],
                    linestyle=style["linestyle"], linewidth=1.3,
                    marker=None if zoomed else style["marker"],
                    markevery=(index, 8), markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.6,
                )

        for ax, title in zip(axes, ("(a) Training accuracy", "(b) Test accuracy (clean)")):
            ax.set_title(title, loc="left")
            ax.set_xlabel("Epoch")
            ax.set_xlim(1, epochs[-1])
            ax.set_xticks([1, 10, 20, 30, 40])
            ax.set_ylim(0, 103)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
        axes[0].set_ylabel("Accuracy (%)")

        for inset, (_, _, limits, ticks) in zip(insets, zooms):
            inset.set_xlim(first_zoom_epoch, epochs[-1])
            inset.set_ylim(*limits)
            inset.set_xticks([20, 30, 40])
            inset.set_yticks(ticks)
            inset.tick_params(labelsize=6, length=2)
            inset.grid(axis="y", color=GRID, linewidth=0.5)
            inset.set_title("epochs 20\u201340, zoomed", fontsize=6.5, color=MUTED, pad=2)
            for spine in inset.spines.values():
                spine.set_visible(True)

        # The legend fills column by column: one column per colour.
        handles = [
            Line2D([], [], markersize=4.5, linewidth=1.3, markeredgecolor="white",
                   markeredgewidth=0.6, **E3_STYLES[i])
            for i in (1, 3, 2, 4, 5, 6)
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                   handlelength=3.2, columnspacing=1.8)
        fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
        _save_pdf(fig, Path(output_path))


def plot_e3_ablation_bar(grouped: list, output_path: str | Path) -> None:
    """Grouped bars: final-epoch and last-10-epoch accuracy for the six E3 rows.

    Bars are means over seeds with ±1 sample std error bars; dots are the
    individual seeds.

    Args:
        grouped:     Output of :func:`src.evaluate.load_e3_runs`.
        output_path: Destination PDF path.
    """
    names = {1: "true", 2: "true\ncrop", 3: "true\nWD", 4: "true\ncrop + WD",
             5: "random", 6: "random\nWD"}
    rows = [row["row"] for row, _ in grouped]
    seeds = [e3_seed_values(runs) for _, runs in grouped]
    x = np.arange(len(rows))
    width = 0.38

    with plt.rc_context(E3_RC):
        fig, axes = plt.subplots(2, 1, figsize=(E3_WIDTH, 5.3), sharex=True)

        panels = (
            (axes[0], "train_acc", "(a) Training accuracy"),
            (axes[1], "test_acc", "(b) Test accuracy (clean)"),
        )
        for ax, metric, title in panels:
            for offset, key, color in ((-width / 2, metric, E3_BAR_FINAL),
                                       (width / 2, f"{metric}_last10", E3_BAR_LAST10)):
                values = [100 * np.array(s[key]) for s in seeds]
                means = [v.mean() for v in values]
                stds = [v.std(ddof=1) for v in values]
                ax.bar(x + offset, means, width - 0.03, color=color, zorder=2)
                ax.errorbar(x + offset, means, yerr=stds, fmt="none", ecolor=INK,
                            elinewidth=0.9, capsize=3, capthick=0.9, zorder=3)
                for xi, per_seed in zip(x + offset, values):
                    jitter = np.linspace(-0.09, 0.09, len(per_seed))
                    ax.scatter(xi + jitter, per_seed, s=13, color="white",
                               edgecolors=INK, linewidths=0.7, zorder=4)
                # Value labels above each bar, clear of the error bar and dots.
                for xi, v, mean, std in zip(x + offset, values, means, stds):
                    top = max(mean + std, v.max())
                    ax.annotate(f"{mean:.1f}", (xi, top), xytext=(0, 3),
                                textcoords="offset points", ha="center",
                                va="bottom", fontsize=6.5)

            ax.set_title(title, loc="left")
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 136)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
            # Shade the rows the text discusses.
            for first, last in ((3, 4), (5, 6)):
                ax.axvspan(rows.index(first) - 0.48, rows.index(last) + 0.48,
                           color="#f0efec", zorder=-1, linewidth=0)

        def band_note(ax: plt.Axes, first: int, text: str) -> None:
            ax.text(rows.index(first) + 0.5, 133, text, ha="center", va="top",
                    fontsize=7, color=MUTED)

        test_std = {n: 100 * np.std(s["test_acc"], ddof=1) for n, s in zip(rows, seeds)}
        random_train = [100 * v for n, s in zip(rows, seeds) if n in (5, 6)
                        for v in s["train_acc"]]
        # Rounded down, so the note never claims more than the worst seed reached.
        worst = np.floor(10 * min(random_train)) / 10
        band_note(axes[0], 5, f"random labels memorized\n(lowest seed: {worst:.1f}% train)")
        band_note(axes[1], 3, f"weight decay: seed std at epoch 40\n"
                              f"{test_std[3]:.1f} and {test_std[4]:.1f} points "
                              f"(rows 1\u20132: {test_std[1]:.1f}, {test_std[2]:.1f})")
        band_note(axes[1], 5, "random labels\n(10 classes: chance = 10%)")
        axes[1].axhline(10, color=MUTED, linewidth=0.7, linestyle=":", zorder=1)

        axes[1].set_xticks(x, [f"Row {n}\n{names[n]}" for n in rows])
        axes[1].set_xlim(-0.55, len(rows) - 0.45)
        for ax in axes:
            ax.tick_params(axis="x", length=0)

        handles = [
            mpatches.Patch(color=E3_BAR_FINAL, label="epoch 40"),
            mpatches.Patch(color=E3_BAR_LAST10, label="mean of epochs 31\u201340"),
            Line2D([], [], linestyle="none", marker="o", markersize=4,
                   markerfacecolor="white", markeredgecolor=INK, label="one seed"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.0)
        _save_pdf(fig, Path(output_path))


def plot_e3_figures(results_dir: str | Path, output_dir: str | Path) -> None:
    """Write both E3 figures from the ``e3_*.json`` files in *results_dir*."""
    grouped = load_e3_runs(results_dir)
    output_dir = Path(output_dir)
    plot_e3_learning_curves(grouped, output_dir / "e3_learning_curves.pdf")
    plot_e3_ablation_bar(grouped, output_dir / "e3_ablation_bar.pdf")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate plots from experiment result JSON files."
    )
    p.add_argument(
        "--results-dir",
        dest="results_dir",
        default="results/",
        help="Directory containing result JSON files (default: results/)",
    )
    p.add_argument(
        "--output-dir",
        dest="output_dir",
        default="figures/",
        help="Directory to write PDF figures (default: figures/)",
    )
    p.add_argument(
        "--pattern",
        default="*.json",
        help="Glob pattern for result files (default: '*.json')",
    )
    p.add_argument(
        "--group-by",
        dest="group_by",
        default="input_mode",
        choices=["input_mode", "label_corruption"],
        help="Config key to group curves by (default: input_mode)",
    )
    p.add_argument(
        "--title",
        default="Learning Curves",
        help="Figure title for learning curves plot",
    )
    p.add_argument(
        "--no-shading",
        dest="shaded_std",
        action="store_false",
        help="Disable ± std shading",
    )
    p.add_argument(
        "--e3",
        action="store_true",
        help="Write the two E3 figures from e3_*.json (ignores the other options "
             "except --results-dir and --output-dir)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir)

    if args.e3:
        try:
            plot_e3_figures(results_dir, output_dir)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[plot] ERROR: {exc}")
            raise SystemExit(1)
        raise SystemExit(0)

    files = sorted(results_dir.glob(args.pattern))
    if not files:
        print(f"[plot] No files matching '{args.pattern}' in '{results_dir}'")
        raise SystemExit(1)

    runs_data = [load_results(fp) for fp in files]
    print(f"[plot] Loaded {len(runs_data)} result file(s).")

    # Learning curves.
    lc_path = output_dir / "learning_curves.pdf"
    plot_learning_curves(
        runs_data,
        output_path=lc_path,
        title=args.title,
        shaded_std=args.shaded_std,
        group_by=args.group_by,
    )

    # Corruption sweep (only makes sense when group_by == "label_corruption").
    if args.group_by == "label_corruption":
        sweep_path = output_dir / "corruption_sweep.pdf"
        plot_corruption_sweep(runs_data, output_path=sweep_path)
