"""
train.py — Single training run for the rethinking-generalization study.

Implements the main training loop following Zhang et al. (2017):
  - SGD with momentum=0.9 (no augmentation, weight_decay=0 by default)
  - Optional random-crop augmentation and weight decay (E3)
  - In-memory data tensors on GPU/CPU (no DataLoader shuffle overhead)
  - Per-epoch tracking of train loss/accuracy (on CORRUPTED labels, measured
    after the epoch on un-augmented images), test loss/accuracy (always clean
    labels) and the fraction of dead head ReLU units
  - JSON result persistence and optional checkpoint saving

Usage as a module:
    from src.train import train_one_run
    result = train_one_run(config)

Usage from command line:
    python -m src.train --mode true_labels --epochs 40 --model cnn
    python -m src.train --mode e3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_device, set_seed, save_results
from src.data import build_tensors, random_crop
from src.models import SmallCNN, MLP, count_parameters


# ---------------------------------------------------------------------------
# E3 definition (explicit regularizers; Zhang et al. Table 1 and Appendix E)
# ---------------------------------------------------------------------------

E3_WEIGHT_DECAY = 5e-4   # fixed in advance, not tuned
E3_EPOCHS = 40           # same as the E1/E2 runs
E3_SEEDS = [42, 123, 456]

# Rows 1 and 5 are the E1 baselines, trained with the head-BatchNorm model.
E3_ROWS: List[Dict[str, Any]] = [
    {"row": 1, "label_corruption": 0.0, "augment": False, "weight_decay": 0.0},
    {"row": 2, "label_corruption": 0.0, "augment": True,  "weight_decay": 0.0},
    {"row": 3, "label_corruption": 0.0, "augment": False, "weight_decay": E3_WEIGHT_DECAY},
    {"row": 4, "label_corruption": 0.0, "augment": True,  "weight_decay": E3_WEIGHT_DECAY},
    {"row": 5, "label_corruption": 1.0, "augment": False, "weight_decay": 0.0},
    {"row": 6, "label_corruption": 1.0, "augment": False, "weight_decay": E3_WEIGHT_DECAY},
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_run_id(config: Dict[str, Any]) -> str:
    """Create a short, human-readable + unique run identifier from *config*.

    Format: ``{model}_{input_mode}_lc{label_corruption}_s{seed}``; E3 runs use
    ``e3_lc{label_corruption}_aug{0|1}_wd{weight_decay}_s{seed}``.  Both are
    followed by a 6-char hex hash for full uniqueness.
    """
    if config.get("experiment") == "E3":
        base = (
            f"e3_lc{config['label_corruption']:.2f}"
            f"_aug{int(config['augment'])}"
            f"_wd{config['weight_decay']:g}"
            f"_s{config['seed']}"
        )
    else:
        base = (
            f"{config['model_type']}"
            f"_{config['input_mode']}"
            f"_lc{config['label_corruption']:.2f}"
            f"_s{config['seed']}"
        )
    # Append a short hash of the full config for safety.
    cfg_str = json.dumps(config, sort_keys=True)
    short_hash = hashlib.md5(cfg_str.encode()).hexdigest()[:6]
    return f"{base}_{short_hash}"


def _build_model(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """Instantiate model from config and move to *device*."""
    mtype = config.get("model_type", "cnn").lower()
    dropout = config.get("dropout", 0.0)

    if mtype == "cnn":
        model = SmallCNN(dropout=dropout, head_bn=config.get("head_bn", True))
    elif mtype == "mlp":
        model = MLP(dropout=dropout)
    else:
        raise ValueError(f"Unknown model_type '{mtype}'. Choose 'cnn' or 'mlp'.")

    return model.to(device)


def _iter_batches(
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool = True,
):
    """Yield (x_batch, y_batch) mini-batches from in-memory tensors.

    Args:
        X:          Input tensor (N, …).
        y:          Label tensor (N,).
        batch_size: Mini-batch size.
        shuffle:    Whether to shuffle indices each call.

    Yields:
        Tuple ``(x_batch, y_batch)``.
    """
    n = X.shape[0]
    idx = torch.randperm(n, device=X.device) if shuffle else torch.arange(n, device=X.device)
    for start in range(0, n, batch_size):
        batch_idx = idx[start: start + batch_size]
        yield X[batch_idx], y[batch_idx]


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 512,
) -> tuple[float, float]:
    """Compute loss and accuracy over an in-memory dataset without gradients.

    Args:
        model:      Eval-mode model.
        X:          Input tensor (N, 3, 32, 32).
        y:          Label tensor (N,) — long.
        batch_size: Evaluation batch size.

    Returns:
        ``(mean_loss, accuracy)`` as Python floats.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    n = X.shape[0]

    for x_b, y_b in _iter_batches(X, y, batch_size, shuffle=False):
        logits = model(x_b)
        loss = F.cross_entropy(logits, y_b, reduction="sum")
        total_loss += loss.item()
        total_correct += (logits.argmax(dim=1) == y_b).sum().item()

    return total_loss / n, total_correct / n


def _evaluate_with_dead_units(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 512,
) -> tuple[float, float, float | None]:
    """Like :func:`_evaluate`, and also count dead head ReLU units.

    A unit is dead if it outputs zero for every image in *X*.

    Returns:
        ``(mean_loss, accuracy, dead_fraction)``; the last value is ``None`` for
        models without a ``head_relu`` attribute.
    """
    relu = getattr(model, "head_relu", None)
    if relu is None:
        return (*_evaluate(model, X, y, batch_size), None)

    alive: List[torch.Tensor] = []
    hook = relu.register_forward_hook(
        lambda module, inputs, output: alive.append((output > 0).any(dim=0))
    )
    try:
        loss, acc = _evaluate(model, X, y, batch_size)
    finally:
        hook.remove()

    dead = 1.0 - torch.stack(alive).any(dim=0).float().mean().item()
    return loss, acc, dead


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def train_one_run(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a single training run and return per-epoch metrics.

    Args:
        config: Dictionary with the following keys:

            ============ =====================================================
            Key          Description
            ============ =====================================================
            seed         int — master RNG seed
            epochs       int — number of training epochs
            lr           float — initial learning rate (default 0.01)
            batch_size   int — mini-batch size (default 128)
            model_type   str — "cnn" or "mlp"
            input_mode   str — "true" / "shuffled_pixels" / "random_pixels"
                               / "gaussian_noise"
            label_corruption float — fraction in [0,1] of labels to corrupt
            weight_decay float — L2 penalty on all parameters (0.0 for E1/E2)
            augment      bool — random crop on each training batch (E3 only)
            head_bn      bool — BatchNorm1d before the CNN head ReLU
            dropout      float — dropout probability (0.0 for E1/E2)
            data_dir     str | Path — root for CIFAR-10 data
            results_dir  str | Path — where to write JSON / .pt files
            save_checkpoint bool — whether to save model weights
            smoke_test   bool — if True, use tiny subset for debugging
            ============ =====================================================

    Returns:
        Dict containing:
          - ``config``: the full config dict
          - ``run_id``: string identifier
          - ``n_parameters``: int
          - ``epochs``: list of epoch indices (1-based)
          - ``train_loss``, ``train_acc``: per-epoch values measured after the
            epoch in eval mode, on un-augmented images and corrupted labels
          - ``running_train_loss``, ``running_train_acc``: averages over the
            mini-batches seen during the epoch (augmented if ``augment``)
          - ``test_loss``, ``test_acc``: lists of per-epoch floats
          - ``dead_relu_frac``: per-epoch fraction of head ReLU units that are
            zero on every training image (``None`` for the MLP)
          - ``wall_seconds``: total wall-clock time
    """
    # --- Defaults ---------------------------------------------------------- #
    cfg = {
        "lr": 0.01,
        "batch_size": 128,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "augment": False,
        "head_bn": True,
        "save_checkpoint": False,
        "smoke_test": False,
    }
    cfg.update(config)

    seed       = cfg["seed"]
    epochs     = cfg["epochs"]
    lr         = cfg["lr"]
    batch_size = cfg["batch_size"]
    wd         = cfg["weight_decay"]
    data_dir   = Path(cfg["data_dir"])
    results_dir = Path(cfg["results_dir"])
    smoke_test = cfg.get("smoke_test", False)

    # --- Reproducibility --------------------------------------------------- #
    set_seed(seed)
    device = get_device()

    # --- Data -------------------------------------------------------------- #
    print(f"[train] Loading data  (input_mode={cfg['input_mode']}, "
          f"label_corruption={cfg['label_corruption']:.2f}, seed={seed}) …")

    train_X, train_y, test_X, test_y = build_tensors(
        data_dir=data_dir,
        corruption_mode=cfg["input_mode"],
        label_corruption_rate=cfg["label_corruption"],
        seed=seed,
        device=device,
        smoke_test=smoke_test,
    )
    print(f"[train] train={train_X.shape[0]}, test={test_X.shape[0]}")

    # --- Model ------------------------------------------------------------- #
    model = _build_model(cfg, device)
    n_params = count_parameters(model)
    print(f"[train] {cfg['model_type'].upper()} — {n_params:,} parameters")

    # --- Optimiser --------------------------------------------------------- #
    # Always use disable_regularization() param groups, then override weight_decay.
    param_groups = model.disable_regularization()
    param_groups[0]["weight_decay"] = wd

    optimizer = torch.optim.SGD(
        param_groups,
        lr=lr,
        momentum=0.9,
    )
    criterion = nn.CrossEntropyLoss()

    # Separate RNG for the crops, so that turning augmentation on does not change
    # the mini-batch order of a given seed.
    crop_rng = torch.Generator(device=device).manual_seed(seed)

    # --- Run ID & result paths -------------------------------------------- #
    run_id = _make_run_id(cfg)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{run_id}.json"
    ckpt_path   = results_dir / f"{run_id}.pt"

    # --- Training loop ----------------------------------------------------- #
    history: Dict[str, List] = {
        "epochs": [],
        "train_loss": [],
        "train_acc": [],
        "running_train_loss": [],
        "running_train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "dead_relu_frac": [],
    }

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_n = 0

        for x_b, y_b in _iter_batches(train_X, train_y, batch_size, shuffle=True):
            if cfg["augment"]:
                x_b = random_crop(x_b, pad=4, generator=crop_rng)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            bs = x_b.shape[0]
            epoch_loss    += loss.item() * bs
            epoch_correct += (logits.detach().argmax(dim=1) == y_b).sum().item()
            epoch_n       += bs

        # Train metrics: un-augmented images, corrupted labels, eval mode.
        train_loss, train_acc, dead_frac = _evaluate_with_dead_units(
            model, train_X, train_y, batch_size=512
        )

        # Evaluation on test set (always clean labels).
        test_loss, test_acc = _evaluate(model, test_X, test_y, batch_size=512)

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["running_train_loss"].append(epoch_loss / epoch_n)
        history["running_train_acc"].append(epoch_correct / epoch_n)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["dead_relu_frac"].append(dead_frac)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:4d}/{epochs}  "
                f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                f"test_loss={test_loss:.4f}  test_acc={test_acc:.4f}"
                + ("" if dead_frac is None else f"  dead_relu={dead_frac:.3f}"),
                flush=True,
            )

    wall_seconds = time.time() - t0

    # --- Persist ----------------------------------------------------------- #
    result = {
        "run_id": run_id,
        "config": cfg,
        "n_parameters": n_params,
        "wall_seconds": wall_seconds,
        **history,
    }
    save_results(result_path, result)
    print(f"[train] Results -> {result_path}")

    if cfg["save_checkpoint"]:
        torch.save(model.state_dict(), ckpt_path)
        print(f"[train] Checkpoint -> {ckpt_path}")

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a network under various label/input corruptions."
    )
    p.add_argument(
        "--mode",
        choices=["randomization", "corruption_sweep", "true_labels", "e3"],
        default="true_labels",
        help="Experiment mode (default: true_labels)",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 456],
        metavar="SEED",
        help="One or more integer seeds (default: 42 123 456)",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Training epochs (default: {E3_EPOCHS} for e3, otherwise 100)",
    )
    p.add_argument(
        "--augment",
        action="store_true",
        help="Random crop (reflect pad 4) on training batches; not for --mode e3",
    )
    p.add_argument(
        "--weight-decay",
        dest="weight_decay",
        type=float,
        default=None,
        help="L2 penalty (default: 0.0); not for --mode e3",
    )
    p.add_argument(
        "--no-head-bn",
        dest="head_bn",
        action="store_false",
        help="Use the earlier CNN without BatchNorm in the head; not for --mode e3",
    )
    p.add_argument(
        "--rows",
        nargs="+",
        type=int,
        choices=[r["row"] for r in E3_ROWS],
        default=None,
        help="--mode e3 only: table rows to run (default: all six)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="--mode e3 only: retrain runs whose result file already exists",
    )
    p.add_argument(
        "--corruption",
        type=float,
        default=0.0,
        help="Label corruption rate in [0,1] (default: 0.0)",
    )
    p.add_argument(
        "--input-mode",
        dest="input_mode",
        choices=["true", "shuffled_pixels", "random_pixels", "gaussian_noise"],
        default="true",
        help="Input corruption mode (default: true)",
    )
    p.add_argument(
        "--model",
        choices=["cnn", "mlp"],
        default="cnn",
        help="Model architecture (default: cnn)",
    )
    p.add_argument(
        "--smoke-test",
        dest="smoke_test",
        action="store_true",
        help="Use 500 train / 100 test samples and 1 epoch for debugging",
    )
    p.add_argument(
        "--data-dir",
        dest="data_dir",
        default="data/",
        help="Directory for CIFAR-10 data (default: data/)",
    )
    p.add_argument(
        "--results-dir",
        dest="results_dir",
        default="results/",
        help="Directory for result JSON files (default: results/)",
    )
    args = p.parse_args(argv)

    if args.mode == "e3":
        # The E3 matrix fixes these; refuse them instead of ignoring them.
        fixed = {
            "--augment": args.augment,
            "--weight-decay": args.weight_decay is not None,
            "--no-head-bn": not args.head_bn,
            "--corruption": args.corruption != 0.0,
            "--input-mode": args.input_mode != "true",
            "--model": args.model != "cnn",
        }
        used = [flag for flag, is_set in fixed.items() if is_set]
        if used:
            p.error(f"--mode e3 does not accept {', '.join(used)}")
    elif args.rows is not None or args.overwrite:
        p.error("--rows and --overwrite are only valid with --mode e3")

    if args.epochs is None:
        args.epochs = E3_EPOCHS if args.mode == "e3" else 100
    return args


def build_e3_configs(
    base_config: Dict[str, Any],
    seeds: List[int],
    rows: List[int] | None = None,
) -> List[Dict[str, Any]]:
    """One config per (E3 row, seed), sharing everything else with *base_config*."""
    return [
        {
            **base_config,
            "experiment": "E3",
            "model_type": "cnn",
            "input_mode": "true",
            "head_bn": True,
            **row,
            "seed": seed,
        }
        for row in E3_ROWS
        if rows is None or row["row"] in rows
        for seed in seeds
    ]


def _run_mode(args: argparse.Namespace) -> None:
    """Dispatch experiment runs based on --mode."""
    base_config = {
        "epochs":          1 if args.smoke_test else args.epochs,
        "lr":              0.01,
        "batch_size":      128,
        "model_type":      args.model,
        "input_mode":      args.input_mode,
        "label_corruption": args.corruption,
        "weight_decay":    args.weight_decay or 0.0,
        "augment":         args.augment,
        "head_bn":         args.head_bn,
        "dropout":         0.0,
        "data_dir":        args.data_dir,
        "results_dir":     args.results_dir,
        "save_checkpoint": False,
        "smoke_test":      args.smoke_test,
    }

    if args.mode == "true_labels":
        # Baseline: no corruption, repeat over seeds.
        for seed in args.seeds:
            cfg = {**base_config, "seed": seed, "label_corruption": 0.0, "input_mode": "true"}
            train_one_run(cfg)

    elif args.mode == "randomization":
        # E1: fully random labels for different input corruption modes.
        for mode in ["true", "shuffled_pixels", "random_pixels", "gaussian_noise"]:
            for seed in args.seeds:
                cfg = {**base_config, "seed": seed, "label_corruption": 1.0, "input_mode": mode}
                train_one_run(cfg)

    elif args.mode == "corruption_sweep":
        # E2: vary label corruption rate.
        rates = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        for rate in rates:
            for seed in args.seeds:
                cfg = {**base_config, "seed": seed, "label_corruption": rate, "input_mode": "true"}
                train_one_run(cfg)
    elif args.mode == "e3":
        configs = build_e3_configs(base_config, args.seeds, args.rows)
        results_dir = Path(args.results_dir)
        for i, cfg in enumerate(configs, start=1):
            done = results_dir / f"{_make_run_id(cfg)}.json"
            print(f"[e3] {i}/{len(configs)}  row {cfg['row']}  seed {cfg['seed']}", flush=True)
            if done.exists() and not args.overwrite:
                print(f"[e3] {done} exists, skipping (use --overwrite to retrain)")
                continue
            train_one_run(cfg)

    else:
        raise ValueError(f"Unknown mode '{args.mode}'")


if __name__ == "__main__":
    _run_mode(_parse_args())
