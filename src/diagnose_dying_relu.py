"""
diagnose_dying_relu.py — Why SmallCNN fails to fit fully random labels.

Trains on true pixels with 100 % random labels and tracks how many of the 256
ReLU units in the classifier head are dead, i.e. output zero on every probe
image. Then repeats the run with single changes to the configuration.

  Variant                    Change from the repo configuration
  -------------------------  ------------------------------------------------
  A_repo_baseline            none (5 epochs)
  B_headBN_lr0.01            BatchNorm1d(256) before the head ReLU
  C_whiten_lr0.01            per-image whitening
  D_whiten_lr0.1_decay0.95   whitening, lr 0.1, x0.95 per epoch
  E_repo_lr0.001             lr 0.001

Each run stops once training accuracy exceeds 99 %. Dead units are not measured
for the head-BatchNorm variant. All variants take roughly 17 minutes on an
RTX 5070; running without a GPU is far slower.

Usage:
    python -m src.diagnose_dying_relu

Output goes to results/diagnostics/, a sub-folder so that the "*.json" globs of
evaluate.py and plot.py do not pick it up.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import build_tensors
from src.models import SmallCNN
from src.utils import get_device, save_results, set_seed

BATCH_SIZE = 128
PROBE_SIZE = 512
STOP_ACC = 0.99
# 1-based SGD steps of the first epoch at which the head is inspected.
PROBE_STEPS = set(range(1, 11)) | {21, 41, 81, 161, 391}

VARIANTS: Dict[str, Dict[str, Any]] = {
    "A_repo_baseline":          {"epochs": 5},
    "B_headBN_lr0.01":          {"head_bn": True},
    "C_whiten_lr0.01":          {"whiten": True},
    "D_whiten_lr0.1_decay0.95": {"whiten": True, "lr": 0.1, "decay": 0.95},
    "E_repo_lr0.001":           {"lr": 0.001},
}


def whiten_images(x: torch.Tensor) -> torch.Tensor:
    """Per-image whitening, as TensorFlow's ``per_image_whitening``."""
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1.0 / x[0].numel() ** 0.5)
    return (x - mean) / std


@torch.no_grad()
def head_stats(model: SmallCNN, probe: torch.Tensor) -> Tuple[float, float]:
    """Return (fraction of dead head units, mean per-class std of the logits).

    BatchNorm uses the statistics of the probe batch; its running statistics are
    restored afterwards, so probing does not change the training run.
    """
    seen: Dict[str, torch.Tensor] = {}
    hook = model.classifier[2].register_forward_hook(
        lambda module, inputs, output: seen.update(act=output.detach().clone())
    )
    was_training = model.training
    buffers = [b.clone() for b in model.buffers()]
    model.train()
    logits = model(probe)
    for buf, old in zip(model.buffers(), buffers):
        buf.copy_(old)
    model.train(was_training)
    hook.remove()
    dead = (seen["act"] <= 0).all(dim=0).float().mean().item()
    return dead, logits.std(dim=0).mean().item()


def run_variant(
    name: str,
    X: torch.Tensor,
    y: torch.Tensor,
    seed: int,
    epochs: int = 60,
    lr: float = 0.01,
    decay: float = 1.0,
    head_bn: bool = False,
) -> Dict[str, Any]:
    """Train one variant and return its per-epoch (and first-epoch step) log."""
    set_seed(seed)
    model = SmallCNN(head_bn=False)  # the architecture that failed
    if head_bn:
        c = model.classifier
        model.classifier = nn.Sequential(c[0], c[1], nn.BatchNorm1d(256), nn.ReLU(), c[4])
    model.to(X.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=decay)
    probe = X[:PROBE_SIZE]
    log: Dict[str, Any] = {"epochs": [], "steps": []}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X), device=X.device)
        loss_sum = correct = 0.0
        for step, start in enumerate(range(0, len(X), BATCH_SIZE), start=1):
            idx = perm[start: start + BATCH_SIZE]
            logits = model(X[idx])
            loss = F.cross_entropy(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y[idx]).sum().item()
            if epoch == 1 and not head_bn and step in PROBE_STEPS:
                dead, spread = head_stats(model, probe)
                log["steps"].append(
                    {"step": step, "loss": loss.item(), "dead_head": dead, "logit_std": spread}
                )
                print(f"[{name}] step {step:3d}  loss={loss.item():.4f}  dead_head={dead:.3f}")
        scheduler.step()

        row = {"epoch": epoch, "loss": loss_sum / len(X), "acc": correct / len(X)}
        if not head_bn:
            row["dead_head"], row["logit_std"] = head_stats(model, probe)
        log["epochs"].append(row)
        dead_txt = f"  dead_head={row['dead_head']:.3f}" if "dead_head" in row else ""
        print(f"[{name}] epoch {epoch:3d}  loss={row['loss']:.4f}  acc={row['acc']:.4f}"
              f"{dead_txt}  t={time.time() - t0:.0f}s", flush=True)
        if row["acc"] > STOP_ACC:
            break

    return log


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Diagnose dying ReLUs at 100 %% label corruption.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    p.add_argument("--data-dir", default="data/", help="CIFAR-10 directory (default: data/)")
    p.add_argument(
        "--output",
        default=None,
        help="Result JSON (default: results/diagnostics/dying_relu_seed<seed>.json)",
    )
    args = p.parse_args(argv)
    output = Path(args.output or f"results/diagnostics/dying_relu_seed{args.seed}.json")

    device = get_device()
    X, y, _, _ = build_tensors(
        data_dir=args.data_dir,
        corruption_mode="true",
        label_corruption_rate=1.0,
        seed=args.seed,
        device=device,
    )
    X_white = whiten_images(X)

    result: Dict[str, Any] = {
        "config": {
            "seed": args.seed,
            "input_mode": "true",
            "label_corruption": 1.0,
            "batch_size": BATCH_SIZE,
            "probe_size": PROBE_SIZE,
            "device": device.type,
            "torch": torch.__version__,
        },
        "variants": {},
    }
    for name, options in VARIANTS.items():
        options = dict(options)
        inputs = X_white if options.pop("whiten", False) else X
        result["variants"][name] = {
            "options": VARIANTS[name],
            **run_variant(name, inputs, y, args.seed, **options),
        }
        save_results(output, result)  # after each variant, so partial runs are kept

    print(f"[diagnose] Results → {output}")


if __name__ == "__main__":
    main()
