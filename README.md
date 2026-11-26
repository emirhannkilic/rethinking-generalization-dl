# Rethinking Generalization — CMP4509 Reproduction

Reproduction of **Zhang et al., "Understanding Deep Learning Requires Rethinking Generalization"** (ICLR 2017, [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)) for CMP4509 Introduction to Deep Learning, Fall 2026.

**Paper claim:** Standard deep networks can memorize completely random labels on CIFAR-10 to near-zero training error, proving that model capacity alone cannot explain generalization.

## Repository
[https://github.com/emirhannkilic/rethinking-generalization-dl](https://github.com/emirhannkilic/rethinking-generalization-dl)

## Project Structure
```
rethinking-generalization-dl/
├── src/
│   ├── utils.py          # Device selection, seed setting, I/O helpers
│   ├── data.py           # CIFAR-10 loading + label/input corruptions
│   ├── models.py         # SmallCNN and MLP architectures
│   ├── train.py          # Single training run + CLI entry point
│   ├── evaluate.py       # Aggregate results across seeds
│   ├── plot.py           # Generate PDF figures
│   └── constructive.py   # Theorem 1 constructive proof (CPU/float64)
├── report/
│   ├── main.tex          # LaTeX report (course template)
│   └── references.bib    # Bibliography
├── figures/              # Generated PDF plots (git-ignored)
├── results/              # JSON/CSV metrics per run (checkpoints git-ignored)
├── data/                 # CIFAR-10 download (git-ignored)
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites
- Python 3.10 or later
- Git

### 1. Create virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install PyTorch

Go to [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) and select your platform.

**Windows with NVIDIA GPU (CUDA 12.x):**
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**macOS (Apple Silicon — MPS backend):**
```bash
pip install torch torchvision
```

**CPU-only (any platform):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

> **macOS note:** If you encounter missing MPS operations, set:
> ```bash
> export PYTORCH_ENABLE_MPS_FALLBACK=1
> ```

### 3. Install remaining dependencies
```bash
pip install -r requirements.txt
```

## Smoke Test (1 epoch, ~500 samples — verify your setup)

**Windows PowerShell:**
```powershell
python -m src.train --smoke-test --epochs 1 --mode true_labels
```

**macOS/Linux:**
```bash
python -m src.train --smoke-test --epochs 1 --mode true_labels
```

Expected output: device announcement (cuda/mps/cpu), download progress, 1-epoch training, results saved to `results/`.

## Running Experiments

### E1 — Randomization Tests (Figure 1a/1b of paper)
```bash
# True labels (baseline)
python -m src.train --mode randomization --input-mode true --seeds 42 123 456 --epochs 100

# Random labels (100% corruption)
python -m src.train --mode randomization --input-mode true --corruption 1.0 --seeds 42 123 456 --epochs 100

# Shuffled pixels
python -m src.train --mode randomization --input-mode shuffled_pixels --seeds 42 123 456 --epochs 100

# Random pixels
python -m src.train --mode randomization --input-mode random_pixels --seeds 42 123 456 --epochs 100

# Gaussian noise
python -m src.train --mode randomization --input-mode gaussian_noise --seeds 42 123 456 --epochs 100
```

### E2 — Label Corruption Sweep (Figure 1c of paper)
```bash
python -m src.train --mode corruption_sweep --seeds 42 123 456 --epochs 100
# (Runs all corruption rates: 0.0, 0.2, 0.4, 0.6, 0.8, 1.0 automatically)
```

### Evaluate & Generate Figures
```bash
# Aggregate results (mean ± std across seeds)
python -m src.evaluate --results-dir results/ --pattern "*.json"

# Generate PDF plots
python -m src.plot --results-dir results/ --output-dir figures/
```

### Theorem 1 Constructive Proof
```bash
python -m src.constructive
```

## Device Selection
Device is selected automatically in `src/utils.py`: `cuda → mps → cpu`. No manual configuration needed.

## Reproducibility
- All experiments use 3 seeds: 42, 123, 456
- Results reported as mean ± std across seeds
- Corruption applied once per seed (not re-randomized per epoch)
- Test set always uses true (clean) labels
- No data augmentation, weight decay, or dropout for E1/E2

## Authors
CMP4509 term project group — Fall 2026.

---

## Analysis, Takeaways and Ideas (2026-11-26)

Based on the code, the 27 result files in `results/`, and arXiv:1611.03530v2. Where this section disagrees with the sections above or with `report/main.tex`, those have not been updated yet.

### Architecture

Pipeline: `data.py` (corrupt once, keep tensors on device) → `train.py` (one JSON per run) → `evaluate.py` / `plot.py`. `constructive.py` (Theorem 1) is independent of it.

| | This repo | Paper (CIFAR-10) |
|---|---|---|
| Main model | SmallCNN: 4 conv+BN blocks, then `Linear(16384→256)` → ReLU → `Linear(256→10)`; 5,158,730 params | Small Inception, 1,649,402 params; also AlexNet and MLPs |
| Params in the head | about 81% in the first linear layer | Inception ends in global mean pooling and one linear layer |
| Input | 32×32, scaled to [0, 1] | 28×28 center crop, per-image whitening |
| Learning rate | 0.01, constant | 0.1 (Inception) or 0.01 (AlexNet, MLP), ×0.95 per epoch |
| Optimizer | SGD, momentum 0.9, batch 128 | SGD, momentum 0.9 |

SmallCNN is about 3× **larger** than the paper's CIFAR-10 Inception, not a scaled-down version. Inception V3 was used on ImageNet only.

### Results (SmallCNN, 40 epochs, seeds 42/123/456, mean ± sample std)

| α | Train acc (%) | Final test acc (%) | Best test acc (%) | Best epoch | First epoch > 95% train |
|---|---|---|---|---|---|
| 0.0 | 100.00 ± 0.00 | 83.97 ± 0.21 | 84.03 ± 0.21 | 32–37 | 11 |
| 0.2 | 99.97 ± 0.04 | 69.23 ± 0.46 | 72.86 ± 1.01 | 4–10 | 24–25 |
| 0.4 | 98.33 ± 0.79 | 49.99 ± 1.06 | 68.35 ± 1.67 | 3–7 | 31–33 |
| 0.6 | 88.36 ± 1.50 | 30.56 ± 0.92 | 58.04 ± 3.23 | 6–9 | not reached |
| 0.8 | 73.91 ± 1.20 | 21.07 ± 1.44 | 30.05 ± 3.46 | 6–22 | not reached |
| 1.0 | 10.00 ± 0.10 | 10.00 ± 0.00 | — | — | not reached (failed, see below) |

Train accuracy is the running average over mini-batches, against corrupted labels. "Best" is picked on the test set, so it only indicates what early stopping could gain. The report's ± values are population std; these are sample std, as in `evaluate.py`.

Paper, Table 1, without random crop or weight decay (train / test %):

| Model | True labels | Random labels |
|---|---|---|
| Inception | 100.0 / 85.75 | 100.0 / 9.78 |
| AlexNet | 100.0 / 76.07 | 99.82 / 9.86 |
| MLP 1×512 | 100.0 / 50.51 | 99.34 / 10.61 |

| Paper claim | Status here |
|---|---|
| Networks fit random labels | **Not reproduced** by the saved runs |
| Networks fit shuffled pixels and noise | **Not tested**: saved runs also randomize labels, and inputs are defined differently |
| Test error grows steadily with label noise | Consistent up to α = 0.4; α = 0.6 and 0.8 had not converged (the paper compares converged nets), α = 1.0 failed |
| Convergence slows by a small constant factor | Partly: 2.2× at α = 0.2 and 2.9× at α = 0.4 (to 95% train accuracy) |
| Explicit regularization is neither necessary nor sufficient | Only the clean, unregularized baseline (83.97%); no regularized runs |
| Theorem 1 construction fits any labels | Reproduced numerically: 100% train accuracy for n = 100–2000, test 10.0–12.1% |

### Why α = 1.0 stays at 10%

The classifier head's ReLU units die in the first epoch. Once all 256 output zero, the network ignores its input, the loss sits at ln 10 ≈ 2.3026, and no gradient reaches earlier layers. In the repo configuration (seed 42), the share of head units that were zero on all 512 probe images was 62% after 10 steps, 96% after 41 steps and 100% at the end of epoch 1. The saved runs agree: for each seed, the train-accuracy curves of all four input modes differ by at most 0.22 points.

Diagnostic runs, α = 1.0, true pixels, **seed 42 only**, at most 60 epochs. To rerun them (about 17 minutes on an RTX 5070; output in `results/diagnostics/`):

```powershell
python -m src.diagnose_dying_relu
```

| Change from repo configuration | Train acc | Head units dead at end |
|---|---|---|
| None | 9.8% at epoch 5 | 99.6% |
| `BatchNorm1d(256)` between the first linear layer and its ReLU | **99.7% at epoch 14** | not measured |
| lr 0.001 | **99.9% at epoch 27** | 24% |
| Per-image whitening, lr 0.01 | 15.2% at epoch 60 | 90% |
| Per-image whitening, lr 0.1 × 0.95 per epoch | 68.2% at epoch 60 | 64% |

So the 40-epoch budget is not the explanation: two one-line changes memorize random labels well within it. This replaces the report's "symmetry plateau" explanation.

### Known issues to fix before submission

Code:
- `train.py --mode randomization` ignores `--input-mode` and `--corruption` and always runs all four input modes at α = 1.0. Each E1 command above therefore repeats the same runs, including the one labelled "True labels (baseline)". For a clean baseline use `--mode true_labels`.
- `run_experiments.py` runs the input modes at α = 0.0, unlike `train.py` and the saved results.
- `train.py --mode corruption_sweep` also runs α = 0.1.
- Input modes differ from the paper: shuffled pixels must permute train **and test** (here train only); "random pixels" is a different permutation per image (here uniform noise); Gaussian noise should match the dataset mean and variance (here N(0.5, 0.5²), clipped).
- `plot.py` has no `generate_all_figures`, so `run_experiments.py` skips figures. No committed code produces `convergence_slowdown.pdf`, and the committed figures' labels do not match `plot.py`.
- `evaluate.py` and `plot.py` with `*.json` average different experiments together. Use per-condition patterns such as `cnn_true_lc0.20_*.json`.
- `constructive.py` solves for n×10 output weights, so it has d + 11n parameters (14,072 at n = 1000), not 2n + d (5,072). Either fit a scalar target or report the larger count.

Report and deliverables:
- The abstract and setup say MLP-512 was trained; there are no MLP results.
- "The paper trains for 300+ epochs" is not in the v2 PDF; Figure 1a ends at 25 thousand steps.
- The Adam run on 1,000 random-label samples has no code or results in the repo.
- `ARCHITECTURE.md` plans E3 (regularizers), notebooks that run on Colab/Kaggle, and checkpoint resume; none exist yet.

### Takeaways

- Parameter count says what a network can represent, not what SGD will find: a 5.2M-parameter model failed where the paper's 1.6M-parameter one succeeded.
- A loss stuck at ln(number of classes) is a bug signal. Check activations before blaming the epoch budget.
- Clean-label accuracy can hide an optimization problem: α = 0.0 reached 100% train accuracy with the same setup that failed at α = 1.0.
- With noisy labels, test accuracy peaks early and then falls (68.4% → 50.0% at α = 0.4).

### Ideas, in priority order

1. Add the head BatchNorm, confirm α = 0.0 still behaves, then rerun every α and seed with that one configuration (about 4.5 min per 40-epoch run on an RTX 5070).
2. Fix the three input modes and run them with true labels, as in the paper.
3. Log the dead-unit fraction every epoch.
4. Run E3: random crop and weight decay on/off, for true and random labels.
5. Log accuracy separately on the clean and corrupted training subsets, to show which is learned first (`apply_label_corruption` already returns the original labels).
6. Study early stopping with a validation split taken from the training set.
7. Extension: a learning rate × head normalization grid at α = 1.0 over 3 seeds, to map when the head dies.
8. Extension: the paper's Section 5 minimum-norm linear solution on a CIFAR-10 subset, next to the Theorem 1 network.
