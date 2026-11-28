"""
test_e3.py — Tests for the explicit-regularizer experiment (E3).
"""

import pytest
import torch

from src.evaluate import aggregate_e3, e3_latex_table
from src.models import SmallCNN
from src.plot import plot_e3_figures
from src.train import (
    E3_EPOCHS, E3_ROWS, E3_SEEDS, _evaluate_with_dead_units, _make_run_id,
    _parse_args, build_e3_configs,
)
from src.utils import save_results

BASE = {"epochs": E3_EPOCHS, "lr": 0.01, "batch_size": 128, "dropout": 0.0,
        "smoke_test": False}


def _write_fake_runs(results_dir, configs):
    for cfg in configs:
        n = cfg["epochs"]
        value = cfg["row"] / 10 + E3_SEEDS.index(cfg["seed"]) / 100
        save_results(results_dir / f"{_make_run_id(cfg)}.json", {
            "run_id": _make_run_id(cfg),
            "config": cfg,
            "epochs": list(range(1, n + 1)),
            **{key: [value] * n for key in
               ("train_acc", "test_acc", "train_loss", "test_loss", "dead_relu_frac")},
        })


def test_matrix_has_18_distinct_runs():
    configs = build_e3_configs(BASE, E3_SEEDS)
    assert len(configs) == 18
    assert len({_make_run_id(c) for c in configs}) == 18
    assert all(_make_run_id(c).startswith("e3_") for c in configs)
    assert all(c["head_bn"] and c["epochs"] == 40 for c in configs)
    assert not any(c["augment"] for c in configs if c["label_corruption"] == 1.0)
    assert {c["weight_decay"] for c in configs} == {0.0, 5e-4}


def test_cli_defaults_and_rejected_flags():
    assert _parse_args(["--mode", "e3"]).epochs == 40
    assert _parse_args(["--mode", "true_labels"]).epochs == 100
    with pytest.raises(SystemExit):
        _parse_args(["--mode", "e3", "--augment"])
    with pytest.raises(SystemExit):
        _parse_args(["--rows", "1"])


def test_aggregate_uses_sample_std(tmp_path):
    _write_fake_runs(tmp_path, build_e3_configs(BASE, E3_SEEDS))
    rows = aggregate_e3(tmp_path)
    assert [r["row"] for r in rows] == [r["row"] for r in E3_ROWS]
    assert rows[1]["test_acc_mean"] == pytest.approx(0.21)
    assert rows[1]["test_acc_std"] == pytest.approx(0.01)
    assert rows[1]["test_acc_last10_mean"] == pytest.approx(0.21)
    table = e3_latex_table(rows)
    assert table.count(r"\\") == 7
    body = [line for line in table.splitlines() if line.rstrip().endswith(r"\\")]
    assert all(line.replace(r"\%", "").count("&") == 8 for line in body)


def test_aggregate_rejects_missing_seed_and_mixed_settings(tmp_path):
    configs = build_e3_configs(BASE, E3_SEEDS)
    _write_fake_runs(tmp_path / "missing", configs[:-1])
    with pytest.raises(ValueError, match="row 6"):
        aggregate_e3(tmp_path / "missing")

    configs[0] = {**configs[0], "lr": 0.1}
    _write_fake_runs(tmp_path / "mixed", configs)
    with pytest.raises(ValueError, match="'lr'"):
        aggregate_e3(tmp_path / "mixed")


def test_plot_writes_both_figures_reproducibly(tmp_path):
    _write_fake_runs(tmp_path, build_e3_configs(BASE, E3_SEEDS))
    plot_e3_figures(tmp_path, tmp_path / "a")
    plot_e3_figures(tmp_path, tmp_path / "b")
    for name in ("e3_learning_curves.pdf", "e3_ablation_bar.pdf"):
        first = (tmp_path / "a" / name).read_bytes()
        assert first.startswith(b"%PDF")
        assert first == (tmp_path / "b" / name).read_bytes()


def test_dead_unit_fraction():
    model = SmallCNN(head_bn=False)
    with torch.no_grad():
        model.classifier[1].weight.zero_()
        model.classifier[1].bias.fill_(-1.0)
        model.classifier[1].bias[:64] = 1.0
    X, y = torch.rand(6, 3, 32, 32), torch.zeros(6, dtype=torch.long)
    _, _, dead = _evaluate_with_dead_units(model, X, y, batch_size=4)
    assert dead == pytest.approx(0.75)
    assert not model.head_relu._forward_hooks
