"""Tests for the flat guided-VAE final stage and its test predictions."""

import contextlib
import json
import types

import lightning
import numpy as np
import pandas as pd
import pytest
import torch

import latent_trainer.hyperparameter_search.guided_vae as flat_hpo
from latent_trainer.configs.experiment_config import ExperimentConfig
from latent_trainer.evaluation.flat import flat_logits, flat_test_table
from latent_trainer.features.type import NormalizedDataWithLabels
from latent_trainer.models.lightning.lit_guided_vae import LitGuidedVAE

WIDTH = 12


def _model(width: int = WIDTH) -> LitGuidedVAE:
    torch.manual_seed(0)
    return LitGuidedVAE(
        input_dim=width,
        encoder_hidden_dims=[16, 8],
        supervised_dim=2,
        latent_dim=6,
        learning_rate=1e-3,
        weight_decay=0.0,
        learning_rate_cls=1e-3,
        weight_decay_cls=0.0,
        classification_weight=1.0,
        mean=torch.zeros(1, width),
        std=torch.ones(1, width),
    )


def _save(model: LitGuidedVAE, path) -> str:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        path,
    )
    return str(path)


def test_flat_logits_come_from_the_encoder_mean():
    """Logits equal logit(cls(mu)) and do not change between calls."""
    model = _model().eval()
    x = torch.randn(10, 2, WIDTH)
    logits = flat_logits(model, x, batch_size=4)
    with torch.no_grad():
        mu, _ = model.model.encode(x)
        p = model.model.cls(mu).squeeze(-1).double()
    assert np.allclose(logits, torch.log(p / (1 - p)).numpy(), atol=1e-6)
    assert np.array_equal(logits, flat_logits(model, x, batch_size=4))
    # Batching only changes float rounding.
    assert np.allclose(logits, flat_logits(model, x), atol=1e-6)


def test_flat_logits_refuse_a_wrong_width():
    """A truncation mismatch (e.g. 781 columns into a 703-column model) fails."""
    with pytest.raises(ValueError, match="columns"):
        flat_logits(_model(), torch.randn(3, 2, WIDTH + 1))


def test_flat_test_table_has_one_full_row_per_seed_and_game(tmp_path):
    """Every seed predicts every game once, as the 'full' condition."""
    runs = [
        {"seed": 42, "checkpoint": _save(_model(), tmp_path / "a.ckpt")},
        {"seed": 43, "checkpoint": _save(_model(), tmp_path / "b.ckpt")},
    ]
    x = torch.randn(5, 2, WIDTH)
    labels = torch.tensor([0, 1, 1, 0, 1])
    ids = [f"r{i}" for i in range(5)]
    table = flat_test_table(runs, x, labels, ids, ["s0"] * 5, torch.device("cpu"))
    assert len(table) == 10
    assert set(table["condition"]) == {"full"}
    assert table.groupby("seed")["replay_id"].apply(list).tolist() == [ids, ids]
    assert np.allclose(table["p_win"], 1 / (1 + np.exp(-table["logit"])))
    with pytest.raises(ValueError, match="align"):
        flat_test_table(runs, x, labels, ids[:4], ["s0"] * 5, torch.device("cpu"))


def test_truncate_columns_cuts_every_split_and_the_statistics():
    """All splits and mean/std keep the same first columns; labels are kept."""
    data = NormalizedDataWithLabels(
        train_X=torch.randn(4, 2, 10),
        train_y=torch.ones(4),
        val_X=torch.randn(3, 2, 10),
        val_y=torch.ones(3),
        test_X=torch.randn(2, 2, 10),
        test_y=torch.ones(2),
        mean=torch.randn(1, 10),
        std=torch.ones(1, 10),
    )
    cut = flat_hpo.truncate_columns(data, 7)
    for name in ("train_X", "val_X", "test_X", "mean", "std"):
        assert torch.equal(getattr(cut, name), getattr(data, name)[..., :7])
    assert flat_hpo.truncate_columns(data, None) is data


def test_manifest_hash_refuses_caches_built_before_the_manifest(tmp_path):
    """A cache without replay ids cannot be matched to other caches."""
    old = tmp_path / "old.pt"
    torch.save({"test_ids": [], "splits_sha256": ""}, old)
    with pytest.raises(ValueError, match="no split manifest"):
        flat_hpo.manifest_hash(old)
    new = tmp_path / "new.pt"
    torch.save({"test_ids": ["a"], "splits_sha256": "abc"}, new)
    assert flat_hpo.manifest_hash(new) == "abc"


def test_final_stage_serves_the_median_seed_and_writes_results(tmp_path, monkeypatch):
    """Five seeds train; the median best val_vae_loss is served."""
    losses = {42: 0.9, 43: 0.5, 44: 0.7, 45: 0.6, 46: 0.8}
    seeds_seen = []

    def fake_train(**kwargs):
        seed = int(kwargs["trial_tag"].removeprefix("final_s"))
        seeds_seen.append(seed)
        return {
            "checkpoint": f"ckpt_{seed}",
            "best_val_vae_loss": losses[seed],
            "run_id": f"run_{seed}",
            "epochs": 10.0,
        }

    data = NormalizedDataWithLabels(
        *(torch.zeros(2, 2, 4), torch.zeros(2)) * 3,
        mean=torch.zeros(1, 4),
        std=torch.ones(1, 4),
    )
    tags = {}
    monkeypatch.setattr(flat_hpo, "train_guided_pipeline", fake_train)
    monkeypatch.setattr(flat_hpo, "manifest_hash", lambda path: "splits")
    monkeypatch.setattr(flat_hpo, "file_sha256", lambda path: "cache")
    monkeypatch.setattr(flat_hpo, "load_and_normalize", lambda path: data)
    monkeypatch.setattr(
        flat_hpo, "load_guided_vae_params_from_mlflow", lambda **kw: {"latent_dim": 16}
    )
    monkeypatch.setattr(
        flat_hpo,
        "start_parent_run",
        lambda **kw: contextlib.nullcontext(
            types.SimpleNamespace(info=types.SimpleNamespace(run_id="parent"))
        ),
    )
    monkeypatch.setattr(
        flat_hpo,
        "MlflowClient",
        lambda **kw: types.SimpleNamespace(
            set_tag=lambda run_id, key, value: tags.update({run_id: value})
        ),
    )
    monkeypatch.setattr(flat_hpo.mlflow, "log_artifact", lambda path: None)
    monkeypatch.setattr(flat_hpo, "OUTPUT_DIR", tmp_path)

    config = ExperimentConfig(
        sweep=False,
        experiment_name="flat_test",
        dataset_filename="cache.pt",
        mlflow_source_experiment="src",
        mlflow_source_run="paper",
        max_input_dim=703,
    )
    report = flat_hpo.run_guided_vae_final(config)
    assert seeds_seen == [42, 43, 44, 45, 46]
    assert report["served"]["seed"] == 44  # 0.5, 0.6, [0.7], 0.8, 0.9
    assert tags == {"run_44": "true"}
    saved = json.loads(
        (tmp_path / "hpo" / "flat_test" / "final_results.json").read_text()
    )
    assert saved["pipeline"] == "guided_vae" and saved["max_input_dim"] == 703
    assert [r["best_val_objective"] for r in saved["runs"]] == list(losses.values())


def test_final_stage_needs_a_source_run():
    """Without a source run there is no config to retrain."""
    config = ExperimentConfig(sweep=False, experiment_name="x")
    with pytest.raises(ValueError, match="source"):
        flat_hpo.run_guided_vae_final(config)


def test_compare_runs_only_at_times_both_models_have():
    """A whole-game-only model is compared at 'end' alone."""
    from latent_trainer.evaluation.compare import END, at_times, paired_comparison

    tick_s = 160 / 22.4
    rows = []
    for g in range(30):
        for tick in range(20):
            rows.append(
                {
                    "seed": 1,
                    "replay_id": f"r{g}",
                    "series": f"s{g}",
                    "label": g % 2,
                    "tick": tick,
                    "t_s": max(tick * 160, 1) / 22.4,
                    "horizon_s": 19 * tick_s,
                    "is_last": tick == 19,
                    "logit": float(g % 2) - 0.5 + 0.1 * tick,
                }
            )
    ticks = at_times(pd.DataFrame(rows), [5 * tick_s])
    end_only = ticks[ticks["time"] == END].copy()
    table = paired_comparison(ticks, end_only, 1, 1, n_boot=10)
    assert list(table["time"]) == [END]
    with pytest.raises(ValueError, match="share no game time"):
        paired_comparison(ticks[ticks["time"] != END], end_only, 1, 1, n_boot=10)
