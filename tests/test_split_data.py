"""Tests for running the evaluation chain on val, test or the amateur shards."""

import json
from dataclasses import asdict

import click
import numpy as np
import pandas as pd
import pytest
import torch
from test_evaluation_predict import _split
from test_event_test_only import _reference, _samples

from latent_trainer.evaluation.__main__ import _apply_calibration
from latent_trainer.evaluation.split_data import (
    frozen_dir,
    guard,
    load_ood,
    merge_splits,
    ood_context,
    read_predictions,
    refuse_held_out,
    split_dir,
)
from latent_trainer.features.data_utils import _split_from_spec, collate_event_sequences
from latent_trainer.features.event_transform import RACE_NAMES
from latent_trainer.features.preprocess_events import build_test_only_cache
from latent_trainer.features.type import EventSequenceDataset


def test_output_folders_keep_the_validation_names(tmp_path):
    """Validation keeps today's folders; held-out splits get their own."""
    assert split_dir(tmp_path, "moments", "val") == tmp_path / "moments_val"
    assert (
        split_dir(tmp_path, "feedback", "ood", "all") == tmp_path / "feedback_ood_all"
    )
    assert frozen_dir(tmp_path, "calibration") == tmp_path / "calibration_val"


def test_held_out_outputs_are_written_once(tmp_path):
    """A test or ood output is never overwritten without --force; val always is."""
    (tmp_path / "run_info.json").write_text("{}")
    guard(tmp_path, "val", force=False)
    guard(tmp_path, "test", force=True)
    for split in ("test", "ood"):
        with pytest.raises(click.ClickException, match="once"):
            guard(tmp_path, split, force=False)
    guard(tmp_path / "missing", "test", force=False)


def test_steps_that_choose_settings_refuse_held_out_splits():
    """Tuning, flows and figures are chosen on validation only."""
    refuse_held_out("val", "tune-event")
    with pytest.raises(click.BadParameter, match="validation only"):
        refuse_held_out("ood", "tune-event")


def _batch(split, indices):
    dataset = EventSequenceDataset(split, drop_tail_frac=0.0)
    return collate_event_sequences(
        [dataset[i] for i in indices], max_events_per_slice=8
    )


def test_merged_shards_read_like_the_parts():
    """Each replay of a merged split is the same replay of its shard."""
    first, second = _split(3), _split(5)
    merged = merge_splits([first, second])
    assert len(merged.labels) == 8
    pairs = [(first, i, i) for i in range(3)] + [(second, i, 3 + i) for i in range(5)]
    for part, own, position in pairs:
        expected, got = _batch(part, [own]), _batch(merged, [position])
        for key, value in expected.items():
            assert torch.equal(value, got[key]), key


def _write_shard(path, ids, reference_sha):
    spec, _ = build_test_only_cache(_samples(), ids, _reference())
    torch.save(asdict(spec), path)
    path.with_suffix(".json").write_text(
        json.dumps({"reference_sha256": reference_sha})
    )


def test_ood_shards_must_come_from_the_training_cache(tmp_path):
    """Shards merge in order; another reference or a repeated id is refused."""
    a, b = tmp_path / "x_part00.pt", tmp_path / "x_part01.pt"
    _write_shard(a, ["g/a1", "g/a2"], "abc")
    _write_shard(b, ["g/b1", "g/b2"], "abc")
    data, ids = load_ood([a, b], "abc")
    assert ids == ["g/a1", "g/a2", "g/b1", "g/b2"]
    assert data.labels.tolist() == [1, 0, 1, 0]
    with pytest.raises(click.ClickException, match="trained on"):
        load_ood([a], "other")
    _write_shard(b, ["g/a1", "g/b2"], "abc")
    with pytest.raises(click.ClickException, match="repeat"):
        load_ood([a, b], "abc")


def test_ood_context_has_no_player_overlap():
    """Amateur games are their own series and unseen in training."""
    shard, _ = build_test_only_cache(_samples(), ["g/a1", "g/a2"], _reference())
    data = _split_from_spec(shard, "test")
    context = ood_context(data, ["g/a1", "g/a2"], list(RACE_NAMES))
    assert context["series"].tolist() == ["g/a1", "g/a2"]
    assert (context["seen_players"] == 0).all()
    assert context["duration_s"].gt(0).all()


def _ticks(n_games=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for tick in range(6):
            rows.append(
                {
                    "replay_id": f"g{g}",
                    "label": g % 2,
                    "tick": tick,
                    "t_s": 30.0 * (tick + 1),
                    "is_last": tick == 5,
                    "logit": rng.normal() + (g % 2 - 0.5),
                }
            )
    return pd.DataFrame(rows)


def test_held_out_calibration_applies_the_validation_temperature(tmp_path):
    """Test and ood never refit: the frozen temperature is applied and recorded."""
    calibration = tmp_path / "calibration_val"
    calibration.mkdir()
    (calibration / "temperature.json").write_text(
        json.dumps({"seed": 45, "temperature": 2.0})
    )
    ood = tmp_path / "ood"
    ood.mkdir()
    ticks = pd.concat([_ticks().assign(seed=45), _ticks(seed=1).assign(seed=46)])
    ticks.to_parquet(ood / "predictions.parquet")
    assert len(read_predictions(tmp_path, "ood", 45)) == len(_ticks())

    unused = tmp_path / "unused.json"
    _apply_calibration(tmp_path, unused, 45, "ood", 20, False)
    info = json.loads((tmp_path / "calibration_ood" / "run_info.json").read_text())
    assert info["temperature"] == 2.0
    assert not (tmp_path / "calibration_ood" / "temperature.json").exists()
    with pytest.raises(click.ClickException, match="once"):
        _apply_calibration(tmp_path, unused, 45, "ood", 20, False)
    with pytest.raises(click.ClickException, match="seed 45"):
        _apply_calibration(tmp_path, unused, 46, "ood", 20, True)
