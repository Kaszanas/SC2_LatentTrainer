"""Tests for per-tick prediction and the validation cross-check."""

import functools

import numpy as np
import pytest
import torch
from mlflow import MlflowClient
from torch.utils.data import DataLoader

from latent_trainer.evaluation.crosscheck import (
    compare,
    logged_validation,
    replicate_validation,
    replicate_with_draws,
)
from latent_trainer.evaluation.predict import final_ticks, predict_ticks
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.preprocess_events import _flatten_split
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

VOCAB = ["<PAD>", "<UNK>", "Marine", "SCV", "Zergling"]
DATA_CONFIG = {"slice_ticks": 1, "drop_tail_frac": 0.0, "max_events_per_slice": 8}
CPU = torch.device("cpu")
IDS = [f"pack/replay{i}.SC2Replay.json" for i in range(8)]


def _player(n_ticks: int, race: int, seed: int) -> PlayerEventStreams:
    rng = np.random.default_rng(seed)
    ticks = np.arange(n_ticks, dtype=np.int32)
    loops = np.sort(rng.integers(1, (n_ticks - 1) * 160, 20)).astype(np.int32)
    return PlayerEventStreams(
        stat_values=rng.gamma(2.0, 50.0, (n_ticks, N_STAT_CHANNELS)).astype(np.float32),
        stat_loops=np.maximum(ticks * 160, 1).astype(np.int32),
        stat_tick=ticks,
        evt_type=rng.integers(1, len(EVENT_TYPE_NAMES), 20).astype(np.int8),
        evt_unit_local=rng.integers(0, 3, 20).astype(np.int32),
        evt_loops=loops,
        evt_tick=np.minimum(-(-loops // 160), n_ticks - 1).astype(np.int32),
        race=race,
    )


def _split(n: int = 8) -> EventSplit:
    """Replay ``i`` has ``10 + i`` ticks per player."""
    samples = [
        ReplayEventSample(
            players=(
                _player(10 + i, i % 3, 2 * i),
                _player(10 + i, (i + 1) % 3, 2 * i + 1),
            ),
            local_vocab=["Marine", "SCV", "Zergling"],
            label=i % 2,
        )
        for i in range(n)
    ]
    return EventSplit(**_flatten_split(samples, VOCAB))


def _model(split: EventSplit) -> LitEventGuidedVAE:
    torch.manual_seed(0)
    model = LitEventGuidedVAE(
        channel_names=list(STAT_CHANNEL_NAMES),
        unit_vocab=VOCAB,
        event_type_names=list(EVENT_TYPE_NAMES),
        race_names=list(RACE_NAMES),
        d_model=32,
        n_heads=4,
        n_layers=2,
        latent_dim=8,
        supervised_dim=3,
        decoder_width=32,
        decoder_layers=2,
        dropout=0.0,
        kl_beta=0.5,
        data_config=DATA_CONFIG,
    )
    return model.fit_input_transform(split.stat_values).eval()


def _ticks(model, split, **kwargs):
    return predict_ticks(model, split, IDS, CPU, **kwargs)


def test_one_row_per_tick_in_split_order():
    """Every game appears once per tick, in split order, ending with its last tick."""
    split = _split()
    ticks = _ticks(_model(split), split, batch_size=3)
    per_game = ticks.groupby("replay_id", sort=False).size()
    assert per_game.index.tolist() == IDS
    assert per_game.tolist() == [10 + i for i in range(8)]
    assert (ticks["n_ticks"] == ticks["replay_id"].map(per_game)).all()
    final = final_ticks(ticks)
    assert final["replay_id"].tolist() == IDS
    assert final["label"].tolist() == [i % 2 for i in range(8)]
    assert (final["t_s"] == final["horizon_s"]).all()
    assert np.allclose(ticks["p_win"], 1 / (1 + np.exp(-ticks["logit"])))


def test_mu_predictions_are_deterministic_and_draws_are_seeded():
    """Mu logits ignore the seed; draws repeat per seed."""
    split = _split()
    model = _model(split)
    first = _ticks(model, split, n_samples=2, seed=1)
    again = _ticks(model, split, n_samples=2, seed=1)
    other = _ticks(model, split, n_samples=2, seed=2)
    assert np.array_equal(first["logit"], other["logit"])
    assert np.array_equal(first["logit_s0"], again["logit_s0"])
    assert not np.array_equal(first["logit_s0"], other["logit_s0"])


def test_replication_matches_the_models_own_validation_step(monkeypatch):
    """With z = mu, the tick table gives validation_step's exact numbers."""
    split = _split()
    model = _model(split)
    monkeypatch.setattr(model.model, "reparameterize", lambda mu, logvar: mu)

    model.on_validation_epoch_start()
    loader = DataLoader(
        EventSequenceDataset(split, slice_ticks=1, drop_tail_frac=0.0),
        batch_size=3,
        collate_fn=functools.partial(collate_event_sequences, max_events_per_slice=8),
    )
    with torch.no_grad():
        for index, batch in enumerate(loader):
            model.validation_step(batch, index)
    sums = model._val_sums
    n = float(sums["n"])

    replicated = replicate_validation(_ticks(model, split, batch_size=3), draw=None)
    assert replicated["cls_loss"] == pytest.approx(float(sums["cls"]) / n, rel=1e-5)
    assert replicated["acc"] == pytest.approx(float(sums["correct"]) / n * 100)


def test_logged_validation_reads_the_checkpoint_epoch(tmp_path):
    """The validation step of the checkpoint's epoch is read, not a training step."""
    client = MlflowClient(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    run_id = client.create_run(client.create_experiment("e")).info.run_id
    # Epoch 1: a training-only step (9), then its validation step (10).
    for step, epoch, acc in ((5, 0, 70.0), (9, 1, None), (10, 1, 80.0)):
        client.log_metric(run_id, "epoch", epoch, step=step)
        if acc is None:
            continue
        for key, value in (("val_acc", acc), ("val_cls_loss", 0.5)):
            client.log_metric(run_id, key, value, step=step)
    assert logged_validation(client, run_id, 1)["acc"] == 80.0
    with pytest.raises(LookupError):
        logged_validation(client, run_id, 2)


def test_compare_reports_the_gap_in_draw_spreads():
    """Logged values equal to the draw mean give z = 0."""
    split = _split()
    ticks = _ticks(_model(split), split, n_samples=3)
    replicated = replicate_with_draws(ticks, n_draws=3)
    logged = {k: v["sampled_mean"] for k, v in replicated.items()}
    table = compare(logged, replicated)
    assert set(table["metric"]) == {"acc", "cls_loss"}
    assert np.allclose(table["z"].fillna(0.0), 0.0)
