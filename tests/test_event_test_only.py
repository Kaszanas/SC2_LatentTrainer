"""Tests for the test-only (out-of-distribution) events cache."""

from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import torch

from latent_trainer.features.data_utils import load_event_cache
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    TICK_INTERVAL_LOOPS,
    UNK_UNIT_TOKEN,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.preprocess_events import (
    TEST_ONLY_SPLITS,
    build_test_only_cache,
    sample_indices,
    shard_bounds,
)

VOCAB = ["<PAD>", UNK_UNIT_TOKEN, "Marine", "Probe"]


def _player(units: list[int]) -> PlayerEventStreams:
    """Return a three-tick stream with one event per local unit id."""
    ticks = np.arange(3, dtype=np.int32)
    n = len(units)
    return PlayerEventStreams(
        stat_values=np.ones((3, N_STAT_CHANNELS), dtype=np.float32),
        stat_loops=ticks * TICK_INTERVAL_LOOPS,
        stat_tick=ticks,
        evt_type=np.ones(n, dtype=np.int8),
        evt_unit_local=np.asarray(units, dtype=np.int32),
        evt_loops=np.zeros(n, dtype=np.int32),
        evt_tick=np.zeros(n, dtype=np.int32),
        race=0,
    )


def _samples() -> list[ReplayEventSample]:
    """Two replays; local vocabularies in a different order, one unseen unit."""
    return [
        ReplayEventSample(
            players=(_player([0, 1]), _player([1])),
            local_vocab=["Probe", "Marine"],
            label=1,
        ),
        ReplayEventSample(
            players=(_player([0]), _player([0, 0])),
            local_vocab=["NewPatchUnit"],
            label=0,
        ),
    ]


def _reference(**changes) -> dict:
    """Return a reference cache's metadata."""
    reference = {
        "unit_vocab": VOCAB,
        "stat_channel_names": list(STAT_CHANNEL_NAMES),
        "event_type_names": list(EVENT_TYPE_NAMES),
        "race_names": list(RACE_NAMES),
        "tick_interval_loops": TICK_INTERVAL_LOOPS,
        "train_ids": ["pro/a"],
        "val_ids": ["pro/b"],
        "test_ids": ["pro/c"],
    }
    return reference | changes


def test_units_use_the_reference_ids_and_unseen_names_become_unk(tmp_path):
    """Same name, same id as in training; unknown names map to <UNK>."""
    spec, unseen = build_test_only_cache(_samples(), ["gg/1", "gg/2"], _reference())
    expected = [
        VOCAB.index("Probe"),
        VOCAB.index("Marine"),
        VOCAB.index("Marine"),
        *[VOCAB.index(UNK_UNIT_TOKEN)] * 3,
    ]
    assert spec.test_evt_unit.tolist() == expected
    assert unseen == Counter({"NewPatchUnit": 3})
    assert spec.unit_vocab == VOCAB and spec.splits_sha256 == TEST_ONLY_SPLITS
    path = tmp_path / "ood.pt"
    torch.save(asdict(spec), path)
    bundle = load_event_cache(path)
    assert len(bundle.test.labels) == 2
    assert len(bundle.train.labels) == 0 and len(bundle.val.labels) == 0
    assert bundle.split_ids["test"] == ["gg/1", "gg/2"]


@pytest.mark.parametrize(
    "reference, ids",
    [
        (_reference(stat_channel_names=["x"]), ["gg/1", "gg/2"]),
        (_reference(tick_interval_loops=1), ["gg/1", "gg/2"]),
        (_reference(), ["gg/1", "pro/b"]),
        (_reference(), ["gg/1", "gg/1"]),
    ],
)
def test_mismatched_reference_or_shared_replays_are_refused(reference, ids):
    """Other channels or ticks, replays seen in training, repeated ids: error."""
    with pytest.raises(ValueError):
        build_test_only_cache(_samples(), ids, reference)


def test_sampling_is_seeded_sorted_and_without_repeats():
    """Same seed, same draw; sorted, unique, inside the file; 0 takes all."""
    first = sample_indices(1000, 100, seed=7)
    assert np.array_equal(first, sample_indices(1000, 100, seed=7))
    assert len(np.unique(first)) == 100 and np.all(np.diff(first) > 0)
    assert first.min() >= 0 and first.max() < 1000
    assert not np.array_equal(first, sample_indices(1000, 100, seed=8))
    assert np.array_equal(sample_indices(5, 0, seed=7), np.arange(5))
    assert np.array_equal(sample_indices(5, 9, seed=7), np.arange(5))


def test_shards_cover_every_item_once():
    """Consecutive shards of the given size, the last one shorter."""
    assert shard_bounds(25, 10) == [(0, 10), (10, 20), (20, 25)]
    assert shard_bounds(25, 0) == [(0, 25)]
    assert shard_bounds(8, 10) == [(0, 8)]
