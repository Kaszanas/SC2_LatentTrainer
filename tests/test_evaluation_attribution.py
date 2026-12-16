"""Tests for the attribution primitives of the event model."""

import numpy as np
import pytest
import torch

from latent_trainer.evaluation.attribution import (
    AttentionRecorder,
    attention_rollout,
    channel_occluded,
    drop_slices,
    event_attention,
    integrated_gradients,
    minute_baseline,
    outcome_logits,
    player_sign,
    remove_unit_events,
    slice_minutes,
    slice_rollout,
    winner_index,
)
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.preprocess_events import _flatten_split
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

VOCAB = ["<PAD>", "<UNK>", "Marine", "SCV", "Zergling"]
TICK = 160  # loops between PlayerStats ticks


def _player(n_ticks: int, race: int, seed: int) -> PlayerEventStreams:
    rng = np.random.default_rng(seed)
    ticks = np.arange(n_ticks, dtype=np.int32)
    loops = np.sort(rng.integers(1, (n_ticks - 1) * TICK, 40)).astype(np.int32)
    return PlayerEventStreams(
        stat_values=rng.gamma(2.0, 50.0, (n_ticks, N_STAT_CHANNELS)).astype(np.float32),
        stat_loops=np.maximum(ticks * TICK, 1).astype(np.int32),
        stat_tick=ticks,
        evt_type=rng.integers(1, len(EVENT_TYPE_NAMES), 40).astype(np.int8),
        evt_unit_local=rng.integers(0, 3, 40).astype(np.int32),
        evt_loops=loops,
        evt_tick=np.minimum(-(-loops // TICK), n_ticks - 1).astype(np.int32),
        race=race,
    )


def _split(n: int = 4) -> EventSplit:
    """Replay ``i`` lasts ``20 + 3 * i`` ticks (2.4 to 3.4 game minutes)."""
    samples = [
        ReplayEventSample(
            players=(
                _player(20 + 3 * i, i % 3, 2 * i),
                _player(20 + 3 * i, (i + 1) % 3, 2 * i + 1),
            ),
            local_vocab=["Marine", "SCV", "Zergling"],
            label=i % 2,
        )
        for i in range(n)
    ]
    return EventSplit(**_flatten_split(samples, VOCAB))


def _vae(split: EventSplit):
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
    )
    return model.fit_input_transform(split.stat_values).eval().model


def _dataset(split: EventSplit, crop_s: float | None = None) -> EventSequenceDataset:
    return EventSequenceDataset(split, drop_tail_frac=0.0, crop=crop_s)


def _collate(samples: list[dict]) -> dict:
    return collate_event_sequences(samples, max_events_per_slice=8)


def _batch(split: EventSplit) -> dict:
    dataset = _dataset(split)
    return _collate([dataset[i] for i in range(len(dataset))])


def _recorded(vae, batch) -> AttentionRecorder:
    with AttentionRecorder(vae) as recorder, torch.enable_grad():
        outcome_logits(vae, batch)
    return recorder


def test_signs_and_winners():
    """Player 0 keeps the logit's sign; label 1 means player 0 won."""
    assert player_sign(torch.tensor([0, 1])).tolist() == [1, -1]
    assert winner_index(torch.tensor([1, 0])).tolist() == [0, 1]


def test_dropping_nothing_changes_nothing():
    """An all-False drop mask gives the same logits as the batch itself."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    nothing = torch.zeros_like(batch["slice_mask"])
    assert torch.equal(
        outcome_logits(vae, batch), outcome_logits(vae, drop_slices(batch, nothing))
    )


def test_dropping_the_tail_equals_cropping_the_game():
    """Hiding every slice after a loop matches serving the game cut at that loop."""
    split = _split(1)
    vae, batch = _vae(split), _batch(split)
    cutoff_loop = 12 * TICK
    after = (batch["slice_loops"] > cutoff_loop) & batch["slice_mask"]
    dropped = outcome_logits(vae, drop_slices(batch, after))

    cropped_set = _dataset(split, crop_s=cutoff_loop / GAME_LOOPS_PER_SECOND)
    cropped = outcome_logits(vae, _collate([cropped_set[0]]))
    assert torch.allclose(dropped, cropped, atol=1e-5)


def test_slice_minutes_follow_game_time():
    """Each slice's minute is the floor of its end time in minutes."""
    batch = _batch(_split(1))
    seconds = batch["slice_loops"].float() / GAME_LOOPS_PER_SECOND
    assert torch.equal(slice_minutes(batch), (seconds // 60).long())


def test_channel_occlusion_only_touches_its_channel_and_player():
    """The hook zeroes one scaled channel for one player and is removed after."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    with channel_occluded(vae, channel=2, player=1):
        occluded = vae.transform(batch["stat_values"])
    plain = vae.transform(batch["stat_values"])
    assert torch.all(occluded[:, 1, :, 2] == 0)
    assert not torch.all(plain[:, 1, :, 2] == 0)  # the hook was removed
    assert torch.equal(occluded[:, 0], plain[:, 0])
    assert torch.equal(occluded[:, 1, :, 3], plain[:, 1, :, 3])


def test_remove_unit_events_edits_one_stream():
    """Only the chosen unit's events leave only the chosen player's stream."""
    sample = _dataset(_split())[0]
    unit = int(sample["players"][1]["evt_unit"][0])
    edited, removed = remove_unit_events(sample, unit, player=1)
    before = sample["players"][1]["evt_unit"]
    assert removed == int((before == unit).sum()) > 0
    assert not (edited["players"][1]["evt_unit"] == unit).any()
    assert edited["players"][0] is sample["players"][0]
    assert len(edited["players"][1]["evt_loops"]) == len(before) - removed


def test_remove_unit_events_can_keep_other_event_types():
    """With event types given, only those events of the unit are removed."""
    sample = _dataset(_split())[0]
    stream = sample["players"][0]
    unit = int(stream["evt_unit"][0])
    died = torch.tensor([EVENT_TYPE_NAMES.index("UnitDied")])
    edited, removed = remove_unit_events(sample, unit, player=0, event_types=died)
    is_death = (stream["evt_unit"] == unit) & torch.isin(
        stream["evt_type"].long(), died
    )
    assert removed == int(is_death.sum())
    left = edited["players"][0]
    left_deaths = (left["evt_unit"] == unit) & torch.isin(left["evt_type"].long(), died)
    assert not left_deaths.any()
    assert len(left["evt_unit"]) == len(stream["evt_unit"]) - removed


def test_minute_baseline_is_the_mean_scaled_stat_per_minute():
    """Each minute's baseline is the mean of that minute's scaled rows."""
    split = _split()
    vae = _vae(split)
    baseline = minute_baseline(vae, split.stat_values, split.stat_loops)
    minutes = (split.stat_loops.float() / GAME_LOOPS_PER_SECOND // 60).long()
    scaled = vae.transform(split.stat_values)
    assert baseline.shape == (int(minutes.max()) + 1, vae.transform.n_out)
    assert torch.allclose(baseline[1], scaled[minutes == 1].mean(0), atol=1e-5)


def test_integrated_gradients_are_complete_from_a_minute_baseline():
    """Completeness also holds with the time-matched baseline."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    baseline = minute_baseline(vae, split.stat_values, split.stat_loops)
    sign = player_sign(winner_index(batch["label"]))
    attribution, gap = integrated_gradients(vae, batch, sign, 64, baseline)
    total = attribution.sum(dim=(1, 2, 3))
    assert torch.allclose(total, gap, rtol=0.01, atol=1e-3)


def test_integrated_gradients_are_complete():
    """Attributions sum to the logit minus the all-mean baseline's logit."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    sign = player_sign(winner_index(batch["label"]))
    attribution, gap = integrated_gradients(vae, batch, sign, steps=64)
    total = attribution.sum(dim=(1, 2, 3))
    assert torch.allclose(total, gap, rtol=0.01, atol=1e-3)
    assert torch.all(attribution[~batch["stat_mask"]] == 0)


def test_attention_is_recorded_and_normalised():
    """Both levels are captured once per pass and each row sums to one."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    recorder = _recorded(vae, batch)
    assert len(recorder.slice_weights) == 1
    assert len(recorder.layer_weights) == len(vae.encoder.layers)
    level1 = recorder.slice_weights[0]
    assert level1.shape[0] == len(batch["slice_valid_index"])
    sums = level1.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums))


def test_event_attention_maps_weights_to_real_events():
    """Every attended event is a real event with a weight in [0, 1]."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    events = event_attention(_recorded(vae, batch).slice_weights[0], batch)
    assert (events["unit"] > 0).all()  # never <PAD>
    assert len(events["weight"]) == int(batch["evt_group_mask"].sum())
    assert (events["weight"] >= 0).all() and (events["weight"] <= 1).all()


def test_rollout_matches_a_hand_computed_case():
    """One layer: rollout is the row-normalised 0.5 * W + 0.5 * I."""
    weights = torch.tensor([[[0.5, 0.5], [0.0, 1.0]]])
    expected = torch.tensor([[[0.75, 0.25], [0.0, 1.0]]])
    assert torch.allclose(attention_rollout([weights]), expected)
    assert torch.allclose(attention_rollout([weights, weights]), expected @ expected)


def test_slice_rollout_sums_to_one_over_real_slices():
    """Each stream's rollout weights over its real slices sum to one."""
    split = _split()
    vae, batch = _vae(split), _batch(split)
    weights = slice_rollout(_recorded(vae, batch).layer_weights, batch)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(weights.shape[:2]))
    assert torch.all(weights[~batch["slice_mask"]] == 0)


@pytest.mark.parametrize("player", [0, 1])
def test_dropping_a_player_minute_leaves_the_other_stream(player):
    """Hiding one player's minute does not clear the other player's slices."""
    batch = _batch(_split())
    drop = torch.zeros_like(batch["slice_mask"])
    drop[:, player] = slice_minutes(batch)[:, player] == 1
    dropped = drop_slices(batch, drop)
    other = 1 - player
    assert torch.equal(dropped["slice_mask"][:, other], batch["slice_mask"][:, other])
