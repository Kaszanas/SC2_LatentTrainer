"""Path geometry: smoothness, focus, personalisation and the outcome link."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.paths.compare.geometry import (
    PathSetting,
    add_personalisation,
    feedback_focus,
    frozen_record,
    group_cosine,
    half_gain_position,
    holm,
    mean_turn_deg,
    one_sided_p,
    outcome_link,
    participation_ratio,
    path_metrics,
    read_hypotheses,
    resample_by_arc,
    scaled_tick_spread,
    top_share,
    tortuosity,
)

TICK_S = TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND


def test_a_straight_path_is_smooth():
    """A straight line has length ratio 1 and turns by 0 degrees."""
    path = np.linspace([0.0, 0.0, 0.0], [3.0, 4.0, 0.0], 20)
    assert tortuosity(path) == pytest.approx(1.0)
    assert mean_turn_deg(resample_by_arc(path)) == pytest.approx(0.0, abs=1e-6)


def test_a_zigzag_turns_by_its_angle():
    """Steps alternating (1, 1) and (1, -1) turn 90 degrees every time."""
    steps = [[0, 0]] + [[1, 1] if i % 2 else [1, -1] for i in range(8)]
    path = np.cumsum(steps, axis=0).astype(float)
    assert mean_turn_deg(path) == pytest.approx(90.0)
    assert tortuosity(path) == pytest.approx(np.sqrt(2))


def test_resampling_spaces_points_evenly_along_the_path():
    """Uneven steps along a line come back evenly spaced."""
    path = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [5.0, 0.0]])
    out = resample_by_arc(path, 6)
    assert np.allclose(np.diff(out[:, 0]), 1.0)


def test_half_gain_position_is_where_half_the_gain_arrives():
    """A linear rise along a straight path reaches half its gain halfway."""
    path = np.linspace([0.0, 0.0], [1.0, 0.0], 11)
    linear = np.linspace(0.2, 0.6, 11)
    assert half_gain_position(linear, path) == pytest.approx(0.5)
    early = np.array([0.2] + [0.6] * 10)
    assert half_gain_position(early, path) == pytest.approx(0.05)
    assert np.isnan(half_gain_position(np.full(11, 0.3), path))


def test_focus_counts_how_many_components_carry_the_move():
    """One component gives 1, an even spread over n gives n."""
    assert participation_ratio(np.eye(14)[3]) == pytest.approx(1.0)
    assert participation_ratio(np.ones(14)) == pytest.approx(14.0)
    assert top_share(np.array([5.0, -3.0, 2.0, 0.0])) == pytest.approx(1.0)
    assert top_share(np.ones(6)) == pytest.approx(0.5)
    assert np.isnan(participation_ratio(np.zeros(4)))


def test_group_cosine_measures_shared_directions():
    """The same direction for all gives 1; a lone member gets NaN."""
    same = np.tile([1.0, 2.0, 0.0], (4, 1))
    assert np.allclose(group_cosine(same, np.zeros(4)), 1.0)
    mixed = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    out = group_cosine(mixed, np.array(["a", "a", "b"]))
    assert out[:2] == pytest.approx([-1.0, -1.0]) and np.isnan(out[2])


def test_personalisation_compares_with_the_centroid_move():
    """cos_centroid is 1 for the centroid itself and -1 for the opposite move."""
    frame = pd.DataFrame(
        {
            "sample_idx": [0, 0, 1, 1],
            "method": ["linear_centroid", "neural_flow"] * 2,
            "anchor_s": [300.0] * 4,
            "race": [0] * 4,
            "opponent_race": [1] * 4,
        }
    )
    moves = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    out = add_personalisation(frame, moves)
    assert out["cos_centroid"].tolist() == pytest.approx([1.0, -1.0, 1.0, 1.0])
    assert out["cos_group"].notna().all()


def test_feedback_focus_counts_channels_and_times():
    """Two channels over three times."""
    names = ("t05:00_minerals", "t04:30_minerals", "next05:07_food_used")
    assert feedback_focus(names) == (2, 3)


def test_tick_spread_is_the_spread_at_each_tick():
    """Rows of one tick give its std; a sparse tick reuses the last good one."""
    values = torch.tensor([[0.0], [2.0], [1.0], [5.0], [9.0]])
    ticks = torch.tensor([0, 0, 1, 1, 2])
    out = scaled_tick_spread(values, ticks, lambda x: x, min_rows=2)
    assert out[:, 0] == pytest.approx([1.0, 2.0, 2.0])


def test_path_metrics_measure_the_decoded_change():
    """A time-independent decoder spreads the change evenly over the history."""
    anchor = 60 * TICK_S
    dim, channels = 4, 3

    def decoder(z, seconds, race):
        return np.repeat(z[:, None, :channels], len(seconds), axis=1)

    path = np.linspace(np.zeros(dim), [1.0, 0.0, 0.0, 0.0], 20)
    metrics, move = path_metrics(
        path,
        np.linspace(0.3, 0.5, 20),
        PathSetting(anchor_s=anchor, window_start_s=anchor - 15.5 * TICK_S, race=0),
        supervised_dim=3,
        latent_scale=np.ones(3),
        decoder=decoder,
        spread=np.ones((100, channels)),
        channels=np.arange(channels),
    )
    assert move == pytest.approx([1.0, 0.0, 0.0])
    assert metrics["stat_pr"] == pytest.approx(1.0)
    assert metrics["stat_top3"] == pytest.approx(1.0)
    assert metrics["stat_over1"] == 0
    # Ticks 45..60 of the 60 history ticks lie inside the window:
    assert metrics["window_share"] == pytest.approx(16 / 60)


def _outcome_data(rng, n=3000, effect_high=2.0):
    """Alignment raises wins only when the metric is high."""
    metric = rng.uniform(0, 1, n)
    align = rng.uniform(-1, 1, n)
    logit_p = rng.normal(0, 1, n)
    slope = np.where(metric > 0.5, effect_high, 0.0)
    won = rng.uniform(size=n) < 1 / (1 + np.exp(-(logit_p + slope * align)))
    return pd.DataFrame(
        {
            "game": np.arange(n),
            "won": won,
            "logit_p": logit_p,
            "align": align,
            "m": metric,
        }
    )


def test_outcome_link_finds_an_interaction():
    """Alignment that matters only for high metric values shows in both views."""
    rng = np.random.default_rng(0)
    link = outcome_link(_outcome_data(rng), "m", rng, n_boot=100)
    assert link is not None
    assert link.interaction["coef_low"] > 0
    low, high = link.thirds["coef"].iloc[0], link.thirds["coef"].iloc[2]
    assert high > low + 1
    assert one_sided_p(link.boot, +1) < 0.05
    assert one_sided_p(link.boot, -1) > 0.9


def test_outcome_link_skips_a_constant_metric():
    """A metric that never varies (straight paths) cannot be related."""
    rng = np.random.default_rng(1)
    data = _outcome_data(rng).assign(m=1.0)
    assert outcome_link(data, "m", rng, n_boot=10) is None


def test_holm_adjusts_in_order():
    """Holm multiplies by the remaining count and keeps the order monotone."""
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_hypotheses_must_be_well_formed(tmp_path):
    """A frozen hypothesis names a known metric, a method and a sign."""
    path = tmp_path / "h.json"
    good = {"method": "neural_flow", "metric": "stat_top3", "sign": "+"}
    path.write_text(json.dumps({"hypotheses": [good]}))
    assert read_hypotheses(path) == [
        {"method": "neural_flow", "metric": "stat_top3", "sign": 1}
    ]
    bad = {"method": "x", "metric": "nope", "sign": "+"}
    path.write_text(json.dumps({"hypotheses": [bad]}))
    with pytest.raises(ValueError, match="unknown metric"):
        read_hypotheses(path)
    path.write_text(json.dumps({"hypotheses": []}))
    with pytest.raises(ValueError, match="no hypotheses"):
        read_hypotheses(path)


def test_uncommitted_hypotheses_are_refused(tmp_path):
    """A file outside git (or changed since its commit) cannot be the frozen list."""
    path = tmp_path / "h.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="not committed"):
        frozen_record(path)
