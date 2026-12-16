"""Tests for the moments found on win-probability curves."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from latent_trainer.evaluation.moments import (
    MomentRule,
    fight_null,
    find_moments,
    kept_steps,
    plot_moments,
    seed_agreement,
    turning_points,
)

TICK_S = 160 / 22.4


def _curve(
    p0: list[float],
    driver: int = 0,
    game: int = 0,
    seed: int = 45,
    label: int = 0,
    fight_at: int | None = None,
) -> pd.DataFrame:
    """One saved curve whose every change comes from ``driver``'s stream."""
    p = np.asarray(p0, dtype=np.float64)
    logit = np.log(p / (1 - p))
    before = np.r_[logit[0], logit[:-1]]
    n = len(p)
    lost = np.zeros(n)
    if fight_at is not None:
        lost[fight_at] = 1000.0
    t_s = np.arange(n) * TICK_S
    return pd.DataFrame(
        {
            "replay_id": f"r{game}",
            "game": game,
            "label": label,
            "step": np.arange(n),
            "loop": np.arange(n) * 160,
            "t_s": t_s,
            "logit_both": logit,
            "logit_p0_only": logit if driver == 0 else before,
            "logit_p1_only": logit if driver == 1 else before,
            "lost_army_p0": lost,
            "events_p0": 1,
            "deaths_p0": (lost > 0).astype(int),
            "lost_army_p1": 0.0,
            "events_p1": 1,
            "deaths_p1": 0,
            "horizon_s": t_s[-1] / 0.9,
            "full_horizon_s": t_s[-1],
            "seed": seed,
        }
    )


RULE = MomentRule(delta=0.10, tolerance=0.05)


def test_a_step_drop_is_one_jump_anchored_just_before_it():
    """Player 0's sudden fall is one jump moment, anchored before the step."""
    curves = _curve([0.7] * 15 + [0.3] * 15, driver=0, fight_at=15)
    moments = find_moments(curves, 1.0, RULE)
    assert len(moments) == 1
    moment = moments.iloc[0]
    assert moment["player"] == 0 and moment["kind"] == "jump"
    assert 11 <= moment["anchor_step"] < 15 <= moment["end_step"]
    assert moment["p_start"] == pytest.approx(0.7, abs=1e-6)
    assert moment["p_end"] == pytest.approx(0.3, abs=1e-6)
    assert moment["cause"] == "own" and moment["fight"]
    # Label 0 means player 1 won, so player 0 lost the game:
    assert not moment["won"]


def test_a_slow_creep_before_a_swing_is_left_out_of_the_window():
    """The window is the sharp swing, not the creep that led into it."""
    p0 = list(np.linspace(0.70, 0.63, 30)) + [0.63] * 2 + [0.30] * 15
    moment = find_moments(_curve(p0), 1.0, RULE).iloc[0]
    assert moment["anchor_step"] >= 27
    assert moment["kind"] == "jump"
    # The change is measured over the whole segment (smoothed edge at tick 0):
    assert moment["p_start"] == pytest.approx(0.70, abs=0.005)


def test_two_swings_with_a_small_pause_are_two_moments():
    """A pause too small to be a turning point still leaves two moments."""
    # The second drop carries more than 60% of the whole slide, the first 0.2:
    p0 = [0.8] * 10 + [0.6] * 15 + [0.62] * 3 + [0.25] * 15
    moments = find_moments(_curve(p0), 1.0, RULE)
    assert len(moments) == 2
    assert (moments["player"] == 0).all()
    assert moments["start_s"].is_monotonic_increasing
    assert moments.iloc[0]["end_step"] <= moments.iloc[1]["anchor_step"]


def test_fight_null_matches_window_lengths():
    """Random windows of a moment's length hit a fight as often as expected."""
    curves = _curve([0.7] * 15 + [0.3] * 15, fight_at=15)
    steps = kept_steps(curves, 1.0)
    moments = find_moments(curves, 1.0, RULE)
    null = fight_null(steps, moments, draws=2000)
    # One fight tick widened to 3 ticks, windows of 3 ticks, 27 start places:
    assert 0.0 < null < 1.0


def test_cause_follows_the_stream_that_moved():
    """The same fall driven by the opponent's stream is the opponent's doing."""
    moments = find_moments(_curve([0.7] * 15 + [0.3] * 15, driver=1), 1.0, RULE)
    assert moments.iloc[0]["cause"] == "opponent"


def test_a_slow_slide_is_one_drift_and_a_rise_is_the_other_players_fall():
    """A long decline is a drift; a rise is credited to player 1 in their frame."""
    slide = [0.8] * 5 + list(np.linspace(0.8, 0.3, 40)) + [0.3] * 5
    drift = find_moments(_curve(slide), 1.0, RULE)
    assert len(drift) == 1 and drift.iloc[0]["kind"] == "drift"
    rise = find_moments(_curve(slide[::-1], driver=1), 1.0, RULE)
    assert len(rise) == 1
    moment = rise.iloc[0]
    assert moment["player"] == 1 and moment["cause"] == "own"
    # Player 0 rises 0.3 -> 0.8, so player 1 falls 0.7 -> 0.2:
    assert moment["p_start"] == pytest.approx(0.7, abs=1e-6)
    assert moment["p_end"] == pytest.approx(0.2, abs=1e-6)


def test_noise_below_the_tolerance_makes_no_moment():
    """Wobble within the quiet-tick noise is not a turn."""
    rng = np.random.default_rng(0)
    p0 = 0.5 + rng.uniform(-0.02, 0.02, 80)
    assert find_moments(_curve(list(p0)), 1.0, RULE).empty
    assert turning_points(np.full(10, 0.5), 0.05) == [0, 9]


def test_credit_adds_up_to_the_raw_change_in_the_window():
    """Own plus opponent change equals the curve's change over the window."""
    rng = np.random.default_rng(1)
    p0 = np.r_[np.full(10, 0.75), np.linspace(0.75, 0.25, 12), np.full(10, 0.25)]
    curves = _curve(list(p0))
    # Mix the drivers so both players carry part of every step:
    logit = curves["logit_both"].to_numpy()
    before = np.r_[logit[0], logit[:-1]]
    mix = rng.uniform(0.2, 0.8, len(logit))
    curves["logit_p0_only"] = before + mix * (logit - before)
    curves["logit_p1_only"] = before + (1 - mix) * (logit - before)
    moment = find_moments(curves, 1.0, RULE).iloc[0]
    assert moment["player"] == 0
    assert 0.0 < moment["own_fraction"] < 1.0
    assert moment["own_change"] + moment["opponent_change"] == pytest.approx(
        moment["raw_change"]
    )
    steps = kept_steps(curves, 1.0)
    inside = (steps["step"] > moment["anchor_step"]) & (
        steps["step"] <= moment["end_step"]
    )
    assert moment["raw_change"] == pytest.approx(steps.loc[inside, "delta"].sum())


def test_seed_agreement_counts_overlapping_windows_per_seed():
    """Overlapping windows of other seeds count once per seed; others not."""
    moments = pd.DataFrame(
        {
            "seed": [1, 2, 2, 3, 4],
            "game": [0, 0, 0, 0, 0],
            "player": [0, 0, 0, 0, 1],
            "start_s": [100.0, 120.0, 130.0, 500.0, 100.0],
            "end_s": [150.0, 140.0, 160.0, 550.0, 150.0],
        }
    )
    np.testing.assert_array_equal(seed_agreement(moments), [2, 2, 2, 1, 1])


def test_stable_moments_and_figure():
    """A drop every seed finds is stable; the example figure draws."""
    p0 = [0.7] * 15 + [0.3] * 15
    curves = pd.concat([_curve(p0, seed=s) for s in (42, 43, 44, 45, 46)])
    moments = find_moments(curves, 1.0, RULE)
    assert len(moments) == 5 and moments["stable"].all()
    assert (moments["n_seeds"] == 5).all()
    steps = kept_steps(curves[curves["seed"] == 45], 1.0)
    plot_moments(steps, moments, {"clear": [0]}, 45, RULE.window)
