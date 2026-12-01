"""Tests for the real-outcome advice test (V1)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from latent_trainer.evaluation.advice_outcome import (
    alignment,
    evaluate_source,
    fit_logistic,
    future_change,
    resample_games,
    shuffled_partner,
    winner_gap,
)
from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND


def _split(values: np.ndarray) -> SimpleNamespace:
    """One game, two players, ticks every TICK_INTERVAL_LOOPS, given values."""
    n = len(values)
    loops = torch.arange(1, n + 1) * TICK_INTERVAL_LOOPS
    both = np.concatenate([values, values * 10])
    return SimpleNamespace(
        stat_offsets=torch.tensor([0, n, 2 * n]),
        stat_loops=torch.cat([loops, loops]),
        stat_values=torch.as_tensor(both, dtype=torch.float32),
    )


def test_future_change_reads_only_after_the_anchor_tick():
    """Change = value at the window end minus value at the anchor's tick."""
    values = np.arange(40, dtype=float).reshape(20, 2) ** 2
    anchor_tick, ticks = 5, 4
    anchor_s = anchor_tick * TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND
    window_s = ticks * TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND
    got = future_change(
        _split(values),
        np.array([0]),
        np.array([0]),
        anchor_s,
        window_s,
        np.array([0, 1]),
    )[0]
    expected = values[anchor_tick + ticks - 1] - values[anchor_tick - 1]
    np.testing.assert_allclose(got, expected)
    # Earlier ticks and ticks after the window do not matter:
    changed = values.copy()
    changed[: anchor_tick - 1] = -99
    changed[anchor_tick + ticks :] = 99
    again = future_change(
        _split(changed),
        np.array([0]),
        np.array([0]),
        anchor_s,
        window_s,
        np.array([0, 1]),
    )[0]
    np.testing.assert_allclose(again, expected)
    second = future_change(
        _split(values), np.array([0]), np.array([1]), anchor_s, window_s, np.array([1])
    )
    np.testing.assert_allclose(second[0], expected[1:] * 10)


def test_alignment_of_a_perfect_follower_and_its_opposite():
    """Doing exactly the advice scores 1, the opposite -1, in any scale."""
    advice = np.array([2.0, -1.0, 0.5])
    scale = np.array([1.0, 10.0, 0.1])
    assert alignment(3 * advice, advice, scale) == pytest.approx(1.0)
    assert alignment(-advice, advice, scale) == pytest.approx(-1.0)
    with_nan = np.array([2.0, np.nan, 0.5])
    assert alignment(advice, with_nan, scale) == pytest.approx(1.0)
    assert np.isnan(alignment(np.zeros(3), advice, scale))


def test_winner_gap_abstains_on_small_groups():
    """Too few winners or losers gives no direction."""
    change = np.arange(30, dtype=float).reshape(15, 2)
    won = np.arange(15) < 12
    assert np.isnan(winner_gap(change, won, min_group=5)).all()
    gap = winner_gap(change, won, min_group=3)
    np.testing.assert_allclose(
        gap, np.median(change[won], 0) - np.median(change[~won], 0)
    )


def test_shuffled_partner_is_another_game_of_the_same_group():
    """Same time and matchup, never the same game; alone means no partner."""
    groups = np.array(["a", "a", "a", "a", "b"])
    games = np.array([1, 1, 2, 3, 4])
    partner = shuffled_partner(groups, games, np.random.default_rng(0))
    assert partner[4] == -1
    for i in range(4):
        assert groups[partner[i]] == groups[i]
        assert games[partner[i]] != games[i]


def test_resampling_keeps_both_players_of_a_game_together():
    """A drawn game brings every one of its rows."""
    games = np.array([7, 7, 8, 8, 9, 9])
    rows = resample_games(games, np.random.default_rng(1))
    counts = pd.Series(games[rows]).value_counts()
    assert (counts % 2 == 0).all()
    assert len(rows) == len(games)


def test_logistic_fit_recovers_known_coefficients():
    """Newton fit returns the simulated intercept and slopes."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 2))
    logits = 0.3 + 1.0 * x[:, 0] - 0.5 * x[:, 1]
    y = rng.random(20000) < 1 / (1 + np.exp(-logits))
    np.testing.assert_allclose(
        fit_logistic(x, y.astype(float)), [0.3, 1.0, -0.5], atol=0.06
    )


def _frame(effect: float, rng: np.random.Generator) -> pd.DataFrame:
    """Two players per game; winning depends on logit_p and own alignment."""
    n_games = 600
    logit_p = rng.normal(size=n_games)
    align0, align1 = rng.uniform(-1, 1, (2, n_games))
    p0 = 1 / (1 + np.exp(-(logit_p + effect * (align0 - align1))))
    p0_won = rng.random(n_games) < p0
    frame = pd.DataFrame(
        {
            "game": np.repeat(np.arange(n_games), 2),
            "won": np.stack([p0_won, ~p0_won], 1).ravel(),
            "logit_p": np.stack([logit_p, -logit_p], 1).ravel(),
            "align": np.stack([align0, align1], 1).ravel(),
        }
    )
    frame["null"] = rng.permutation(frame["align"].to_numpy())
    return frame


def test_evaluate_source_finds_a_real_effect_and_not_a_null_one():
    """Alignment that drives winning beats its shuffle; pure noise does not."""
    rng = np.random.default_rng(3)
    real = evaluate_source(_frame(2.0, rng), "align", "null", rng, n_boot=100)
    assert real["coef_low"] > 0 and real["coef_minus_shuffled_low"] > 0
    assert real["delta_auc"] > 0
    noise = evaluate_source(_frame(0.0, rng), "align", "null", rng, n_boot=100)
    assert noise["coef_low"] < 0 < noise["coef_high"]
