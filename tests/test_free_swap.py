"""Tests for the free-dim swap diagnostic (evaluation/free_swap.py)."""

import numpy as np
import pandas as pd

from latent_trainer.evaluation.free_swap import (
    advice_parts,
    compare_advice,
    describe,
    nearest_free,
    side_bank,
    swap_free,
)
from latent_trainer.paths.latents import TickLatents
from latent_trainer.paths.neighbours import StateCache

SUP = 2


def test_identical_advice_compares_as_the_same():
    """Same vector: cosine 1, size 1, same top channel; NaN channels skipped."""
    advice = np.array([1.0, -3.0, 2.0, 5.0])
    scale = np.array([1.0, 1.0, 1.0, np.nan])
    out = compare_advice(advice, advice, scale)
    assert np.isclose(out["cosine"], 1.0) and np.isclose(out["size_ratio"], 1.0)
    assert out["top1_same"] == 1.0
    assert np.isnan(compare_advice(np.zeros(4), advice, scale)["cosine"])


def test_linear_decoder_gives_the_expected_cosine():
    """Advice through a linear decoder: the swap changes it by W times the gap."""
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(6, 5))
    start, end = rng.normal(size=5), rng.normal(size=5)
    free = rng.normal(size=5 - SUP)
    swapped = swap_free(end, free, SUP)
    np.testing.assert_array_equal(swapped[:SUP], end[:SUP])
    np.testing.assert_array_equal(swapped[SUP:], free)
    original, moved = weights @ (end - start), weights @ (swapped - start)
    scale = np.full(6, 2.0)
    expected = original @ moved / (np.linalg.norm(original) * np.linalg.norm(moved))
    out = compare_advice(original, moved, scale)
    assert np.isclose(out["cosine"], expected)
    assert np.isclose(
        out["size_ratio"], np.linalg.norm(moved) / np.linalg.norm(original)
    )


def test_advice_parts_split_outcome_from_neighbours():
    """Equal winners and losers: no outcome part, the shift is the neighbours'."""
    original = np.array([1.0, 0.0])
    same = np.array([1.0, 1.0])
    parts = advice_parts(original, same, same, np.ones(2))
    assert parts["outcome_part"] == 0.0 and np.isclose(parts["neighbour_part"], 1.0)
    parts = advice_parts(
        original, np.array([1.0, 0.5]), np.array([1.0, -0.5]), np.ones(2)
    )
    assert np.isclose(parts["outcome_part"], 1.0) and parts["neighbour_part"] == 0.0


def test_nearest_free_averages_the_k_nearest():
    """Neighbours by supervised dims only; their free dims are averaged."""
    supervised = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [0.0, 0.2]])
    free = np.array([[1.0], [3.0], [100.0], [5.0]])
    np.testing.assert_allclose(nearest_free(supervised, free, np.zeros(2), 2), [2.0])
    np.testing.assert_allclose(nearest_free(supervised, free, np.zeros(2), 3), [3.0])
    assert np.isnan(nearest_free(supervised[:0], free[:0], np.zeros(2), 3)).all()


def _latents() -> TickLatents:
    """Four games at one tick; free dim 0 holds the game index, dim 1 the side."""
    races = [("Terr", "Zerg"), ("Zerg", "Terr"), ("Terr", "Prot"), ("Terr", "Zerg")]
    labels = [1, 1, 0, 0]
    mu = np.zeros((4, 2, SUP + 2), dtype=np.float32)
    for game in range(4):
        for side in (0, 1):
            mu[game, side, SUP:] = [game, side]
    meta = pd.DataFrame(
        {
            "game": range(4),
            "label": labels,
            "tick": 0,
            "loop": 0,
            "t_s": 0.0,
            "horizon_loop": 10_000,
            "race_0": [r[0] for r in races],
            "race_1": [r[1] for r in races],
        }
    )
    return TickLatents(mu=mu, meta=meta, supervised_dim=SUP)


def test_side_bank_keeps_the_matchup_and_the_right_winners():
    """Terran vs Zerg players from either side, split by who won."""
    latents = _latents()
    bank = side_bank(latents, StateCache(latents), 10.0, "Terr", "Zerg")
    # (game, side) of the Terran-vs-Zerg players, by outcome (label 1 = index 0 won):
    won = {tuple(row) for row in bank.free[True]}
    lost = {tuple(row) for row in bank.free[False]}
    assert won == {(0.0, 0.0)}
    assert lost == {(1.0, 1.0), (3.0, 0.0)}
    assert bank.supervised[True].shape == (1, SUP)


def test_describe_reports_medians_shares_and_intervals():
    """Medians for measures, means for top-1 shares; the point lies in its interval."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "game": np.repeat(np.arange(100), 2),
            "cosine_a_b": rng.uniform(size=200),
            "top1_same_a_b": rng.integers(0, 2, 200).astype(float),
        }
    )
    table = describe(frame, ["cosine_a_b", "top1_same_a_b"], rng, 200).set_index(
        "measure"
    )
    assert np.isclose(table.at["cosine_a_b", "value"], frame["cosine_a_b"].median())
    assert np.isclose(table.at["top1_same_a_b", "value"], frame["top1_same_a_b"].mean())
    assert (table["low"] <= table["value"]).all() and (
        table["value"] <= table["high"]
    ).all()
