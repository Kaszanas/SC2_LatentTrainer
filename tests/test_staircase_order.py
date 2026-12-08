"""Tests for the staircase first-step check (evaluation/staircase_order.py)."""

import numpy as np
import pandas as pd
import pytest
import torch

from latent_trainer.evaluation.staircase_order import (
    VERSIONS,
    one_dim_points,
    score_method,
    step_advice,
    step_order,
    verdict,
    version_ranks,
)
from latent_trainer.paths.strategies.coordinate import path_staircase

WEIGHTS = torch.tensor([3.0, -1.0, 0.5, 0.0])


def _score(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(z @ WEIGHTS.to(z.device))


def test_step_order_reads_the_greedy_order_of_a_staircase():
    """The order read from a path is the order the staircase fixed the dims."""
    # Logit gain of each full move: dim 0 +0.9, dim 1 +2.0, dim 2 +0.5
    path = path_staircase(
        np.zeros(4), np.array([0.3, -2.0, 1.0, 0.0]), score_fn=_score, steps_per_dim=4
    )
    assert step_order(path).tolist() == [1, 0, 2]


def test_step_order_ignores_rounding_at_the_corners():
    """A tiny second change at a corner does not count as a move."""
    path = path_staircase(
        np.zeros(4), np.array([0.3, -2.0, 1.0, 0.0]), score_fn=_score, steps_per_dim=4
    )
    path[5, 1] += 1e-12  # dim 1 finished at row 4; row 5 starts dim 0
    assert step_order(path).tolist() == [1, 0, 2]


def test_one_dim_points_move_only_their_dim():
    """Each point is the start with one dim set to the endpoint's value."""
    start, end = np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0])
    points = one_dim_points(start, end, np.array([2, 0]))
    np.testing.assert_array_equal(points, [[0, 0, 3, 0], [1, 0, 0, 0]])


def test_step_advice_of_a_linear_decoder():
    """With a linear decoder each step is its dim's column times its move."""
    rng = np.random.default_rng(0)
    w = rng.normal(size=(4, 3))
    start, end = rng.normal(size=4), rng.normal(size=4)
    order = np.array([3, 1, 0, 2])
    steps, full = step_advice(lambda z: z @ w, start, end, order)
    for rank, dim in enumerate(order):
        np.testing.assert_allclose(steps[rank], w[dim] * (end - start)[dim])
    np.testing.assert_allclose(full, (end - start) @ w)
    np.testing.assert_allclose(steps.sum(axis=0), full)


def test_version_ranks():
    """Random is never the first step; largest is the biggest move."""
    start, end = np.zeros(4), np.array([0.1, -3.0, 0.5, 0.0])
    order = np.array([2, 0, 1])
    rng = np.random.default_rng(1)
    for _ in range(50):
        ranks = version_ranks(order, start, end, rng)
        assert 1 <= ranks["random"] <= 2
    assert ranks["first"] == 0 and ranks["last"] == 2
    assert order[ranks["largest"]] == 1
    one = version_ranks(np.array([1]), start, end, rng)
    assert one == {"first": 0, "last": -1, "random": -1, "largest": 0}


def _frame(driver: str, seed: int = 0, n_games: int = 800) -> pd.DataFrame:
    """Two rows per game; the outcome follows one alignment column."""
    rng = np.random.default_rng(seed)
    n = 2 * n_games
    frame = pd.DataFrame(
        {"game": np.repeat(np.arange(n_games), 2), "logit_p": rng.normal(size=n)}
    )
    for version in (*VERSIONS, "A"):
        frame[f"align_{version}"] = rng.uniform(-1, 1, n)
        frame[f"null_{version}"] = rng.uniform(-1, 1, n)
    logit = frame["logit_p"] + 4.0 * frame[f"align_{driver}"]
    frame["won"] = rng.random(n) < 1 / (1 + np.exp(-logit))
    frame["align_rank1"] = frame["align_first"]
    frame["align_rank2"] = rng.uniform(-1, 1, n)
    return frame


def test_a_first_step_that_drives_the_outcome_passes():
    """Synthetic: the outcome follows the first step only."""
    summary, compare, by_rank = score_method(
        _frame("first"), max_rank=2, rng=np.random.default_rng(0), n_boot=60
    )
    assert {row["version"] for row in summary} == {*VERSIONS, "A"}
    assert [row["rank"] for row in by_rank] == [1, 2]
    assert by_rank[0]["coef"] > by_rank[1]["coef"]
    assert verdict(pd.DataFrame(compare))["passes"]


def test_a_random_step_that_drives_the_outcome_fails():
    """Synthetic: the outcome follows the random step, so first does not beat it."""
    _, compare, _ = score_method(
        _frame("random"), max_rank=1, rng=np.random.default_rng(0), n_boot=60
    )
    result = verdict(pd.DataFrame(compare))
    assert not result["beats_random"] and not result["passes"]


def test_read_hypotheses_checks_the_entries(tmp_path):
    """Entries need known versions and a sign; signs become +1/-1."""
    from latent_trainer.evaluation.staircase_order import read_hypotheses

    good = tmp_path / "good.json"
    good.write_text(
        '{"hypotheses": [{"method": "staircase_neural_flow", "first": "first", '
        '"second": "last", "window_s": 120, "sign": "+"}]}'
    )
    assert read_hypotheses(good)[0]["sign"] == 1
    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"hypotheses": [{"method": "m", "first": "first", "second": "middle", '
        '"window_s": 120, "sign": "+"}]}'
    )
    with pytest.raises(ValueError):
        read_hypotheses(bad)


def test_confirm_finds_a_true_effect_and_not_a_reversed_one():
    """One-sided: the stated sign of a real effect is confirmed, the opposite not."""
    from latent_trainer.evaluation.staircase_order import confirm

    frames = _frame("first").assign(method="s", window_s=120.0)
    hypotheses = [
        {"method": "s", "first": "first", "second": "last", "window_s": 120.0}
        | {"sign": sign}
        for sign in (1, -1)
    ]
    table = confirm(frames, hypotheses, np.random.default_rng(0), n_boot=60)
    assert table["confirmed"].tolist() == [True, False]
    assert (table["p_holm"] >= table["p"]).all()
