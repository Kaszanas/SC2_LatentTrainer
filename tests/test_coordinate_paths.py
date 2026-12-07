"""Tests for the axis-by-axis paths (staircase, coordinate ascent, thinning)."""

import numpy as np
import torch

from latent_trainer.paths.strategies.coordinate import (
    path_coordinate_ascent,
    path_staircase,
    thin_axis_path,
)

CPU = torch.device("cpu")
WEIGHTS = torch.tensor([3.0, -1.0, 0.5, 0.0])


def _logit(z: torch.Tensor) -> torch.Tensor:
    return z @ WEIGHTS.to(z.device)


def _score(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(_logit(z))


def _moved_dims(path: np.ndarray) -> np.ndarray:
    """How many dims change between consecutive points."""
    return (np.abs(np.diff(path, axis=0)) > 0).sum(axis=1)


def test_staircase_ends_at_the_base_endpoint_one_dim_at_a_time():
    """Every step moves one dim; the path ends exactly at the endpoint."""
    start = np.zeros(4)
    end = np.array([1.0, -2.0, 0.5, 0.0])  # dim 3 does not move
    path = path_staircase(start, end, score_fn=_score, steps_per_dim=3)
    assert path.shape == (1 + 3 * 3, 4)
    np.testing.assert_array_equal(path[0], start)
    np.testing.assert_allclose(path[-1], end)
    assert (_moved_dims(path) == 1).all()


def test_staircase_fixes_the_most_useful_dim_first():
    """Greedy order: the dim whose full move gives the highest P goes first."""
    start = np.zeros(4)
    # Logit gain of each full move: dim 0 +0.9, dim 1 +2.0, dim 2 +0.5
    end = np.array([0.3, -2.0, 1.0, 0.0])
    path = path_staircase(start, end, score_fn=_score, steps_per_dim=2)
    order = np.argmax(np.abs(np.diff(path, axis=0)), axis=1)[::2]
    assert order.tolist() == [1, 0, 2]


def test_staircase_of_a_point_onto_itself_is_one_point():
    """Nothing to move: the path is the start alone."""
    z = np.array([0.2, 0.1, 0.0, 0.0])
    assert path_staircase(z, z, score_fn=_score).shape == (1, 4)


def test_thinning_keeps_the_ends_and_every_corner():
    """A long axis path thinned still turns where the moving dim changes."""
    path = path_staircase(
        np.zeros(4), np.array([1.0, -1.0, 1.0, 0.0]), score_fn=_score, steps_per_dim=10
    )
    thin = thin_axis_path(path, 8)
    assert len(thin) == 8
    np.testing.assert_array_equal(thin[0], path[0])
    np.testing.assert_array_equal(thin[-1], path[-1])
    # Corners: the last point of each dim's move (rows 10 and 20):
    for corner in (path[10], path[20]):
        assert any(np.array_equal(corner, row) for row in thin)
    # Still one dim at a time between kept points:
    assert (_moved_dims(thin) == 1).all()


def test_thinning_a_short_path_changes_nothing():
    """A path within the budget is returned as is."""
    path = np.arange(12.0).reshape(3, 4)
    np.testing.assert_array_equal(thin_axis_path(path, 5), path)


def test_coordinate_ascent_climbs_one_dim_per_step_within_the_budget():
    """With a linear logit, P never falls, steps move one dim, budget holds."""
    path = path_coordinate_ascent(
        np.zeros(4),
        logit_fn=_logit,
        score_fn=_score,
        Z_ref=np.zeros((5, 4)),
        step=0.1,
        max_steps=30,
        max_dims=1,
        density_weight=0.0,
        convergence_threshold=0.99,
        max_points=100,
        device=CPU,
    )
    assert (_moved_dims(path) == 1).all()
    # Budget of one dim: only the steepest (dim 0) moves:
    moved = np.flatnonzero(np.abs(path[-1] - path[0]) > 0)
    assert moved.tolist() == [0]
    p = _score(torch.as_tensor(path, dtype=torch.float32)).numpy()
    assert (np.diff(p) >= 0).all()


def test_coordinate_ascent_stops_at_the_target():
    """The climb ends at the first point at or past the target P."""
    path = path_coordinate_ascent(
        np.zeros(4),
        logit_fn=_logit,
        score_fn=_score,
        Z_ref=np.zeros((5, 4)),
        step=0.05,
        max_steps=500,
        max_dims=4,
        density_weight=0.0,
        convergence_threshold=0.8,
        max_points=1000,
        device=CPU,
    )
    p = _score(torch.as_tensor(path, dtype=torch.float32)).numpy()
    assert p[-1] >= 0.8
    assert (p[:-1] < 0.8).all()


def test_coordinate_ascent_is_thinned_to_the_run_length():
    """A long climb comes back with at most ``max_points`` points."""
    path = path_coordinate_ascent(
        np.zeros(4),
        logit_fn=_logit,
        score_fn=_score,
        Z_ref=np.zeros((5, 4)),
        step=0.01,
        max_steps=300,
        max_dims=4,
        density_weight=0.0,
        convergence_threshold=0.999,
        max_points=20,
        device=CPU,
    )
    assert len(path) == 20
    np.testing.assert_array_equal(path[0], np.zeros(4))
