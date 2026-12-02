"""Tests for tuning the path methods on the event model."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.neighbors import KernelDensity

from latent_trainer.paths.compare.results import DEFAULT_METHOD_SPECS, MethodSpec
from latent_trainer.paths.compare.tune_event import (
    path_objective,
    tune_event_method,
    tuning_moments,
)
from latent_trainer.paths.event_data import (
    MatchupBank,
    gradient_ascent_for,
    winner_target,
)
from latent_trainer.paths.moment_paths import select_moments
from latent_trainer.paths.strategies.gradient_ascent import path_gradient_ascent

SPECS = {spec.name: spec for spec in DEFAULT_METHOD_SPECS}


def _all_moments(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    start = rng.uniform(60, 600, n).round(1)
    return pd.DataFrame(
        {
            "seed": 45,
            "game": np.arange(n),
            "player": rng.integers(0, 2, n),
            "start_s": start,
            "end_s": start + 20,
            "early": True,
            "stable": True,
            "cause": "own",
            "full_horizon_s": 2000.0,
        }
    )


def test_tuning_moments_never_include_the_reported_sample():
    """The tuning draw comes only from moments outside the reported sample."""
    moments = _all_moments(300)
    reported = select_moments(moments, 45, 100, 42, anchor="end")
    tuning = tuning_moments(moments, 45, 80, 7, reported_n=100, reported_seed=42)
    assert len(tuning) == 80
    key = ["game", "player", "start_s"]
    assert tuning.merge(reported[key], on=key).empty
    assert tuning["sample_idx"].tolist() == list(range(80))


def test_objective_penalises_only_moving_away_from_winners():
    """Drift counts increases of the winner distance; failed runs gain nothing."""
    runs = pd.DataFrame(
        {
            "error": [None, None, "boom"],
            "p_win_gain": [0.3, 0.1, np.nan],
            "dist_to_knn_win_start": [0.5, 0.5, np.nan],
            "dist_to_knn_win_end": [0.7, 0.3, np.nan],
        }
    )
    scores = path_objective(runs, penalty=2.0)
    assert scores["gain"] == pytest.approx(0.4 / 3)
    assert scores["drift"] == pytest.approx(0.2 / 3)
    assert scores["error_share"] == pytest.approx(1 / 3)
    assert scores["objective"] == pytest.approx(0.4 / 3 - 2 * 0.2 / 3)


class _Head:
    """A fake VAE: player 0's logit is the sum of supervised-dim differences."""

    supervised_dim = 2

    def cls(self, pairs: torch.Tensor) -> torch.Tensor:
        own, other = pairs[..., 0, :2], pairs[..., 1, :2]
        return (own - other).sum(-1, keepdim=True)


def test_winner_target_is_the_median_p_win_of_the_bank():
    """Target = median P(win) of winners against the opponents they beat."""
    win = torch.tensor([[1.0, 0.0, 9.0], [2.0, 0.0, 9.0], [0.0, 0.0, 9.0]])
    bank = MatchupBank(win=win, loss=torch.zeros(3, 3), kde=KernelDensity())
    winner_target(_Head(), bank)
    assert bank.target_p == pytest.approx(float(torch.sigmoid(torch.tensor(1.0))))
    assert bank.bandwidth is not None and bank.bandwidth > 0
    spec = MethodSpec(
        name="gradient_ascent",
        display_name="GA",
        strategy="gradient_ascent",
        params={"target": "winners", "steps": 50},
    )
    tuned = gradient_ascent_for(spec, bank)
    assert tuned.params["convergence_threshold"] == bank.target_p
    assert tuned.params["kde_bandwidth"] == bank.bandwidth
    assert tuned.params["check_every"] == 1
    # Without the target option, and for other methods, nothing changes:
    assert (
        gradient_ascent_for(SPECS["gradient_ascent"], bank) is SPECS["gradient_ascent"]
    )
    assert (
        gradient_ascent_for(SPECS["linear_centroid"], bank) is SPECS["linear_centroid"]
    )


def test_ascent_checked_every_step_stops_at_the_target():
    """With check_every=1 the path ends just past the target, not 50 steps on."""
    w = torch.tensor([1.0, 1.0])

    def logit(z: torch.Tensor) -> torch.Tensor:
        return (z @ w).squeeze()

    def score(z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logit(z))

    kwargs = dict(
        score_fn=score,
        logit_fn=logit,
        Z_all=np.zeros((10, 2), dtype=np.float32),
        steps=2000,
        lr=0.01,
        momentum=0.0,
        density_weight=0.0,
        n_waypoints=5,
        convergence_threshold=0.6,
        device=torch.device("cpu"),
        verbose=False,
    )
    start = np.zeros(2, dtype=np.float32)
    every = path_gradient_ascent(start, check_every=1, **kwargs)
    sparse = path_gradient_ascent(start, check_every=50, **kwargs)
    p_every = float(score(torch.tensor(every[-1])))
    p_sparse = float(score(torch.tensor(sparse[-1])))
    assert 0.6 < p_every < 0.61
    assert p_sparse > p_every


def test_tuning_returns_the_best_trial_settings():
    """Every trial is recorded; the best settings come back complete."""

    def evaluate(spec):
        gain = 0.01 * spec.params["k_neighbours"]
        return pd.DataFrame(
            {
                "error": [None],
                "p_win_gain": [gain],
                "dist_to_knn_win_start": [0.5],
                "dist_to_knn_win_end": [0.5],
            }
        )

    params, trials = tune_event_method(
        SPECS["linear_nearest"], evaluate, n_trials=12, penalty=2.0, seed=0
    )
    assert len(trials) == 12
    assert params["method"] == "nearest"
    best = trials.loc[trials["objective"].idxmax(), "k_neighbours"]
    assert params["k_neighbours"] == best


def test_optimal_transport_runs_when_asked_for_more_opponents_than_exist():
    """A small bank uses all its winners instead of failing."""
    from latent_trainer.paths.strategies.optimal_transport import (
        path_optimal_transport,
    )

    rng = np.random.default_rng(0)
    win, loss = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    path = path_optimal_transport(
        z_start=np.zeros(3),
        Z_win=win,
        reg=0.1,
        n_waypoints=4,
        opponent_z=np.zeros(3),
        Z_loss=loss,
        k_opponents=50,
    )
    assert path.shape == (4, 3) and np.isfinite(path).all()


def test_nearest_target_handles_small_banks_and_a_single_neighbour():
    """More neighbours than winners uses all; k = 1 returns that winner."""
    from latent_trainer.paths.data import nearest_winning_target

    win = torch.tensor([[0.0, 0.0], [10.0, 10.0], [1.0, 1.0]])
    start = torch.tensor([0.2, 0.2])
    torch.testing.assert_close(nearest_winning_target(start, win, k=15), win.mean(0))
    torch.testing.assert_close(nearest_winning_target(start, win, k=1), win[0])
    torch.testing.assert_close(
        nearest_winning_target(start, win, k=2), win[[0, 2]].mean(0)
    )


def test_drop_tuning_moments_removes_only_listed_moments(tmp_path):
    """Moments in the tuning file go; the rest keep their sample_idx."""
    from latent_trainer.paths.compare.tune_event import drop_tuning_moments

    moments = pd.DataFrame(
        {
            "game": [1, 1, 2, 3],
            "player": [0, 1, 0, 0],
            "start_s": [10.0, 10.0, 50.0, 70.0],
            "sample_idx": [0, 1, 2, 3],
        }
    )
    path = tmp_path / "tuning.parquet"
    moments.iloc[[1, 3]].to_parquet(path)
    kept, n = drop_tuning_moments(moments, path)
    assert n == 2 and kept["sample_idx"].tolist() == [0, 2]
    same, none = drop_tuning_moments(moments, tmp_path / "missing.parquet")
    assert none == 0 and same is moments
