"""Tests for the post-hoc free-dim probes (evaluation/free_probe.py)."""

import numpy as np
import pandas as pd
from test_paths_adapter import CPU, setup  # noqa: F401  (module fixture)

from latent_trainer.evaluation.free_probe import (
    PROBES,
    GameStates,
    event_states,
    game_interval,
    player_view,
    probe_states,
    summarise,
)
from latent_trainer.paths.latents import at_cutoff, encode_ticks

SUP = 2


def _states(n_games: int, label_in: str, seed: int = 0) -> GameStates:
    """Synthetic games; the outcome is planted in the supervised or free dims."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n_games)
    mu = rng.normal(size=(n_games, 2, 6)).astype(np.float32)
    sign = np.where(label == 1, 1.0, -1.0)[:, None]
    dims = slice(0, SUP) if label_in == "supervised" else slice(SUP, 6)
    # Index 0 (playerID 1) is ahead when label is 1, behind otherwise:
    mu[:, 0, dims] += 2.0 * sign
    mu[:, 1, dims] -= 2.0 * sign
    logvar = np.full_like(mu, -2.0)
    return GameStates(mu=mu, logvar=logvar, label=label, supervised_dim=SUP)


def test_player_view_labels_and_layout():
    """Index 0 won iff label is 1; rows are index 0 then index 1 players."""
    states = _states(5, "free")
    x, won = player_view(states, "free_both")
    np.testing.assert_array_equal(won[:5], states.label == 1)
    np.testing.assert_array_equal(won[5:], states.label == 0)
    # Own free dims then the opponent's, as the adversary reads them:
    np.testing.assert_array_equal(
        x[:5], np.concatenate([states.mu[:, 0, SUP:], states.mu[:, 1, SUP:]], 1)
    )
    np.testing.assert_array_equal(
        x[5:], np.concatenate([states.mu[:, 1, SUP:], states.mu[:, 0, SUP:]], 1)
    )
    pair, _ = player_view(states, "pair")
    np.testing.assert_allclose(pair[:5], states.mu[:, 0, :SUP] - states.mu[:, 1, :SUP])


def test_samples_follow_the_posterior_variance():
    """A sample is the mean plus exp(logvar / 2) noise."""
    states = _states(4000, "free")
    tight = GameStates(
        states.mu, np.full_like(states.mu, -40.0), states.label, SUP
    ).sampled(np.random.default_rng(0))
    np.testing.assert_allclose(tight.mu, states.mu, atol=1e-6)
    unit = GameStates(states.mu, np.zeros_like(states.mu), states.label, SUP).sampled(
        np.random.default_rng(0)
    )
    assert abs(float(np.std(unit.mu - states.mu)) - 1.0) < 0.02


def _by_key(rows):
    return {(r["latent"], r["view"], r["probe"]): r["auc"] for r in rows}


def test_probe_finds_an_outcome_planted_in_the_free_dims():
    """Free dims carrying the outcome probe near 1; the supervised view near 0.5."""
    rows = probe_states(
        _states(1500, "free", 0), _states(600, "free", 1), np.random.default_rng(0), 0
    )
    auc = _by_key(rows)
    assert len(rows) == 2 * len(PROBES)
    assert auc[("mean", "free_both", "linear")] > 0.95
    assert auc[("mean", "free_both", "mlp")] > 0.95
    assert abs(auc[("mean", "supervised", "linear")] - 0.5) < 0.07


def test_probe_finds_nothing_in_independent_free_dims():
    """Outcome only in the supervised dims: free views probe at chance."""
    rows = probe_states(
        _states(1500, "supervised", 0),
        _states(600, "supervised", 1),
        np.random.default_rng(0),
        0,
    )
    auc = _by_key(rows)
    assert auc[("mean", "pair", "linear")] > 0.95
    for view in ("free", "free_pair", "free_both"):
        assert abs(auc[("mean", view, "linear")] - 0.5) < 0.07


def test_game_interval_brackets_the_estimate():
    """The bootstrap interval contains the full-sample AUC."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    won = np.concatenate([np.ones(300, bool), np.zeros(300, bool)])
    score = won + rng.normal(scale=1.5, size=600)
    low, high = game_interval(won, score, rng, 200)
    assert low < roc_auc_score(won, score) < high


def test_summarise_reports_the_served_interval():
    """Mean over seeds; the interval comes from the served seed's row."""
    per_seed = pd.DataFrame(
        {
            "seed": [1, 2],
            "time": "end",
            "latent": "mean",
            "view": "free",
            "probe": "linear",
            "auc": [0.6, 0.7],
            "low": [np.nan, 0.65],
            "high": [np.nan, 0.75],
        }
    )
    row = summarise(per_seed, served_seed=2).iloc[0]
    assert np.isclose(row["auc_mean"], 0.65) and row["n_seeds"] == 2
    assert row["served_auc"] == 0.7 and row["served_low"] == 0.65


def test_event_states_match_the_export_at_cutoffs_and_the_last_tick(setup):  # noqa: F811
    """The states kept per time are the export's rows by the at_cutoff rule."""
    split, model, _ = setup
    ids = [f"pack/{i}.json" for i in range(len(split.labels))]
    exported = encode_ticks(model, split, ids, CPU, batch_size=5)
    kept = event_states(model, split, CPU, {"c90": 90.0, "end": None}, batch_size=5)
    rows = at_cutoff(exported.meta, 90.0)
    np.testing.assert_allclose(kept["c90"].mu, exported.mu[rows], atol=1e-5)
    np.testing.assert_array_equal(
        kept["c90"].label, exported.meta["label"].to_numpy()[rows]
    )
    last = exported.meta.groupby("game", sort=True)["tick"].idxmax().to_numpy()
    np.testing.assert_allclose(kept["end"].mu, exported.mu[last], atol=1e-5)
    assert kept["end"].logvar.shape == kept["end"].mu.shape
