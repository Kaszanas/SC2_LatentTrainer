"""Tests for the per-tick latent export and the latent atlas."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_paths_adapter import CPU, setup  # noqa: F401  (module fixture)

from latent_trainer.evaluation.predict import _loader, predict_ticks
from latent_trainer.models.event_guided_vae import pair_mask
from latent_trainer.paths.atlas import (
    END,
    fit_projections,
    plot_separation,
    plot_snapshots,
    plot_trajectories,
    pooled_states,
    probe_table,
    snapshot_table,
    trajectory_table,
)
from latent_trainer.paths.event_data import encode_at_anchor
from latent_trainer.paths.latents import (
    TickLatents,
    at_cutoff,
    encode_ticks,
    player_states,
    view,
)


@pytest.fixture(scope="module")
def exported(setup):  # noqa: F811
    """Export the test split's latents at every tick."""
    split, model, _ = setup
    ids = [f"pack/{i}.json" for i in range(len(split.labels))]
    return encode_ticks(model, split, ids, CPU, batch_size=5)


@pytest.mark.parametrize("cutoff_s", [60.0, 90.0, 120.0])
def test_export_at_a_cutoff_equals_encoding_the_game_cut_there(
    setup,  # noqa: F811
    exported,
    cutoff_s,
):
    """The causal model's latent at a tick is the latent of the game cut there."""
    split, model, _ = setup
    anchored = encode_at_anchor(model, split, cutoff_s, CPU)
    rows = at_cutoff(exported.meta, cutoff_s)
    # The same games count (horizon reaches the cutoff), in the same order:
    np.testing.assert_array_equal(
        exported.meta["game"].to_numpy()[rows],
        anchored.dataset.replay_indices.numpy(),
    )
    np.testing.assert_allclose(
        exported.mu[rows], anchored.mu.numpy(), atol=1e-5, rtol=1e-5
    )


def test_some_games_are_too_short_for_the_last_cutoff(exported):
    """A game whose horizon ends before the cutoff has no state there."""
    early = at_cutoff(exported.meta, 60.0)
    late = at_cutoff(exported.meta, 120.0)
    assert 0 < len(late) < len(early)
    horizon = exported.meta["horizon_loop"].to_numpy()[late]
    assert (horizon >= round(120.0 * 22.4)).all()


def test_export_keeps_every_shared_tick_with_predict_ticks_logits(
    setup,  # noqa: F811
    exported,
):
    """One row per tick both players have; logits equal predict_ticks'."""
    split, model, _ = setup
    _, loader = _loader(model, split, None, batch_size=len(split.labels))
    shared = pair_mask(next(iter(loader))).sum(1).numpy()
    per_game = exported.meta.groupby("game").size().sort_index().to_numpy()
    np.testing.assert_array_equal(per_game, shared)

    ids = [f"pack/{i}.json" for i in range(len(split.labels))]
    ticks = predict_ticks(model, split, ids, CPU, batch_size=5)
    np.testing.assert_array_equal(ticks["tick"], exported.meta["tick"])
    np.testing.assert_array_equal(ticks["replay_id"], exported.meta["replay_id"])
    np.testing.assert_allclose(ticks["logit"], exported.meta["logit"], atol=1e-5)
    np.testing.assert_allclose(ticks["t_s"], exported.meta["t_s"])


def test_player_states_label_the_winner_and_flip_the_logit(exported):
    """Label 1 means player 0 won; each player's logit is their own."""
    rows = at_cutoff(exported.meta, 60.0)
    states = player_states(exported, rows)
    label = exported.meta["label"].to_numpy()[rows]
    logit = exported.meta["logit"].to_numpy()[rows]
    p0, p1 = states[states["player"] == 0], states[states["player"] == 1]
    np.testing.assert_array_equal(p0["won"], label == 1)
    np.testing.assert_array_equal(p1["won"], label == 0)
    np.testing.assert_allclose(p0["own_logit"], logit)
    np.testing.assert_allclose(p1["own_logit"], -logit)
    sup = exported.supervised_dim
    np.testing.assert_allclose(
        view(exported, p1, "pair"),
        exported.mu[rows, 1, :sup] - exported.mu[rows, 0, :sup],
    )
    assert view(exported, p0, "free").shape[1] == exported.mu.shape[2] - sup
    np.testing.assert_allclose(
        view(exported, p0, "free_pair"),
        exported.mu[rows, 0, sup:] - exported.mu[rows, 1, sup:],
    )


def test_save_and_load_round_trip(exported, tmp_path):
    """Latents survive the disk round trip (float16 values)."""
    exported.save(tmp_path / "val_s0", {"seed": 0})
    loaded = TickLatents.load(tmp_path / "val_s0")
    pd.testing.assert_frame_equal(loaded.meta, exported.meta)
    np.testing.assert_allclose(loaded.mu, exported.mu, atol=1e-2, rtol=1e-3)
    assert loaded.supervised_dim == exported.supervised_dim


def _synthetic(n_games: int, seed: int) -> TickLatents:
    """Ten ticks per game; the winner's supervised dims are shifted, free dims noise."""
    rng = np.random.default_rng(seed)
    n_ticks, latent, sup = 10, 6, 3
    labels = rng.integers(0, 2, n_games)
    mu = rng.normal(size=(n_games, n_ticks, 2, latent)).astype(np.float32)
    winner = np.where(labels == 1, 0, 1)
    mu[np.arange(n_games), :, winner, :sup] += 2.0
    races = np.array(["Terr", "Prot", "Zerg"])
    race = races[rng.integers(0, 3, (n_games, 2))]
    game = np.repeat(np.arange(n_games), n_ticks)
    tick = np.tile(np.arange(n_ticks), n_games)
    meta = pd.DataFrame(
        {
            "replay_id": [f"g{g}" for g in game],
            "game": game,
            "label": np.repeat(labels, n_ticks),
            "tick": tick,
            "loop": tick * 1344,
            "t_s": tick * 60.0,
            "horizon_loop": (n_ticks - 1) * 1344,
            "race_0": np.repeat(race[:, 0], n_ticks),
            "race_1": np.repeat(race[:, 1], n_ticks),
            "matchup": "PvT",
            "logit": np.repeat(np.where(labels == 1, 2.0, -2.0), n_ticks),
        }
    )
    return TickLatents(mu=mu.reshape(-1, 2, latent), meta=meta, supervised_dim=sup)


def test_probe_separates_on_supervised_dims_but_not_on_free_noise():
    """A shifted supervised block gives AUC near 1; noise free dims near 0.5."""
    train, val = _synthetic(400, 0), _synthetic(200, 1)
    probe = probe_table(train, val, np.array([60.0, 300.0]))
    assert len(probe) == 2
    assert (probe["auc_supervised"] > 0.9).all()
    assert (probe["auc_pair"] > 0.9).all()
    assert (probe["auc_free"].sub(0.5).abs() < 0.1).all()
    assert (probe["auc_free_pair"].sub(0.5).abs() < 0.1).all()
    assert (probe["auc_model"] == 1.0).all()


def test_projection_is_fitted_on_training_states_and_seeded():
    """The PCA frame comes from training states and repeats with the seed."""
    train = _synthetic(100, 0)
    first = fit_projections(train, max_s=300.0, max_points=400, methods=("pca",))
    again = fit_projections(train, max_s=300.0, max_points=400, methods=("pca",))
    states = pooled_states(train, 300.0, 400, 42)
    assert (states["t_s"] <= 300.0).all() and len(states) == 400
    for name in ("supervised", "free", "pair"):
        x = view(train, states, name)
        np.testing.assert_allclose(
            first[(name, "pca")].model.mean_, x.mean(0), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            first[(name, "pca")].transform(x), again[(name, "pca")].transform(x)
        )


def test_outcome_axis_separates_winners_and_is_fitted_on_train():
    """The x-axis is the winner direction; the frame repeats, fitted on train."""
    train, val = _synthetic(300, 0), _synthetic(150, 1)
    first = fit_projections(train, max_s=300.0, max_points=2000, methods=("outcome",))
    again = fit_projections(train, max_s=300.0, max_points=2000, methods=("outcome",))
    states = player_states(val, np.arange(len(val.meta)))
    for name in ("supervised", "pair"):
        coords = first[(name, "outcome")].transform(view(val, states, name))
        assert roc_auc_score(states["won"], coords[:, 0]) > 0.9
        np.testing.assert_allclose(
            coords, again[(name, "outcome")].transform(view(val, states, name))
        )
    free = first[("free", "outcome")].transform(view(val, states, "free"))
    assert abs(roc_auc_score(states["won"], free[:, 0]) - 0.5) < 0.1


def test_atlas_figures_draw_from_their_tables():
    """Snapshot, separation and trajectory figures draw without error."""
    train, val = _synthetic(120, 0), _synthetic(60, 1)
    projections = fit_projections(
        train, max_s=300.0, max_points=600, methods=("pca", "outcome")
    )
    table = snapshot_table(val, projections, (1.0, 3.0, 5.0, END))
    assert set(table["minute"]) == {1.0, 3.0, 5.0, END}
    # minutes x views x methods x players x games:
    assert len(table) == 4 * 3 * 2 * 2 * 60
    end = table[(table["minute"] == END) & (table["view"] == "pair")]
    assert end["game"].nunique() == 60
    plot_snapshots(table, projections, "pca")
    plot_snapshots(table, projections, "outcome")
    plot_snapshots(table, projections, "pca", color_by="race", views=("free",))
    plot_separation(probe_table(train, val, np.array([60.0, 120.0, 180.0])))
    supervised = projections[("supervised", "pca")]
    tracks = trajectory_table(val, supervised, {"clear": [0, 1]})
    assert len(tracks) == 2 * 2 * 10  # games x players x ticks
    background = table[table["view"] == "supervised"]
    plot_trajectories(tracks, background, supervised)
