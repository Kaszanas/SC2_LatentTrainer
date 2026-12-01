"""Tests for the championship flow (time- and matchup-conditioned neural flow)."""

import numpy as np
import pandas as pd
import pytest
import torch

from latent_trainer.paths.flow import ConditionedFlow, LitOTFlowMatching
from latent_trainer.paths.flow_event import (
    N_MATCHUPS,
    BucketBatches,
    championship_states,
    matchup_id,
    train_championship_flow,
    transport_quality,
)
from latent_trainer.paths.latents import TickLatents

SUP, LATENT, TICK_S = 3, 6, 10.0


def _latents(n_games: int, seed: int, shift: float = 2.0) -> TickLatents:
    """Ticks every 10 s for 3 min; the winner's supervised dims are shifted."""
    rng = np.random.default_rng(seed)
    n_ticks = 19
    labels = rng.integers(0, 2, n_games)
    mu = rng.normal(size=(n_games, n_ticks, 2, LATENT)).astype(np.float32)
    winner = np.where(labels == 1, 0, 1)
    mu[np.arange(n_games), :, winner, :SUP] += shift
    race = rng.integers(0, 2, (n_games, 2))  # Terr and Prot only: 4 matchups
    names = np.array(["Terr", "Prot", "Zerg"])
    game = np.repeat(np.arange(n_games), n_ticks)
    tick = np.tile(np.arange(n_ticks), n_games)
    meta = pd.DataFrame(
        {
            "replay_id": [f"g{g}" for g in game],
            "game": game,
            "label": np.repeat(labels, n_ticks),
            "tick": tick,
            "loop": np.round(tick * TICK_S * 22.4).astype(np.int64),
            "t_s": tick * TICK_S,
            "horizon_loop": round((n_ticks - 1) * TICK_S * 22.4),
            "race_0": np.repeat(names[race[:, 0]], n_ticks),
            "race_1": np.repeat(names[race[:, 1]], n_ticks),
            "matchup": "x",
            "logit": 0.0,
        }
    )
    return TickLatents(mu=mu.reshape(-1, 2, LATENT), meta=meta, supervised_dim=SUP)


def test_unconditioned_flow_is_the_papers_flow():
    """Without matchups: same layers, no condition accepted or needed."""
    flow = LitOTFlowMatching(latent_dim=4, hidden_dim=16)
    assert not flow.conditional
    assert flow.net.net[0].weight.shape == (16, 5)  # latent + t, as before
    path = flow.predict_path(np.zeros(4, dtype=np.float32), steps=5)
    assert path.shape == (6, 4)
    with pytest.raises(ValueError):
        flow.predict_path(np.zeros(4, dtype=np.float32), condition=(5.0, 0))
    loss = flow.training_step((torch.randn(8, 4), torch.randn(8, 4)), 0)
    assert torch.isfinite(loss)


def test_conditioned_flow_depends_on_time_and_matchup():
    """Different game time or matchup gives a different velocity."""
    torch.manual_seed(0)
    flow = LitOTFlowMatching(latent_dim=4, hidden_dim=16, n_matchups=N_MATCHUPS)
    z, t = torch.zeros(1, 4), torch.zeros(1, 1)

    def velocity(minutes: float, matchup: int) -> torch.Tensor:
        cond = flow.condition(torch.tensor([minutes]), torch.tensor([matchup]))
        return flow(z, t, cond)

    assert not torch.allclose(velocity(5.0, 1), velocity(10.0, 1))
    assert not torch.allclose(velocity(5.0, 1), velocity(5.0, 2))
    with pytest.raises(ValueError):
        flow.predict_path(np.zeros(4, dtype=np.float32))
    bound = ConditionedFlow(flow, minutes=5.0, matchup=1)
    np.testing.assert_allclose(
        bound.predict_path(np.zeros(4, dtype=np.float32), steps=3),
        flow.predict_path(np.zeros(4, dtype=np.float32), steps=3, condition=(5.0, 1)),
    )


def test_states_take_the_winner_and_loser_of_each_game_at_each_grid_time():
    """Label 1 means player 0 won; the matchup is (own race, opponent race)."""
    latents = _latents(20, 0)
    states = championship_states(latents, grid_s=30.0, max_s=180.0)
    assert sorted(set(states.minutes.round(2))) == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert len(states.z) == 2 * 20 * 6
    meta = latents.meta
    ids = {"Terr": 0, "Prot": 1, "Zerg": 2}
    for i in np.random.default_rng(0).choice(len(states.z), 30, replace=False):
        game, minutes = states.game[i], states.minutes[i]
        row = meta.index[(meta["game"] == game) & (meta["t_s"] == minutes * 60)][0]
        winner = 0 if meta.at[row, "label"] == 1 else 1
        player = winner if states.winner[i] else 1 - winner
        np.testing.assert_allclose(states.z[i], latents.mu[row, player, :SUP])
        races = [meta.at[row, f"race_{p}"] for p in (0, 1)]
        assert states.matchup[i] == matchup_id(
            ids[races[player]], ids[races[1 - player]]
        )


def test_every_batch_comes_from_one_bucket_of_losers_and_winners():
    """One time and matchup per batch; z0 rows are losers, z1 rows winners."""
    states = championship_states(_latents(200, 1), grid_s=30.0, max_s=180.0)
    batches = BucketBatches(states, batch_size=16, n_batches=20, seed=0, min_bucket=8)
    lookup = {tuple(z): i for i, z in enumerate(states.z)}
    for z0, z1, minutes, matchup in batches:
        assert minutes.unique().numel() == 1 and matchup.unique().numel() == 1
        for z, won in ((z0, False), (z1, True)):
            rows = [lookup[tuple(r)] for r in z.numpy()]
            assert (states.winner[rows] == won).all()
            assert np.allclose(states.minutes[rows], float(minutes[0]))
            assert (states.matchup[rows] == int(matchup[0])).all()


def test_trained_flow_moves_losers_toward_winners(tmp_path):
    """A short run learns the shift: endpoints sit closer to winners."""
    train, val = _latents(300, 2), _latents(120, 3)
    flow, best = train_championship_flow(
        train, val, tmp_path, batch_size=32, epochs=15, hidden_dim=32, seed=0
    )
    assert best.exists() and flow.conditional
    quality = transport_quality(flow, championship_states(val), max_per_bucket=60)
    assert len(quality) > 0
    assert (quality["mmd_flow"] < quality["mmd_none"]).mean() > 0.8
    assert (quality["nearest_flow"] < quality["nearest_none"]).mean() > 0.8
