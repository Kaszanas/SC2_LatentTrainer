"""Tests for path charting on the event model (adapter, anchor latents, runner)."""

import functools
import math

import numpy as np
import pytest
import torch

from latent_trainer.evaluation.predict import _loader
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.preprocess_events import _flatten_split
from latent_trainer.features.type import EventSplit
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE
from latent_trainer.paths.adapter import (
    EventPathModel,
    anchor_loop,
    anchor_rank_scale,
    decode_grid,
    grid_feature_names,
    is_advice_channel,
)
from latent_trainer.paths.compare.results import MethodSpec
from latent_trainer.paths.compare.runners import run_method
from latent_trainer.paths.event_data import (
    AnchorLatents,
    EventRunContext,
    encode_at_anchor,
    feature_scale,
    matchup_banks,
    unranked_channels,
    values_at,
)

VOCAB = ["<PAD>", "<UNK>", "Marine", "SCV", "Zergling"]
DATA_CONFIG = {"slice_ticks": 1, "drop_tail_frac": 0.1, "max_events_per_slice": 8}
CPU = torch.device("cpu")
TICK = 160
ANCHOR_S = 60.0  # cutoff loop 1344: ticks 0..8, anchor tick loop 1280


def _player(n_ticks: int, race: int, seed: int) -> PlayerEventStreams:
    rng = np.random.default_rng(seed)
    ticks = np.arange(n_ticks, dtype=np.int32)
    loops = np.sort(rng.integers(1, (n_ticks - 1) * TICK, 30)).astype(np.int32)
    return PlayerEventStreams(
        stat_values=rng.gamma(2.0, 50.0, (n_ticks, N_STAT_CHANNELS)).astype(np.float32),
        stat_loops=np.maximum(ticks * TICK, 1).astype(np.int32),
        stat_tick=ticks,
        evt_type=rng.integers(1, len(EVENT_TYPE_NAMES), 30).astype(np.int8),
        evt_unit_local=rng.integers(0, 3, 30).astype(np.int32),
        evt_loops=loops,
        evt_tick=np.minimum(-(-loops // TICK), n_ticks - 1).astype(np.int32),
        race=race,
    )


def _split(n: int = 12) -> EventSplit:
    """Replay ``i`` lasts ``17 + i % 5`` ticks; races cycle, labels alternate."""
    samples = [
        ReplayEventSample(
            players=(
                _player(17 + i % 5, i % 2, 2 * i),
                _player(17 + i % 5, (i // 2) % 2, 2 * i + 1),
            ),
            local_vocab=["Marine", "SCV", "Zergling"],
            label=i % 2,
        )
        for i in range(n)
    ]
    return EventSplit(**_flatten_split(samples, VOCAB))


@pytest.fixture(scope="module")
def setup():
    """Build a small model, its split, and the split encoded at the anchor."""
    torch.manual_seed(0)
    split = _split()
    model = LitEventGuidedVAE(
        channel_names=list(STAT_CHANNEL_NAMES),
        unit_vocab=VOCAB,
        event_type_names=list(EVENT_TYPE_NAMES),
        race_names=list(RACE_NAMES),
        d_model=32,
        n_heads=4,
        n_layers=2,
        latent_dim=8,
        supervised_dim=3,
        decoder_width=32,
        decoder_layers=2,
        dropout=0.0,
        data_config=DATA_CONFIG,
    )
    model = model.fit_input_transform(split.stat_values).eval()
    anchored = encode_at_anchor(model, split, ANCHOR_S, CPU)
    return split, model, anchored


def _path_model(
    model, anchored: AnchorLatents, row: int, player: int
) -> EventPathModel:
    vae = model.model
    loops = decode_grid(ANCHOR_S)
    return EventPathModel(
        vae=vae,
        opponent_z=anchored.mu[row, 1 - player],
        player_idx=player,
        race=int(anchored.race[row, player]),
        grid_loops=torch.as_tensor(loops),
        names=grid_feature_names(loops, vae.transform.output_names),
        scale=np.ones(len(loops) * vae.transform.n_out),
        rank=np.ones(len(loops) * vae.transform.n_out),
        game=anchored.dataset[row],
        collate=functools.partial(
            collate_event_sequences,
            max_events_per_slice=DATA_CONFIG["max_events_per_slice"],
        ),
    )


def test_grid_ends_on_the_anchor_tick_then_one_forecast_tick():
    """The grid runs every 30 s to the anchor tick, then one forecast tick."""
    loops = decode_grid(300.0)
    assert anchor_loop(300.0) == 6720  # 300 s is exactly tick 42
    assert loops[0] == 672 and loops[-3] == 6048  # every 30 s before the anchor
    assert loops[-2] == 6720 and loops[-1] == 6720 + TICK
    names = grid_feature_names(loops, ["workers", "army"])
    assert names[:2] == ["t00:30_workers", "t00:30_army"]
    assert names[-4:] == [
        "t05:00_workers",
        "t05:00_army",
        "next05:07_workers",
        "next05:07_army",
    ]


def test_anchor_tick_is_the_last_tick_inside_the_cutoff():
    """The anchor is the last tick at or before the cutoff, as in a crop."""
    assert anchor_loop(ANCHOR_S) == 1280  # cutoff 1344 sits between ticks 8 and 9
    assert anchor_loop(1280 / GAME_LOOPS_PER_SECOND) == 1280


@pytest.mark.parametrize("player", [0, 1])
def test_score_at_the_anchor_matches_the_whole_game_at_that_tick(setup, player):
    """P(win) at the anchor equals the whole game's per-tick P(win) there."""
    split, model, anchored = setup
    dataset, loader = _loader(model, split, crop_s=None, batch_size=len(split.labels))
    batch = next(iter(loader))
    with torch.no_grad():
        mu, _ = model.model.encode(batch)
        logits = model.model.tick_logits(mu)  # player 1 wins, per tick
    tick = anchor_loop(ANCHOR_S) // TICK
    for row, replay in enumerate(anchored.dataset.replay_indices.tolist()):
        whole = int((dataset.replay_indices == replay).nonzero())
        path_model = _path_model(model, anchored, row, player)
        with torch.no_grad():
            logit = path_model.logit(anchored.mu[row, player].unsqueeze(0))[0]
        expected = logits[whole, tick] if player == 0 else -logits[whole, tick]
        torch.testing.assert_close(logit, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            path_model.score(anchored.mu[row, player].unsqueeze(0))[0],
            torch.sigmoid(expected),
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("player", [0, 1])
def test_reencoding_the_real_stats_gives_back_the_anchor_latent(setup, player):
    """Real stats put back in give the anchor latent; others change it."""
    _, model, anchored = setup
    path_model = _path_model(model, anchored, row=3, player=player)
    keep = model.model.transform.keep_index
    stream = path_model.game["players"][player]
    before = stream["stat_values"].clone()
    real = before[..., keep]

    def real_stats(z, loops):
        assert torch.equal(loops, stream["stat_loops"].long())  # every kept tick
        return real.unsqueeze(0).expand(z.shape[0], -1, -1)

    path_model._decode_raw = real_stats  # the "decoder" returns the game itself
    z = torch.randn(4, model.model.latent_dim)
    reencoded = path_model.reencode(z)
    torch.testing.assert_close(
        reencoded, anchored.mu[3, player].expand(4, -1), atol=1e-5, rtol=1e-5
    )

    path_model._decode_raw = lambda z, loops: torch.zeros_like(real_stats(z, loops))
    assert not torch.allclose(path_model.reencode(z), reencoded, atol=1e-3)
    # The stored game is not modified by re-encoding:
    torch.testing.assert_close(stream["stat_values"], before)


def test_decode_gives_raw_values_in_feature_order(setup):
    """Decoded features are raw values, time-major, matching the names."""
    _, model, anchored = setup
    path_model = _path_model(model, anchored, row=0, player=0)
    z = torch.randn(3, model.model.latent_dim)
    with torch.no_grad():
        flat = path_model.decode(z)
        per_time = path_model._decode_raw(z, path_model.grid_loops)
    n_times, n_channels = per_time.shape[1:]
    assert flat.shape == (3, len(path_model.feature_names))
    assert n_times * n_channels == flat.shape[1]
    torch.testing.assert_close(flat[:, n_channels : 2 * n_channels], per_time[:, 1])


def test_feature_scale_is_the_std_of_each_players_last_tick(setup):
    """Each feature's scale is the std of every player's last tick before it."""
    split, _, _ = setup
    keep = np.array([0, 5])
    loops = np.array([3 * TICK + 10, 5 * TICK])
    scale = feature_scale(values_at(split, np.array([0, 1]), loops, keep))
    offsets = split.stat_offsets.numpy()
    values = split.stat_values.numpy()
    rows = []
    for stream in range(4):  # replays 0 and 1, both players
        start = offsets[stream]
        rows.append(values[start + np.array([3, 5])][:, keep])  # ticks 3 and 5
    np.testing.assert_allclose(scale, np.std(np.stack(rows), axis=0).reshape(-1))


def test_banks_hold_winners_by_their_race_and_the_race_they_beat():
    """Banks group winners by their race and the race they beat."""
    mu = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    anchored = AnchorLatents(
        dataset=None,
        mu=mu,
        labels=np.array([1, 0, 1, 1]),  # winners: p1, p2, p1, p1
        race=np.array([[0, 1], [2, 0], [0, 1], [1, 2]]),
    )
    banks = matchup_banks(anchored, supervised_dim=2)
    assert set(banks) == {(0, 1), (0, 2), (1, 2)}
    torch.testing.assert_close(banks[(0, 1)].win, mu[[0, 2], 0])
    torch.testing.assert_close(banks[(0, 1)].loss, mu[[0, 2], 1])
    torch.testing.assert_close(banks[(0, 2)].win, mu[[1], 1])
    torch.testing.assert_close(banks[(0, 2)].loss, mu[[1], 0])


def test_the_papers_methods_run_on_the_event_model(setup):
    """Linear, OT and gradient ascent run end to end on the event model."""
    _, model, anchored = setup
    banks = matchup_banks(anchored, model.model.supervised_dim)
    specs = [
        MethodSpec(
            "linear_centroid",
            "Linear",
            "linear",
            {"method": "centroid", "k_opponents": 1},
        ),
        MethodSpec(
            "optimal_transport",
            "OT",
            "optimal_transport",
            {"reg": 0.05, "k_opponents": 1},
        ),
        MethodSpec("gradient_ascent", "GA", "gradient_ascent", {"steps": 30}),
    ]
    row = next(
        row
        for row in range(len(anchored.labels))
        if (
            int(anchored.race[row, int(anchored.labels[row])]),
            int(anchored.race[row, 1 - int(anchored.labels[row])]),
        )
        in banks
    )
    player = int(anchored.labels[row])
    path_model = _path_model(model, anchored, row, player)
    ctx = EventRunContext(
        chosen=row,
        player_idx=player,
        sample_z=anchored.mu[row, player],
        opponent_z=anchored.mu[row, 1 - player],
        model=path_model,
    )
    bank = banks[(int(anchored.race[row, player]), int(anchored.race[row, 1 - player]))]
    for spec in specs:
        result = run_method(
            spec=spec,
            ctx=ctx,
            n_steps=6,
            top_k=5,
            flow_model=None,
            win_latents=bank.win,
            loss_latents=bank.loss,
            all_latents=bank.win,
            win_kde=bank.kde,
        )
        assert result.error is None, result.error
        assert result.path_z.shape == (6, model.model.latent_dim)
        # Free dims stay at the start; the first waypoint is the loser's state:
        sup = model.model.supervised_dim
        np.testing.assert_allclose(
            result.path_z[:, sup:],
            np.tile(ctx.sample_z[sup:].numpy(), (6, 1)),
            rtol=1e-6,
        )
        assert math.isfinite(result.recon_cycle_error_mean)
        assert math.isfinite(result.p_win_rescored_end)
        assert all(name.startswith(("t", "next")) for name in result.top_k_features_raw)


def test_axis_strategies_run_on_the_event_model(setup):
    """Coordinate ascent runs; a staircase needs its base and ends where it ends."""
    _, model, anchored = setup
    banks = matchup_banks(anchored, model.model.supervised_dim)
    row = next(
        row
        for row in range(len(anchored.labels))
        if (
            int(anchored.race[row, int(anchored.labels[row])]),
            int(anchored.race[row, 1 - int(anchored.labels[row])]),
        )
        in banks
    )
    player = int(anchored.labels[row])
    ctx = EventRunContext(
        chosen=row,
        player_idx=player,
        sample_z=anchored.mu[row, player],
        opponent_z=anchored.mu[row, 1 - player],
        model=_path_model(model, anchored, row, player),
    )
    bank = banks[(int(anchored.race[row, player]), int(anchored.race[row, 1 - player]))]
    run = functools.partial(
        run_method,
        ctx=ctx,
        n_steps=7,
        top_k=5,
        flow_model=None,
        win_latents=bank.win,
        loss_latents=bank.loss,
        all_latents=bank.win,
        win_kde=bank.kde,
    )
    sup = model.model.supervised_dim
    base = run(
        spec=MethodSpec("linear_centroid", "Linear", "linear", {"k_opponents": 1})
    )
    stair = MethodSpec(
        "staircase_linear_centroid", "S", "staircase", {"base": "linear_centroid"}
    )
    assert "charted first" in str(run(spec=stair).error)

    result = run(spec=stair, earlier={"linear_centroid": base.path_z})
    assert result.error is None, result.error
    np.testing.assert_allclose(result.path_z[-1], base.path_z[-1], rtol=1e-6)
    assert result.p_win_curve[-1] == pytest.approx(base.p_win_curve[-1], abs=1e-6)
    # (7 - 1) // 3 = 2 points per moved dim; free dims stay put:
    assert len(result.path_z) <= 1 + 2 * sup
    assert ((np.abs(np.diff(result.path_z, axis=0)) > 0).sum(axis=1) == 1).all()

    climb = run(
        spec=MethodSpec(
            "coordinate_ascent",
            "CA",
            "coordinate_ascent",
            {"max_steps": 20, "max_dims": 2},
        )
    )
    assert climb.error is None, climb.error
    assert 1 <= len(climb.path_z) <= 7
    moved = np.flatnonzero(np.abs(climb.path_z[-1] - climb.path_z[0]) > 0)
    assert len(moved) <= 2 and (moved < sup).all()

    # Already past the target: no step, a two-point stay with finite metrics.
    stay = run(
        spec=MethodSpec(
            "coordinate_ascent",
            "CA",
            "coordinate_ascent",
            {"convergence_threshold": 0.0},
        )
    )
    assert stay.error is None, stay.error
    assert len(stay.path_z) == 2
    assert stay.p_win_gain == 0.0
    assert math.isfinite(stay.auc_p_win) and math.isfinite(stay.monotonicity)


def test_feedback_ranks_by_training_sd_only_when_a_scale_is_given():
    """Raw ranking puts big-unit channels first; SD ranking compares like with like."""
    from latent_trainer.paths.feedback import compute_feedback

    path = np.array([[0.0], [1.0]])
    delta = torch.tensor([[500.0, 3.0, 0.0]])  # minerals, workers, constant

    def decode(z):
        return z * delta

    def score(z):
        return torch.full((z.shape[0],), 0.5)

    names = ["minerals", "workers", "constant"]
    common = dict(
        decode_fn=decode, score_fn=score, norm_mean=np.zeros(1), norm_std=np.ones(1)
    )
    raw = compute_feedback(path, feature_names=names, top_k=3, **common)
    assert [row["feature"] for row in raw["raw"]][:2] == ["minerals", "workers"]
    assert "delta_sd" not in raw["raw"][0]

    scale = np.array([1000.0, 1.0, np.inf])
    by_sd = compute_feedback(
        path, feature_names=names, top_k=3, rank_scale=scale, **common
    )
    # A feature that did not change (or is never ranked) takes no table slot:
    assert [row["feature"] for row in by_sd["raw"]] == ["workers", "minerals"]
    assert by_sd["raw"][0]["delta_sd"] == pytest.approx(3.0)
    assert by_sd["raw"][0]["delta"] == pytest.approx(3.0)  # values stay in raw units


def test_a_feature_no_reference_game_varies_on_gets_infinite_scale(setup):
    """Constant features are never ranked as feedback or counted as changed."""
    split, _, _ = setup
    constant = split.stat_values.clone()
    constant[:, 0] = 7.0
    flat = EventSplit(**{**split.__dict__, "stat_values": constant})
    scale = feature_scale(
        values_at(flat, np.array([0, 1]), np.array([3 * TICK]), np.array([0, 5]))
    )
    assert scale[0] == np.inf and np.isfinite(scale[1])


def test_rank_scale_uses_each_channels_spread_at_the_anchor():
    """Every time of a channel is ranked against the anchor tick's spread."""
    scale = np.array([0.1, 50.0, 2.0, 300.0, 3.0, 400.0])  # 3 times x 2 channels
    np.testing.assert_array_equal(
        anchor_rank_scale(scale, n_times=3), [2.0, 300.0, 2.0, 300.0, 2.0, 300.0]
    )
    np.testing.assert_array_equal(
        anchor_rank_scale(scale, n_times=3, unranked=np.array([False, True])),
        [2.0, np.inf, 2.0, np.inf, 2.0, np.inf],
    )
    assert scale[3] == 300.0  # the input is not modified


def test_friendly_fire_and_the_latency_flag_are_not_advice():
    """Side effects and helper flags are never offered as advice."""
    assert not is_advice_channel("mineralsFriendlyFireTechnology")
    assert not is_advice_channel("vespeneFriendlyFireArmy")
    assert not is_advice_channel("pac_has_latency")
    assert is_advice_channel("pac_latency_s")
    assert is_advice_channel("mineralsKilledEconomy")
    assert is_advice_channel("workersActiveCount")


def test_unranked_channels_are_non_advice_or_constant_at_the_anchor():
    """A channel is unranked when it is not advice or 99% of players share a value."""
    rng = np.random.default_rng(0)
    n = 1000
    rare = np.zeros(n)
    rare[:20] = 5.0  # 2% of players: a real, uncommon event stays rankable
    constant = np.zeros(n)
    constant[:5] = 1.0  # 0.5%: effectively constant
    anchor = np.stack([rng.normal(size=n), rare, constant, rng.normal(size=n)], 1)
    names = [
        "workersActiveCount",
        "mineralsKilledEconomy",
        "vespeneLostEconomy",
        "mineralsFriendlyFireArmy",
    ]
    unranked = unranked_channels(anchor, names)
    assert list(unranked) == ["vespeneLostEconomy", "mineralsFriendlyFireArmy"]
    assert unranked["mineralsFriendlyFireArmy"] == "not advice"
    assert unranked["vespeneLostEconomy"].startswith("constant at the anchor (99.5%")
