"""Tests for the split-level interpretation run and per-game explanations."""

import numpy as np
import pytest
import torch

from latent_trainer.evaluation.attribution import (
    minute_baseline,
    outcome_logits,
    player_sign,
    winner_index,
)
from latent_trainer.evaluation.interpret import (
    InterpretSettings,
    explain_game,
    format_mmss,
    interpret_split,
    top_units,
)
from latent_trainer.evaluation.interpret_report import build_interpret_report
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.preprocess_events import _flatten_split
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

VOCAB = ["<PAD>", "<UNK>", "Marine", "SCV", "Zergling"]
DATA_CONFIG = {"slice_ticks": 1, "drop_tail_frac": 0.0, "max_events_per_slice": 8}
CPU = torch.device("cpu")
TICK = 160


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


def _split(n: int = 5) -> EventSplit:
    """Replay ``i`` lasts ``17 + 2 * i`` ticks: two or three game minutes."""
    samples = [
        ReplayEventSample(
            players=(
                _player(17 + 2 * i, i % 3, 2 * i),
                _player(17 + 2 * i, (i + 1) % 3, 2 * i + 1),
            ),
            local_vocab=["Marine", "SCV", "Zergling"],
            label=i % 2,
        )
        for i in range(n)
    ]
    return EventSplit(**_flatten_split(samples, VOCAB))


def _model(split: EventSplit, seed: int) -> LitEventGuidedVAE:
    torch.manual_seed(seed)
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
    return model.fit_input_transform(split.stat_values).eval()


@pytest.fixture(scope="module")
def run():
    """One small run over two models with deletion curves on the first."""
    split = _split()
    models = {1: _model(split, 1), 2: _model(split, 2)}
    baselines = {
        seed: minute_baseline(model.model, split.stat_values, split.stat_loops)
        for seed, model in models.items()
    }
    settings = InterpretSettings(
        units=top_units(split, 2),
        ig_steps=32,
        batch_size=2,
        deletion_seed=1,
        baseline_by_minute=baselines,
    )
    return split, models, interpret_split(models, split, None, CPU, settings)


def test_top_units_skip_special_ids_and_sort_by_frequency():
    """<PAD> and <UNK> never appear; the most frequent unit comes first."""
    split = _split()
    units = top_units(split, 3)
    counts = torch.bincount(split.evt_unit.long())
    assert 0 not in units and 1 not in units
    assert counts[units[0]] == counts[2:].max()


def test_format_mmss():
    """Game seconds print as m:ss."""
    assert format_mmss(365) == "6:05" and format_mmss(0) == "0:00"


def test_every_table_is_filled_for_every_seed(run):
    """Each method produced rows for both models and every game."""
    split, models, out = run
    n_games = len(split.labels)
    for name in (
        "minute_occlusion",
        "channel_occlusion",
        "unit_occlusion",
        "gradients_minute",
        "gradients_channel",
        "attention_minute",
    ):
        assert set(out[name]["seed"]) == {1, 2}, name
    assert sorted(out["games"]["game"]) == list(range(n_games))
    n_channels = models[1].model.transform.n_out
    assert len(out["channel_occlusion"]) == 2 * n_games * n_channels * 2
    assert set(out["attention_events"]["seed"]) == {1, 2}
    assert set(out["unit_occlusion"]["kind"]) == {"built", "lost"}
    assert not out["gradients_channel_minute"].empty


def test_target_is_the_winner(run):
    """is_target marks the winner's stream in every table."""
    split, _, out = run
    winners = winner_index(split.labels).numpy()
    rows = out["channel_occlusion"]
    expected = winners[rows["game"].to_numpy()] == rows["player"].to_numpy()
    assert np.array_equal(rows["is_target"].to_numpy(), expected)


def test_deleting_nothing_reproduces_the_base_logit(run):
    """At fraction 0 the deletion curve is the model's own winner logit."""
    split, models, out = run
    deletion = out["deletion"]
    zero = deletion[(deletion["fraction"] == 0.0) & (deletion["method"] == "random")]
    dataset = EventSequenceDataset(split, drop_tail_frac=0.0)
    batch = collate_event_sequences(
        [dataset[i] for i in range(len(dataset))], max_events_per_slice=8
    )
    sign = player_sign(winner_index(batch["label"]))
    expected = (outcome_logits(models[1].model, batch) * sign).numpy()
    got = zero.sort_values("game")["target_logit"].to_numpy()
    assert np.allclose(got, expected, atol=1e-5)
    methods = {"occlusion", "gradients", "attention", "random"}
    assert set(deletion["method"]) == methods


def test_gradient_attributions_are_complete(run):
    """Per game, integrated gradients sum to the logit gap within 2%."""
    _, _, out = run
    check = out["gradients_check"]
    assert np.allclose(check["total"], check["gap"], rtol=0.02, atol=2e-3)


def test_report_builds_from_the_saved_tables(run, tmp_path):
    """Every figure and table is written, and examples are real games."""
    split, _, out = run
    examples = build_interpret_report(out, VOCAB, served_seed=1, out_dir=tmp_path)
    for name in (
        "importance_over_game",
        "channel_importance",
        "unit_importance",
        "deletion_curves",
        "example_games",
    ):
        assert (tmp_path / "figures" / f"{name}.pdf").exists(), name
    for name in ("channel_importance.tex", "rank_agreement.csv", "deletion_curves.csv"):
        assert (tmp_path / "tables" / name).exists(), name
    assert set(examples) == {"clear", "close", "long"}
    assert all(0 <= game < len(split.labels) for game in examples.values())


def test_explain_game_reports_moments_stats_and_units():
    """A per-player explanation has ranked moments, stats and units."""
    split = _split()
    model = _model(split, 1)
    sample = EventSequenceDataset(split, drop_tail_frac=0.0)[3]
    report = explain_game(
        model, sample, 1, top_units(split, 3), CPU, top_k=3, ig_steps=8
    )
    assert report["player"] == 1 and 0.0 < report["p_win"] < 1.0
    assert 0 < len(report["own_moments"]) <= 3
    magnitudes = [abs(m["contribution"]) for m in report["own_moments"]]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert len(report["stats"]) == 3 and ":" in report["stats"][0]["peak_start"]
    assert all(row["unit"] in VOCAB[2:] for row in report["units"])
    assert all(row["kind"] in ("built", "lost") for row in report["units"])


def test_explain_game_targets_the_coached_player():
    """Explaining the other player gives the complementary win chance."""
    split = _split()
    model = _model(split, 1)
    sample = EventSequenceDataset(split, drop_tail_frac=0.0)[2]
    units = top_units(split, 1)
    first = explain_game(model, sample, 0, units, CPU, top_k=2, ig_steps=4)
    second = explain_game(model, sample, 1, units, CPU, top_k=2, ig_steps=4)
    assert first["p_win"] + second["p_win"] == pytest.approx(1.0, abs=1e-5)
