"""Tests for the tail measurement (how much of a game's end records the result)."""

from types import SimpleNamespace

import numpy as np
import torch

from latent_trainer.evaluation.tail import (
    back_loops,
    collapse_tail,
    pair_games,
    tail_summary,
    values_at,
)
from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS


def _split() -> SimpleNamespace:
    """Two games; streams of 5, 4, 3 and 3 ticks; values = stream * 100 + tick."""
    lengths = [5, 4, 3, 3]
    loops, values = [], []
    for stream, n in enumerate(lengths):
        ticks = np.arange(1, n + 1)
        loops.append(ticks * TICK_INTERVAL_LOOPS)
        values.append((stream * 100 + ticks)[:, None].repeat(2, 1))
    return SimpleNamespace(
        stat_offsets=torch.tensor(np.concatenate([[0], np.cumsum(lengths)])),
        stat_loops=torch.tensor(np.concatenate(loops)),
        stat_values=torch.tensor(np.concatenate(values), dtype=torch.float32),
        labels=torch.tensor([1, 0]),
    )


def test_pair_end_is_the_shorter_stream_and_outcome_is_player_zero():
    """A game ends at the last tick both players have."""
    games = pair_games(_split())
    np.testing.assert_array_equal(
        games.end_loop, [4 * TICK_INTERVAL_LOOPS, 3 * TICK_INTERVAL_LOOPS]
    )
    np.testing.assert_array_equal(games.won0, [True, False])


def test_values_at_reads_the_last_tick_at_or_before():
    """Between ticks: the earlier one; past the end: the last one."""
    split = _split()
    np.testing.assert_allclose(
        values_at(split, 0, int(2.5 * TICK_INTERVAL_LOOPS)), [2, 2]
    )
    np.testing.assert_allclose(
        values_at(split, 1, 99 * TICK_INTERVAL_LOOPS), [104, 104]
    )


def test_share_buckets_scale_with_the_game_length():
    """A share before the end is a different number of loops per game."""
    games = pair_games(_split())
    np.testing.assert_array_equal(back_loops(games, "share", 0.5), games.end_loop // 2)
    seconds = back_loops(games, "seconds", 15.0)
    assert seconds[0] == seconds[1]


def _supply_split(p0: list[float], p1: list[float]) -> SimpleNamespace:
    """Return one game whose two streams carry the given supply per tick."""
    n = len(p0)
    loops = np.arange(1, n + 1) * TICK_INTERVAL_LOOPS
    values = np.array([p0, p1], dtype=np.float32).reshape(2 * n, 1)
    return SimpleNamespace(
        stat_offsets=torch.tensor([0, n, 2 * n]),
        stat_loops=torch.tensor(np.concatenate([loops, loops])),
        stat_values=torch.tensor(values),
        labels=torch.tensor([1]),
    )


def test_collapse_tail_counts_the_final_run_below_the_threshold():
    """Two final ticks below 80% of the peak: two ticks of tail; none: 0."""
    split = _supply_split([50, 100, 90, 70, 40], [50, 100, 75, 100, 100])
    games = pair_games(split)
    tick_s = TICK_INTERVAL_LOOPS / 22.4
    loser = collapse_tail(split, games, np.array([0]), 0, 0.8)
    np.testing.assert_allclose(loser, [2 * tick_s])
    winner = collapse_tail(split, games, np.array([1]), 0, 0.8)
    np.testing.assert_allclose(winner, [0.0])


def test_tail_summary_compares_with_the_ten_percent_rule():
    """Coverage and intact time removed follow from the tails and the rule."""
    tails = np.array([0.0, 10.0, 60.0, np.nan])
    groups = np.array(["a", "a", "a", "a"])
    rule = np.array([30.0, 30.0, 30.0, 30.0])
    row = tail_summary(tails, groups, rule).iloc[0]
    assert row["n"] == 3
    assert row["share_collapsed"] == 2 / 3
    assert row["covered_by_10pct"] == 0.5
    assert row["intact_removed_p50"] == 20.0


def test_collapse_tail_slices_measure_the_loser():
    """Player 0 lost and collapsed for two ticks; the winner's dip is ignored."""
    from latent_trainer.evaluation.tail import collapse_tail_slices

    split = _supply_split([50, 100, 90, 70, 40], [50, 100, 75, 100, 100])
    split.labels = torch.tensor([0])  # player 1 won, so player 0 lost
    assert collapse_tail_slices(split, ["foodUsed"]).tolist() == [2]
    assert collapse_tail_slices(split, ["foodUsed"], slice_ticks=4).tolist() == [1]
    split.labels = torch.tensor([1])  # now player 1 lost, and did not collapse
    assert collapse_tail_slices(split, ["foodUsed"]).tolist() == [0]
