"""Tests for matched players at a moment (Part C)."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_paths_adapter import CPU, setup  # noqa: F401  (module fixture)

from latent_trainer.features.event_transform import EVENT_TYPE_NAMES, RACE_NAMES
from latent_trainer.paths.latents import encode_ticks
from latent_trainer.paths.neighbours import (
    EVENT_KINDS,
    StateCache,
    compare_groups,
    explain_with_neighbours,
    find_neighbours,
    own_p_win,
    pair_state,
    window_events,
    window_stats,
)

KIND_TYPES = {
    kind: np.array([EVENT_TYPE_NAMES.index(n) for n in names])
    for kind, names in EVENT_KINDS.items()
}


@pytest.fixture(scope="module")
def exported(setup):  # noqa: F811
    """Export the test split's latents at every tick."""
    split, model, _ = setup
    ids = [f"pack/{i}.json" for i in range(len(split.labels))]
    return encode_ticks(model, split, ids, CPU, batch_size=5)


def test_own_win_chance_flips_for_player_one(exported):
    """Player 1's own chance is one minus player 0's."""
    rows = np.arange(5)
    p0 = own_p_win(exported, rows, np.zeros(5, int), 1.0)
    p1 = own_p_win(exported, rows, np.ones(5, int), 1.0)
    np.testing.assert_allclose(p0 + p1, 1.0)


def test_neighbours_share_the_matchup_and_run_through_the_window(exported):
    """Only sides with the same races, in games running to the end, nearest first."""
    cache = StateCache(exported)
    start_s, end_s = 40.0, 80.0
    states = cache.at(start_s)
    row, side = int(states.rows[0]), 0
    query = pair_state(exported, np.array([row]), np.array([side]))[0]
    race = exported.meta.at[row, "race_0"]
    opponent = exported.meta.at[row, "race_1"]
    found = find_neighbours(
        exported, cache, query, race, opponent, start_s, end_s, k=50
    )
    assert found["distance"].is_monotonic_increasing
    assert found["distance"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    running = set(cache.at(end_s).games.tolist())
    assert set(found["game"]) <= running
    meta = exported.meta
    for r in found.itertuples():
        assert meta.at[r.start_row, f"race_{r.player}"] == race
        assert meta.at[r.start_row, f"race_{1 - r.player}"] == opponent
    assert race in RACE_NAMES


def test_window_stats_and_events_read_the_raw_cache(setup):  # noqa: F811
    """Stat changes and event counts come straight from the split, inside the window."""
    split = setup[0]
    start_loop, end_loop = 600, 1600
    stream = 2 * 3 + 1
    first, last = int(split.stat_offsets[stream]), int(split.stat_offsets[stream + 1])
    loops = split.stat_loops[first:last].numpy()
    values = split.stat_values[first:last].numpy().astype(float)
    i0 = np.searchsorted(loops, start_loop, side="right") - 1
    i1 = np.searchsorted(loops, end_loop, side="right") - 1
    np.testing.assert_allclose(
        window_stats(split, 3, 1, start_loop, end_loop), values[i1] - values[i0]
    )
    counts = window_events(split, 3, 1, start_loop, end_loop, KIND_TYPES)
    first, last = int(split.evt_offsets[stream]), int(split.evt_offsets[stream + 1])
    evt_loops = split.evt_loops[first:last].numpy()
    types = split.evt_type[first:last].numpy()
    counted = np.isin(types, np.concatenate(list(KIND_TYPES.values())))
    inside = (evt_loops > start_loop) & (evt_loops <= end_loop)
    assert sum(counts.values()) == int((counted & inside).sum())


def test_compare_groups_places_the_player_on_the_dropped_side():
    """A player like the dropped group is flagged; a clear gap is separated."""
    rng = np.random.default_rng(0)
    held = np.stack([rng.normal(10, 1, 40), rng.normal(0, 1, 40)], axis=1)
    dropped = np.stack([rng.normal(2, 1, 40), rng.normal(0, 1, 40)], axis=1)
    table = compare_groups(
        ["workers", "noise"], held, dropped, np.array([2.5, 0.0]), rng
    ).set_index("item")
    assert table.loc["workers", "gap"] > 0
    assert table.loc["workers", "separated"] and table.loc["workers", "like_dropped"]
    assert not table.loc["noise", "separated"]


def test_explain_abstains_without_enough_of_both_groups(setup, exported):  # noqa: F811
    """Too few held-on or dropped neighbours: no answer."""
    split = setup[0]
    cache = StateCache(exported)
    moment = SimpleNamespace(sample_idx=0, game=0, player=0, start_s=40.0, end_s=80.0)
    args = (
        moment,
        exported,
        exported,
        split,
        split,
        cache,
        cache,
        [f"c{i}" for i in range(split.stat_values.shape[1])],
        [f"u{i}" for i in range(10)],
        KIND_TYPES,
        1.0,
        np.random.default_rng(0),
    )
    summary, items = explain_with_neighbours(*args, k=50, min_group=1000)
    assert summary["abstain"] and items.empty
    summary, items = explain_with_neighbours(*args, k=50, delta=0.0, min_group=1)
    if not summary["abstain"]:
        assert set(items["kind"]) <= {"stat", *EVENT_KINDS}
        assert (items["sample_idx"] == 0).all()
