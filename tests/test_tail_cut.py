"""Tests of the tail-cut comparison (Part E): masks, bins, gate and selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from latent_trainer.evaluation.architectures import select
from latent_trainer.evaluation.tail import (
    count_within,
    head_gap,
    share_bins,
    tail_mask,
)
from latent_trainer.models.ablations import ABLATIONS


def _ticks(lengths: dict[str, int]) -> pd.DataFrame:
    """
    Build whole-game ticks for games of the given lengths.

    Parameters
    ----------
    lengths : dict[str, int]
        Ticks per replay id.

    Returns
    -------
    pd.DataFrame
        ``replay_id, tick, n_ticks, logit``.
    """
    rows = [
        {"replay_id": rid, "tick": t, "n_ticks": n, "logit": 0.1 * t}
        for rid, n in lengths.items()
        for t in range(n)
    ]
    return pd.DataFrame(rows)


def test_tail_mask_marks_ticks_after_the_kept_slices():
    """Ticks at or after the kept slices are the tail, per game."""
    ticks = _ticks({"a": 10, "b": 4})
    mask = tail_mask(ticks, {"a": 9, "b": 3}, slice_ticks=1)
    assert ticks.loc[mask, "tick"].tolist() == [9, 3]
    # Two ticks per slice: slice 4 starts at tick 8.
    mask = tail_mask(ticks, {"a": 4, "b": 2}, slice_ticks=2)
    assert ticks.loc[mask & (ticks["replay_id"] == "a"), "tick"].tolist() == [8, 9]
    assert not mask[ticks["replay_id"] == "b"].any()


def test_share_bins_cover_the_game_without_gaps():
    """Every bin is used for a 20-tick game; each holds its share of ticks."""
    ticks = _ticks({"a": 20, "b": 7})
    bins = share_bins(ticks, 10)
    a = bins[ticks["replay_id"] == "a"]
    assert sorted(set(a)) == list(range(10))
    assert np.bincount(a).tolist() == [2] * 10
    assert bins.min() >= 0 and bins.max() <= 9
    b = bins[ticks["replay_id"] == "b"]
    assert (np.diff(b) >= 0).all() and b[0] == 0 and b[-1] == 8


def test_count_within_makes_each_game_count_once():
    """n_ticks becomes the game's ticks inside the subset."""
    ticks = _ticks({"a": 10, "b": 4})
    sub = count_within(ticks[ticks["tick"] >= 8])
    assert sub.groupby("replay_id")["n_ticks"].first().to_dict() == {"a": 2}
    assert (1.0 / sub["n_ticks"]).groupby(sub["replay_id"]).sum().tolist() == [1.0]


def test_head_gap_is_zero_for_a_causal_model_and_catches_changes():
    """Equal kept ticks give 0; a changed logit is reported; a gap is an error."""
    full = _ticks({"a": 10, "b": 4})
    cut = full[full["tick"] < 3].copy()
    assert head_gap(full, cut) == 0.0
    cut.loc[cut.index[1], "logit"] += 0.5
    assert head_gap(full, cut) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        head_gap(full[full["tick"] < 2], cut)


def test_no_cut_row_is_never_served():
    """T0 cannot replace the baseline, whatever its gain."""
    assert ABLATIONS["T0"]["servable"] is False
    summary = pd.DataFrame(
        [
            {
                "row": "A1",
                "servable": True,
                "auc_diff": 0.0,
                "auc_diff_low": 0.0,
                "ece_diff": 0.0,
            },
            {
                "row": "T0",
                "servable": False,
                "auc_diff": 0.1,
                "auc_diff_low": 0.05,
                "ece_diff": 0.0,
            },
        ]
    )
    selection = select(summary)
    assert selection["served"] == "A1"
    assert selection["checks"]["T0"]["servable"] is False
