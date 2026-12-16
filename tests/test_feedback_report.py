"""Tests for the per-moment and per-game feedback report."""

import numpy as np
import pandas as pd
import pytest
import torch

from latent_trainer.evaluation.feedback_report import (
    build_records,
    channel_phrase,
    confidence,
    consensus_channels,
    decode_change,
    game_summaries,
    item_phrase,
    parse_feature,
    render_game,
    render_moment,
    top_features,
)


def test_channel_and_item_phrases_read_as_plain_words():
    """Known channels map to phrases; units to event phrases."""
    assert channel_phrase("mineralsLostArmy") == "army lost (minerals)"
    assert channel_phrase("vespeneUsedInProgressTechnology") == (
        "tech in production (gas)"
    )
    assert channel_phrase("foodUsed") == "supply used"
    assert channel_phrase("someNewChannel") == "some new channel"
    assert item_phrase("lost", "Probe") == "Probe lost"
    assert item_phrase("stat", "workersActiveCount") == "workers"


def test_feature_names_split_into_time_and_channel():
    """Grid and forecast names parse; anything else does not."""
    assert parse_feature("t09:30_foodUsed") == (570.0, "foodUsed")
    assert parse_feature("next10:07_mineralsLostArmy") == (607.0, "mineralsLostArmy")
    assert parse_feature("foodUsed") is None


@pytest.mark.parametrize(
    "agree, recovered, abstain, level",
    [
        (True, 0.5, False, "high"),
        (True, 0.1, False, "medium"),
        (False, 0.5, False, "medium"),
        (False, 0.1, False, "low"),
        (True, float("nan"), False, "medium"),
        (True, 0.9, True, "low"),
    ],
)
def test_confidence_rule(agree, recovered, abstain, level):
    """High needs agreement and recovery; C abstaining is always low."""
    assert confidence(agree, recovered, abstain)[0] == level


def test_top_features_keep_controllable_channels_once_in_rank_order():
    """Fight results and non-advice channels are skipped; repeats keep the first."""
    names = "|".join(
        [
            "t05:00_mineralsLostArmy",
            "t05:00_foodUsed",
            "t04:30_foodUsed",
            "t05:00_mineralsFriendlyFireArmy",
            "next05:07_workersActiveCount",
            "t03:00_vespeneCollectionRate",
        ]
    )
    assert top_features(names, 2) == [
        (300.0, "foodUsed"),
        (307.0, "workersActiveCount"),
    ]


def test_consensus_needs_three_strategies():
    """A channel in three of the methods' top lists is agreed; in two it is not."""
    runs = pd.DataFrame(
        {
            "sample_idx": [0] * 4,
            "method_name": list("abcd"),
            "top_k_features_weighted": [
                "t01:00_foodUsed|t01:00_workersActiveCount",
                "t01:00_foodUsed|t01:00_workersActiveCount",
                "t01:00_foodUsed",
                "t01:00_mineralsLostArmy",
            ],
        }
    )
    assert consensus_channels(runs)[0] == ["foodUsed"]


class _LinearDecoder(torch.nn.Module):
    """Decode z as its first two dims at every time; identity inverse."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.transform = type("T", (), {"inverse": staticmethod(lambda x: x)})()

    def decode(self, z, seconds, race):
        """Return the first two dims of z at every queried time."""
        return z[:, None, :2].expand(-1, seconds.shape[1], -1)


def test_decoded_change_is_end_minus_start():
    """The size of the advice has the sign of the path's move."""
    change = decode_change(
        _LinearDecoder(),
        np.array([1.0, 5.0, 0.0]),
        np.array([3.0, 4.0, 9.0]),
        [10.0, 20.0],
        0,
    )
    np.testing.assert_allclose(change, [[2.0, -1.0], [2.0, -1.0]])


def _parts():
    """Return two moments of one player in one game; C abstains on the second."""
    moments = pd.DataFrame(
        {
            "sample_idx": [0, 1],
            "game": [5, 5],
            "replay_id": ["r", "r"],
            "player": [1, 1],
            "won": [False, False],
            "start_s": [200.0, 400.0],
            "end_s": [230.0, 430.0],
            "p_start": [0.6, 0.5],
            "p_end": [0.4, 0.2],
            "kind": ["jump", "drift"],
            "fight": [True, False],
            "n_seeds": [5, 4],
        }
    )
    a_causes = pd.DataFrame(
        {
            "sample_idx": [0, 0, 1],
            "rank": [0, 1, 0],
            "channel": ["foodUsed", "mineralsLostArmy", "foodUsed"],
            "share": [0.6, 1.4, 0.5],
        }
    )
    a_split = pd.DataFrame({"sample_idx": [0, 1], "own_window_shapley": [0.9, 1.0]})
    c_moments = pd.DataFrame(
        {
            "sample_idx": [0, 1],
            "abstain": [False, True],
            "n_neighbours": [100, 100],
            "n_held": [50, 60],
            "n_dropped": [20, 5],
            "top_items": ["stat:foodUsed|lost:Probe", ""],
        }
    )
    c_items = pd.DataFrame(
        {
            "sample_idx": [0, 0],
            "kind": ["stat", "lost"],
            "item": ["foodUsed", "Probe"],
            "held_median": [10.0, 0.0],
            "dropped_median": [-5.0, 2.0],
            "player": [-20.0, 3.0],
        }
    )
    b_moments = pd.DataFrame({"sample_idx": [0], "c_top3": [0.4], "a_c_agree": [True]})
    flow = pd.DataFrame(
        {
            "sample_idx": [0, 1],
            "rank": [0, 0],
            "channel": ["foodUsed", "workersActiveCount"],
            "time_s": [237.0, 437.0],
            "change": [6.0, 3.0],
        }
    )
    consensus = pd.Series({0: ["foodUsed"], 1: []}, dtype=object)
    return moments, a_causes, a_split, c_moments, c_items, b_moments, flow, consensus


def test_records_join_every_part_and_assign_confidence():
    """The first moment is high confidence; the abstained one is low."""
    records = build_records(*_parts())
    assert records["confidence"].tolist() == ["high", "low"]
    first = records.iloc[0]
    assert first["why"][0] == ("foodUsed", 0.6)
    assert first["what_to_do"] == [("foodUsed", 237.0, 6.0)]
    assert first["similar"][1] == ("lost", "Probe", 0.0, 2.0, 3.0)
    assert first["drop"] == pytest.approx(0.2)


def test_records_refuse_parts_with_other_moments():
    """Part C must cover exactly Part A's moments."""
    parts = list(_parts())
    parts[3] = parts[3].iloc[:1]
    with pytest.raises(ValueError):
        build_records(*parts)


def test_rendering_gives_advice_only_with_confidence_and_never_nan():
    """Low confidence: when and why only; text has no NaN."""
    records = build_records(*_parts())
    high, low = render_moment(records.iloc[0]), render_moment(records.iloc[1])
    assert "Towards where winners" in high and "more than all of it" in high
    assert "Towards where winners" not in low and "too few similar players" in low
    assert "nan" not in (high + low).lower()


def test_game_summary_weights_recurring_themes_by_drop():
    """Supply is named at both moments; the biggest fall is the second."""
    records = build_records(*_parts())
    games = game_summaries(records)
    assert len(games) == 1
    game = games.iloc[0]
    assert game["n_moments"] == 2 and game["biggest"] == 1
    assert game["themes"][0] == ("foodUsed", pytest.approx(0.5), 2)
    assert game["total_drop"] == pytest.approx(0.5)
    text = render_game(game, records.set_index("sample_idx", drop=False))
    assert "supply used (2 of 2)" in text and "nan" not in text.lower()
