"""Tests for pricing the alternatives at a moment (Part B)."""

import numpy as np
import pytest
import torch

from latent_trainer.evaluation.moment_pricing import ramp_channels, recovered_share


def _item() -> dict:
    loops = torch.tensor([100, 200, 300, 400, 500])
    values = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    stream = {"stat_loops": loops, "stat_values": values}
    return {"players": [stream, dict(stream)], "label": torch.tensor(1)}


def test_ramp_rewrites_only_the_window_rows_of_one_channel_and_player():
    """Inside the window: start value plus a linear share of the change."""
    item = _item()
    edited = ramp_channels(item, 0, {1: 10.0}, start_loop=200, end_loop=400)
    new = edited["players"][0]["stat_values"]
    old = item["players"][0]["stat_values"]
    start = old[1, 1]  # loop 200, the last row at or before the start
    torch.testing.assert_close(new[2, 1], start + 5.0)  # half the window
    torch.testing.assert_close(new[3, 1], start + 10.0)  # the end
    unchanged = torch.ones_like(new, dtype=torch.bool)
    unchanged[2:4, 1] = False
    torch.testing.assert_close(new[unchanged], old[unchanged])
    assert edited["players"][1] is item["players"][1]
    torch.testing.assert_close(item["players"][0]["stat_values"], old)


def test_no_change_and_no_start_row_leave_the_item_alone():
    """Nothing to change, or nothing before the window: same item."""
    item = _item()
    assert ramp_channels(item, 0, {}, 200, 400) is item
    assert ramp_channels(item, 0, {1: 5.0}, 50, 400) is item


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_recovered_share_is_one_when_the_drop_is_gone_and_zero_when_unchanged(sign):
    """Both players: removing the drop scores 1, matching the own ramp 0."""
    start = 0.5
    own = start - sign * 1.0  # a drop of 1 logit in the player's frame
    edited = np.array([start, own, start - sign * 0.5])
    np.testing.assert_allclose(recovered_share(sign, start, own, edited), [1, 0, 0.5])
    no_drop = recovered_share(sign, start, start + sign, np.array([0.0]))
    assert np.isnan(no_drop).all()
