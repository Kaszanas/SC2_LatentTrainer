"""
What the path-charting code needs from a model, for one analysed player.

The strategies, the three-signal feedback and the comparison metrics of the
paper only see latents and callables. :class:`PathModel` is that interface;
``paths.data.FlatPathModel`` implements it for the flat guided VAE (the paper)
and :class:`EventPathModel` for the causal event model, where the analysed
state is one player's latent at an anchor tick ``t``:

* scoring uses the outcome head on the pair (player, opponent) at ``t``;
* decoding queries the time-conditioned decoder on a fixed grid of game times
  up to ``t`` plus the next tick ``t + 1`` (the one-step forecast the model was
  trained on; never rolled out further);
* re-encoding puts the decoded stats back into the player's real stream up to
  ``t`` (events kept) and runs the encoder again, so the cycle error and the
  re-scored P(win) say whether the decoded advice itself moves the model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.models.event_guided_vae import (
    at_ticks,
    last_pair_tick,
    suEventGuidedVAE,
)

# Spacing of the decoded game times before the anchor.
GRID_STEP_S = 30.0


class PathModel(Protocol):
    """
    Model-side operations of path charting for one analysed player.

    Latents passed in are ``[N, D]`` or ``[N, supervised_dim]`` (strategies
    work on the supervised dims only); decoding needs the full ``D``.
    """

    @property
    def supervised_dim(self) -> int:
        """Return the number of supervised latent dims."""
        ...

    @property
    def feature_names(self) -> list[str]:
        """Return the names of the decoded features."""
        ...

    @property
    def feature_scale(self) -> np.ndarray:
        """Return each feature's raw-unit training std (the sparsity 1-sigma)."""
        ...

    @property
    def rank_scale(self) -> np.ndarray | None:
        """Return the per-feature SD feedback is ranked in; None ranks raw units."""
        ...

    @property
    def norm_mean(self) -> np.ndarray | torch.Tensor:
        """Return the offset that maps decoded features to raw units."""
        ...

    @property
    def norm_std(self) -> np.ndarray | torch.Tensor:
        """Return the scale that maps decoded features to raw units."""
        ...

    def score(self, z: torch.Tensor) -> torch.Tensor:
        """
        Return P(the analysed player wins).

        Parameters
        ----------
        z : torch.Tensor
            Player latents, ``[N, D]`` or ``[N, supervised_dim]``.

        Returns
        -------
        torch.Tensor
            Probabilities, ``[N]``.
        """
        ...

    def logit(self, z: torch.Tensor) -> torch.Tensor:
        """
        Return the analysed player's win logit.

        Parameters
        ----------
        z : torch.Tensor
            Player latents, ``[N, D]`` or ``[N, supervised_dim]``.

        Returns
        -------
        torch.Tensor
            Logits, ``[N]``.
        """
        ...

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latents to features.

        Parameters
        ----------
        z : torch.Tensor
            Full latents, ``[N, D]``.

        Returns
        -------
        torch.Tensor
            Features ``[N, F]``; ``* norm_std + norm_mean`` gives raw units.
        """
        ...

    def reencode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Encode the decoded features of each latent.

        Parameters
        ----------
        z : torch.Tensor
            Full latents, ``[N, D]``.

        Returns
        -------
        torch.Tensor
            Latents of the decoded features, ``[N, D]``.
        """
        ...


def anchor_loop(anchor_s: float) -> int:
    """
    Return the loop of the last tick at or before an anchor time.

    Parameters
    ----------
    anchor_s : float
        Anchor in game seconds.

    Returns
    -------
    int
        Tick loop ``k * TICK_INTERVAL_LOOPS``; the tick a crop at ``anchor_s``
        ends on.
    """
    cutoff = round(anchor_s * GAME_LOOPS_PER_SECOND)
    return cutoff // TICK_INTERVAL_LOOPS * TICK_INTERVAL_LOOPS


def decode_grid(anchor_s: float, step_s: float = GRID_STEP_S) -> np.ndarray:
    """
    Return the game loops decoded for an anchor.

    Parameters
    ----------
    anchor_s : float
        Anchor in game seconds.
    step_s : float
        Spacing before the anchor, by default 30 s.

    Returns
    -------
    np.ndarray
        Loops ``step, 2 * step, ... < t``, then ``t`` (the anchor tick), then
        ``t + 1 tick`` (the forecast); int64.
    """
    last = anchor_loop(anchor_s)
    step = round(step_s * GAME_LOOPS_PER_SECOND)
    before = np.arange(step, last, step, dtype=np.int64)
    return np.concatenate([before, [last, last + TICK_INTERVAL_LOOPS]])


def _clock(loop: int) -> str:
    """
    Format a game loop as ``mm:ss``.

    Parameters
    ----------
    loop : int
        Game loop.

    Returns
    -------
    str
        Game time, rounded to the second.
    """
    seconds = round(loop / GAME_LOOPS_PER_SECOND)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def grid_feature_names(loops: np.ndarray, channels: list[str]) -> list[str]:
    """
    Name the decoded features, time-major.

    Parameters
    ----------
    loops : np.ndarray
        Output of :func:`decode_grid`; the last loop is the forecast.
    channels : list[str]
        Decoded channel names.

    Returns
    -------
    list[str]
        ``t<mm:ss>_<channel>`` per time and channel; the forecast is
        ``next<mm:ss>_<channel>``.
    """
    names = []
    for i, loop in enumerate(loops):
        prefix = "next" if i == len(loops) - 1 else "t"
        names += [f"{prefix}{_clock(int(loop))}_{channel}" for channel in channels]
    return names


def is_advice_channel(name: str) -> bool:
    """
    Tell whether a channel can be offered to a player as advice.

    FriendlyFire channels (own units and buildings destroyed by oneself) are a
    side effect of other play, not a decision; ``pac_has_latency`` is a 0/1
    helper flag beside ``pac_latency_s``. The model still reads and decodes
    them; they are only never ranked as feedback.

    Parameters
    ----------
    name : str
        Stat channel name.

    Returns
    -------
    bool
        False for channels that are never ranked as feedback.
    """
    return "FriendlyFire" not in name and name != "pac_has_latency"


def anchor_rank_scale(
    scale: np.ndarray, n_times: int, unranked: np.ndarray | None = None
) -> np.ndarray:
    """
    Return each channel's anchor-tick std, repeated at every grid time.

    Ranking a change by the population's spread at its own time over-weights
    the opening, where everyone is alike (one supply at 0:30 is several SDs).
    Measuring every time of a channel against how much players differ at the
    analysed moment keeps channels of different units comparable without
    that bias.

    Parameters
    ----------
    scale : np.ndarray
        Per-feature std, time-major, ``[T * C]`` (see :func:`decode_grid`: the
        second-to-last time is the anchor, the last the forecast).
    n_times : int
        Number of grid times ``T``.
    unranked : np.ndarray | None
        Channels never ranked as feedback, ``[C]`` bool; they get an infinite
        scale at every time, by default None.

    Returns
    -------
    np.ndarray
        ``[T * C]``; the anchor row tiled over all times.
    """
    anchor = scale.reshape(n_times, -1)[-2].copy()
    if unranked is not None:
        anchor[unranked] = np.inf
    return np.tile(anchor, n_times)


@dataclass
class EventPathModel:
    """
    :class:`PathModel` of the causal event model for one player at one tick.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Trained model, in eval mode.
    opponent_z : torch.Tensor
        Opponent latent at the anchor tick, ``[D]``.
    player_idx : int
        Analysed player (0 = player 1).
    race : int
        Race id of the analysed player (conditions the decoder).
    grid_loops : torch.Tensor
        Decoded game loops, ``[T]`` (see :func:`decode_grid`).
    names : list[str]
        Names of the ``T * C`` decoded features.
    scale : np.ndarray
        Raw-unit standard deviation of each decoded feature over the reference
        games, ``[T * C]``; the 1-sigma of the sparsity count.
    rank : np.ndarray
        Scale feedback is ranked in, ``[T * C]`` (see :func:`anchor_rank_scale`).
    game : dict
        The analysed game cropped at the anchor, one ``EventSequenceDataset``
        item; used by :meth:`reencode`.
    collate : Callable[[list[dict]], dict]
        The model's ``collate_event_sequences`` (with its event cap).
    """

    vae: suEventGuidedVAE
    opponent_z: torch.Tensor
    player_idx: int
    race: int
    grid_loops: torch.Tensor
    names: list[str]
    scale: np.ndarray
    rank: np.ndarray
    game: dict
    collate: Callable[[list[dict]], dict]

    @property
    def supervised_dim(self) -> int:
        """Return the number of supervised latent dims."""
        return self.vae.supervised_dim

    @property
    def feature_names(self) -> list[str]:
        """Return the names of the decoded features."""
        return self.names

    @property
    def feature_scale(self) -> np.ndarray:
        """Return each decoded feature's raw-unit std over the reference games."""
        return self.scale

    @property
    def rank_scale(self) -> np.ndarray:
        """Return each channel's std at the anchor, the unit feedback is ranked in."""
        return self.rank

    # Decoded features are already in raw units:
    @property
    def norm_mean(self) -> np.ndarray:
        """Return 0: decoded features are raw units."""
        return np.zeros(1)

    @property
    def norm_std(self) -> np.ndarray:
        """Return 1: decoded features are raw units."""
        return np.ones(1)

    def logit(self, z: torch.Tensor) -> torch.Tensor:
        """
        Return the analysed player's win logit against the fixed opponent.

        Parameters
        ----------
        z : torch.Tensor
            Player latents, ``[N, D]`` or ``[N, supervised_dim]``.

        Returns
        -------
        torch.Tensor
            Logits, ``[N]``; positive means the analysed player wins.
        """
        sup = self.supervised_dim
        own = z.to(self.opponent_z.device)[:, :sup]
        opponent = self.opponent_z[:sup].expand(own.shape[0], -1)
        players = [own, opponent] if self.player_idx == 0 else [opponent, own]
        logit = self.vae.cls(torch.stack(players, dim=1))[:, 0]
        return logit if self.player_idx == 0 else -logit

    def score(self, z: torch.Tensor) -> torch.Tensor:
        """
        Return P(the analysed player wins) against the fixed opponent.

        Parameters
        ----------
        z : torch.Tensor
            Player latents, ``[N, D]`` or ``[N, supervised_dim]``.

        Returns
        -------
        torch.Tensor
            Probabilities, ``[N]``.
        """
        return torch.sigmoid(self.logit(z))

    def _decode_raw(self, z: torch.Tensor, loops: torch.Tensor) -> torch.Tensor:
        """
        Decode latents at game loops, in raw units.

        Parameters
        ----------
        z : torch.Tensor
            Full latents, ``[N, D]``.
        loops : torch.Tensor
            Game loops, ``[T]``.

        Returns
        -------
        torch.Tensor
            Raw kept channels, ``[N, T, C]``.
        """
        seconds = (loops.float() / GAME_LOOPS_PER_SECOND).expand(z.shape[0], -1)
        race = torch.full((z.shape[0],), self.race, device=z.device)
        scaled = self.vae.decode(z, seconds, race)
        return self.vae.transform.inverse(scaled)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latents to raw stat channels on the grid.

        Parameters
        ----------
        z : torch.Tensor
            Full latents, ``[N, D]``.

        Returns
        -------
        torch.Tensor
            Raw values, ``[N, T * C]``, ordered like :attr:`feature_names`.
        """
        z = z.to(self.grid_loops.device)
        return self._decode_raw(z, self.grid_loops).reshape(z.shape[0], -1)

    @torch.no_grad()
    def reencode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Re-encode the game with the player's stats replaced by decoded ones.

        Every stat tick of the analysed player up to the anchor gets the
        decoder's value for latent ``z`` at that tick's time; the player's
        events, the opponent's stream and channels the model drops keep their
        real values.

        Parameters
        ----------
        z : torch.Tensor
            Full latents, ``[N, D]``.

        Returns
        -------
        torch.Tensor
            The player's latent at the anchor tick for each row, ``[N, D]``.
        """
        z = z.to(self.grid_loops.device)
        # Collated afresh: some batch keys index the flattened batch, so a
        # one-game batch cannot simply be repeated.
        batch = {
            key: value.to(z.device)
            for key, value in self.collate([self.game] * z.shape[0]).items()
        }
        player = self.player_idx
        loops = batch["stat_loops"][0, player]  # [Ls]
        decoded = self._decode_raw(z, loops)  # [N, Ls, C_kept]
        values = batch["stat_values"][:, player]  # view, [N, Ls, C_raw]
        keep = self.vae.transform.keep_index
        real = values[..., keep]
        valid = batch["stat_mask"][:, player].unsqueeze(-1)
        values[..., keep] = torch.where(valid, decoded.to(real.dtype), real)

        mu, _ = self.vae.encode(batch)
        return at_ticks(mu, last_pair_tick(batch))[:, player]
