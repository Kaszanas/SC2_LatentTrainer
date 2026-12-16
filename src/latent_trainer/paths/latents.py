"""
Per-tick latents of the causal event model, exported for the latent atlas.

One whole-game pass per batch (the pass of ``evaluation.predict_ticks``) gives
both players' posterior mean at every tick both players have. The model is
causal, so the latent at tick ``t`` is the latent of the game cut at ``t``:
:func:`at_cutoff` picks the same states ``paths.event_data.encode_at_anchor``
encodes for an anchor time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.context import matchup
from latent_trainer.evaluation.predict import (
    EVAL_BATCH_SIZE,
    _loader,
    autocast_context,
)
from latent_trainer.features.event_transform import RACE_NAMES
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSplit
from latent_trainer.models.event_guided_vae import pair_mask, suEventGuidedVAE

VIEWS: tuple[str, ...] = ("supervised", "free", "pair")
# Probed but not mapped: own minus opponent free dims, what the adversary reads.
PROBE_VIEWS: tuple[str, ...] = (*VIEWS, "free_pair")


@dataclass
class TickLatents:
    """
    Both players' latents at every tick both players have.

    Parameters
    ----------
    mu : np.ndarray
        Posterior means, ``[R, 2, L]`` (float16 on disk).
    meta : pd.DataFrame
        One row per (game, tick), aligned with ``mu``: ``replay_id``, ``game``
        (replay index in the split), ``label`` (1 = player 0 won), ``tick``,
        ``loop``, ``t_s``, ``horizon_loop``, ``race_0``, ``race_1``,
        ``matchup`` and ``logit`` (player 0 wins).
    supervised_dim : int
        Leading dims the outcome head reads.
    """

    mu: np.ndarray
    meta: pd.DataFrame
    supervised_dim: int

    def save(self, stem: Path, info: dict) -> None:
        """
        Write ``<stem>.npz``, ``<stem>.parquet`` and ``<stem>.json``.

        Parameters
        ----------
        stem : Path
            Output path without suffix.
        info : dict
            Provenance written to the JSON next to the arrays.
        """
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.savez(stem.with_suffix(".npz"), mu=self.mu.astype(np.float16))
        self.meta.to_parquet(stem.with_suffix(".parquet"), index=False)
        info = {**info, "supervised_dim": self.supervised_dim, "rows": len(self.meta)}
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2))

    @classmethod
    def load(cls, stem: Path) -> TickLatents:
        """
        Read latents written by :meth:`save`.

        Parameters
        ----------
        stem : Path
            Path without suffix.

        Returns
        -------
        TickLatents
            The latents, ``mu`` as float32.
        """
        info = json.loads(stem.with_suffix(".json").read_text())
        with np.load(stem.with_suffix(".npz")) as arrays:
            mu = arrays["mu"].astype(np.float32)
        meta = pd.read_parquet(stem.with_suffix(".parquet"))
        return cls(mu=mu, meta=meta, supervised_dim=int(info["supervised_dim"]))


@torch.no_grad()
def encode_ticks(
    model,
    split: EventSplit,
    replay_ids: list[str],
    device: torch.device,
    batch_size: int = EVAL_BATCH_SIZE,
    bf16: bool = True,
) -> TickLatents:
    """
    Encode every game of a split once and keep every shared tick.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode on ``device``.
    split : EventSplit
        Split to encode.
    replay_ids : list[str]
        Replay id per replay of the split, in split order.
    device : torch.device
        Device of the model.
    batch_size : int
        Games per batch, by default 32.
    bf16 : bool
        Run under bf16 autocast on CUDA, as training did, by default True.

    Returns
    -------
    TickLatents
        One row per (game, tick both players have), games in split order.
    """
    dataset, loader = _loader(model, split, None, batch_size)
    vae = cast(suEventGuidedVAE, model.model)
    autocast = autocast_context(device, bf16)

    mus: list[np.ndarray] = []
    parts: dict[str, list[np.ndarray]] = {}

    def add(name: str, values: np.ndarray) -> None:
        parts.setdefault(name, []).append(values)

    position = 0
    for cpu_batch in loader:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        with autocast:
            mu, _ = vae.encode(batch)
        mu = mu.float()
        logits = vae.tick_logits(mu).cpu().numpy()
        mu_np = mu.cpu().numpy()  # [B, 2, S, L]

        shared = pair_mask(cpu_batch).numpy()
        loops = cpu_batch["slice_loops"][:, 0].numpy()
        labels = cpu_batch["label"].numpy()
        races = cpu_batch["race"].numpy()
        for row in range(shared.shape[0]):
            replay = int(dataset.replay_indices[position])
            position += 1
            ticks = np.flatnonzero(shared[row])
            n = len(ticks)
            mus.append(mu_np[row][:, ticks].transpose(1, 0, 2))  # [n, 2, L]
            race_0, race_1 = (RACE_NAMES[int(r)] for r in races[row])
            add("replay_id", np.full(n, replay_ids[replay], dtype=object))
            add("game", np.full(n, replay))
            add("label", np.full(n, int(labels[row])))
            add("tick", ticks)
            add("loop", loops[row, ticks].astype(np.int64))
            add("horizon_loop", np.full(n, int(dataset.horizon_loops[replay])))
            add("race_0", np.full(n, race_0, dtype=object))
            add("race_1", np.full(n, race_1, dtype=object))
            add("matchup", np.full(n, matchup(race_0, race_1), dtype=object))
            add("logit", logits[row, ticks])

    meta = pd.DataFrame(
        {name: np.concatenate(values) for name, values in parts.items()}
    )
    meta.insert(
        int(meta.columns.get_loc("loop")) + 1,
        "t_s",
        meta["loop"] / GAME_LOOPS_PER_SECOND,
    )
    return TickLatents(
        mu=np.concatenate(mus).astype(np.float32),
        meta=meta,
        supervised_dim=vae.supervised_dim,
    )


def at_cutoff(meta: pd.DataFrame, cutoff_s: float) -> np.ndarray:
    """
    Return each game's state at a game time, as a crop there sees it.

    A game counts when its horizon reaches the cutoff (the rule of a fixed
    crop); its state is its last tick at or before the cutoff.

    Parameters
    ----------
    meta : pd.DataFrame
        ``TickLatents.meta``.
    cutoff_s : float
        Game seconds.

    Returns
    -------
    np.ndarray
        Row indices into ``meta``, one per counted game, in game order.
    """
    cutoff = round(cutoff_s * GAME_LOOPS_PER_SECOND)
    inside = meta[(meta["horizon_loop"] >= cutoff) & (meta["loop"] <= cutoff)]
    if inside.empty:
        return np.zeros(0, dtype=np.int64)
    return inside.groupby("game", sort=True)["tick"].idxmax().to_numpy()


def player_states(latents: TickLatents, rows: np.ndarray) -> pd.DataFrame:
    """
    Split game rows into one row per player.

    Parameters
    ----------
    latents : TickLatents
        Exported latents.
    rows : np.ndarray
        Row indices into ``latents.meta``.

    Returns
    -------
    pd.DataFrame
        Two rows per game row (all player 0 rows first): ``row``, ``game``,
        ``player``, ``won``, ``race``, ``opp_race``, ``matchup``, ``t_s`` and
        ``own_logit`` (the player's own winning logit).
    """
    meta = latents.meta.iloc[rows].reset_index(drop=True)
    frames = []
    for player in (0, 1):
        sign = 1.0 if player == 0 else -1.0
        frames.append(
            pd.DataFrame(
                {
                    "row": rows,
                    "game": meta["game"].to_numpy(),
                    "player": player,
                    # Label 1 means player 0 won:
                    "won": meta["label"].to_numpy() == 1 - player,
                    "race": meta[f"race_{player}"].to_numpy(),
                    "opp_race": meta[f"race_{1 - player}"].to_numpy(),
                    "matchup": meta["matchup"].to_numpy(),
                    "t_s": meta["t_s"].to_numpy(),
                    "own_logit": sign * meta["logit"].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def view(latents: TickLatents, states: pd.DataFrame, name: str) -> np.ndarray:
    """
    Return one view of the player-states' latents.

    Parameters
    ----------
    latents : TickLatents
        Exported latents.
    states : pd.DataFrame
        Output of :func:`player_states`.
    name : str
        ``"supervised"`` (the dims the outcome head reads), ``"free"`` (the
        rest), ``"pair"`` (own minus opponent supervised dims) or
        ``"free_pair"`` (own minus opponent free dims).

    Returns
    -------
    np.ndarray
        ``[len(states), dims]`` float32.

    Raises
    ------
    ValueError
        If ``name`` is not a known view.
    """
    sup = latents.supervised_dim
    rows = states["row"].to_numpy()
    player = states["player"].to_numpy()
    own = latents.mu[rows, player]
    if name == "supervised":
        return own[:, :sup]
    if name == "free":
        return own[:, sup:]
    if name == "pair":
        return own[:, :sup] - latents.mu[rows, 1 - player, :sup]
    if name == "free_pair":
        return own[:, sup:] - latents.mu[rows, 1 - player, sup:]
    raise ValueError(f"unknown view {name!r}")
