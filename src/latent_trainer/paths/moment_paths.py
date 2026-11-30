"""
The paper's path comparison started at the moments where games turned.

:mod:`latent_trainer.evaluation.moments` finds, per validation game, the
windows where a player lost ground. Here the paper's strategies start from
that player's state just before the drop: the moment's start, rounded down to
the decode grid (``GRID_STEP_S``), so it stays before the drop and moments in
one grid bucket share one reference setup (banks, decode grid, scales; see
:func:`~latent_trainer.paths.event_data.prepare_anchor`). Reference winners
come from the exported training latents at the same tick; the analysed game
is encoded cropped at the anchor, as the fixed-anchor comparison does. The
analysed player is the one who lost ground, which can be the eventual winner.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from latent_trainer.features.type import EventSplit
from latent_trainer.paths.adapter import GRID_STEP_S
from latent_trainer.paths.compare.results import MethodSpec, PathRunResult
from latent_trainer.paths.event_data import (
    MIN_BANK,
    ReferenceStates,
    analyse_player,
    encode_at_anchor,
    event_collate,
    prepare_anchor,
)
from latent_trainer.paths.latents import TickLatents

# Columns of a moment carried into the per-sample records:
MOMENT_COLUMNS: tuple[str, ...] = (
    "game",
    "replay_id",
    "player",
    "won",
    "start_s",
    "end_s",
    "duration_s",
    "p_start",
    "p_end",
    "change",
    "own_fraction",
    "kind",
    "fight",
    "n_seeds",
)
# Anchor-time bands of the breakdown, in minutes:
ANCHOR_BANDS: tuple[float, ...] = (0.0, 5.0, 10.0, math.inf)


def moment_anchor_s(start_s: np.ndarray | float) -> np.ndarray:
    """
    Round a moment's start down to the decode grid.

    Parameters
    ----------
    start_s : np.ndarray | float
        Game second the moment's change starts from.

    Returns
    -------
    np.ndarray
        Anchor in game seconds, a multiple of ``GRID_STEP_S``, never later
        than ``start_s``.
    """
    return np.floor(np.asarray(start_s, dtype=np.float64) / GRID_STEP_S) * GRID_STEP_S


def select_moments(
    moments: pd.DataFrame, model_seed: int, n_samples: int, seed: int
) -> pd.DataFrame:
    """
    Pick the moments feedback is given on: early, stable, caused by the player.

    Parameters
    ----------
    moments : pd.DataFrame
        Output of :func:`~latent_trainer.evaluation.moments.find_moments`.
    model_seed : int
        Seed of the model whose moments are used (the served one).
    n_samples : int
        Moments to keep (seeded draw); 0 keeps all.
    seed : int
        Seed of the draw.

    Returns
    -------
    pd.DataFrame
        The kept moments in game and time order, with ``anchor_s`` and a
        ``sample_idx`` (row number) added; moments anchored before the first
        grid step are left out (nothing to decode before them).
    """
    kept = moments[
        (moments["seed"] == model_seed)
        & moments["early"]
        & moments["stable"]
        & (moments["cause"] == "own")
    ].copy()
    kept["anchor_s"] = moment_anchor_s(kept["start_s"].to_numpy())
    kept = kept[kept["anchor_s"] >= GRID_STEP_S]
    if n_samples and n_samples < len(kept):
        rng = np.random.default_rng(seed)
        kept = kept.iloc[np.sort(rng.choice(len(kept), n_samples, replace=False))]
    kept = kept.sort_values(["game", "start_s"]).reset_index(drop=True)
    kept["sample_idx"] = np.arange(len(kept))
    return kept


def analyse_moments(
    *,
    model,
    train: EventSplit,
    val: EventSplit,
    train_latents: TickLatents,
    moments: pd.DataFrame,
    method_specs: Sequence[MethodSpec],
    n_steps: int,
    top_k: int,
    device: torch.device,
    min_bank: int = MIN_BANK,
) -> tuple[list[PathRunResult], list[dict], dict[float, dict[str, str]]]:
    """
    Run every path method from each moment's anchor, one grid bucket at a time.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode on ``device``.
    train : EventSplit
        Training split (raw stats of the reference games).
    val : EventSplit
        Validation split (the analysed games).
    train_latents : TickLatents
        Exported training latents of the same model.
    moments : pd.DataFrame
        Output of :func:`select_moments`.
    method_specs : Sequence[MethodSpec]
        Methods to run.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    device : torch.device
        Device of the model.
    min_bank : int
        Reference winners a matchup needs, by default ``MIN_BANK``.

    Returns
    -------
    tuple[list[PathRunResult], list[dict], dict[float, dict[str, str]]]
        Results (``sample_idx`` is the moment's), one record per analysed or
        skipped moment, and the unranked channels per anchor.

    Raises
    ------
    ValueError
        If the exported latents come from a model with another supervised dim.
    """
    vae = model.model
    if train_latents.supervised_dim != vae.supervised_dim:
        raise ValueError("exported latents do not match the model")
    collate = event_collate(model)
    results: list[PathRunResult] = []
    records: list[dict] = []
    unranked: dict[float, dict[str, str]] = {}
    buckets = sorted(moments["anchor_s"].unique())
    for count, anchor_s in enumerate(buckets, start=1):
        anchor_s = float(anchor_s)
        group = moments[moments["anchor_s"] == anchor_s]
        reference = ReferenceStates.from_export(train_latents, anchor_s, device)
        setup = prepare_anchor(vae, train, reference, anchor_s, device)
        setup.min_bank = min_bank
        unranked[anchor_s] = setup.unranked
        analysed = encode_at_anchor(model, val, anchor_s, device)
        row_of = {
            int(replay): row
            for row, replay in enumerate(analysed.dataset.replay_indices.tolist())
        }
        for moment in group.itertuples():
            record = {"sample_idx": int(moment.sample_idx), "anchor_s": anchor_s}
            record |= {column: getattr(moment, column) for column in MOMENT_COLUMNS}
            row = row_of.get(int(moment.game))
            player = int(moment.player)
            if row is None or setup.bank_for(analysed, row, player) is None:
                records.append(record | {"analysed": False, "bank_size": 0})
                continue
            found, bank = analyse_player(
                vae=vae,
                setup=setup,
                analysed=analysed,
                row=row,
                player=player,
                chosen=int(moment.sample_idx),
                method_specs=method_specs,
                n_steps=n_steps,
                top_k=top_k,
                collate=collate,
                report_first_failure=not results,
            )
            results.extend(found)
            records.append(
                record
                | {
                    "analysed": True,
                    "bank_size": len(bank.win),
                    "race": int(analysed.race[row, player]),
                    "opponent_race": int(analysed.race[row, 1 - player]),
                }
            )
        print(
            f"  [{count}/{len(buckets)}] {anchor_s / 60:.1f} min: "
            f"{len(group)} moments, {len(reference.labels)} reference games"
        )
    return results, records, unranked


def moment_breakdown(runs: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise each method's paths overall, by moment kind and by anchor time.

    Parameters
    ----------
    runs : pd.DataFrame
        One row per (sample, method) result (``sample_idx``, ``method_name``,
        ``error``, ``p_win_start``, ``p_win_gain``, ``dist_to_knn_win_end``,
        ``kde_density_end``).
    records : pd.DataFrame
        Output records of :func:`analyse_moments`.

    Returns
    -------
    pd.DataFrame
        ``group, level, method_name, n, p_win_start, p_win_gain`` (means),
        ``share_gain_positive``, ``dist_to_knn_win_end`` and
        ``kde_density_end`` (means) per group level.
    """
    merged = runs[runs["error"].isna()].merge(
        records[["sample_idx", "kind", "anchor_s", "won"]], on="sample_idx"
    )
    labels = [
        f"{low:g}-{high:g} min" if math.isfinite(high) else f"{low:g}+ min"
        for low, high in zip(ANCHOR_BANDS[:-1], ANCHOR_BANDS[1:])
    ]
    merged["anchor_band"] = pd.cut(
        merged["anchor_s"] / 60.0, list(ANCHOR_BANDS), right=False, labels=labels
    ).astype(str)
    merged["outcome"] = np.where(merged["won"], "won the game", "lost the game")
    merged["all"] = "all"
    frames = []
    for group in ("all", "kind", "anchor_band", "outcome"):
        table = (
            merged.groupby([group, "method_name"])
            .agg(
                n=("p_win_gain", "size"),
                p_win_start=("p_win_start", "mean"),
                p_win_gain=("p_win_gain", "mean"),
                share_gain_positive=("p_win_gain", lambda g: float((g > 0).mean())),
                dist_to_knn_win_end=("dist_to_knn_win_end", "mean"),
                kde_density_end=("kde_density_end", "mean"),
            )
            .reset_index()
            .rename(columns={group: "level"})
        )
        frames.append(table.assign(group=group))
    out = pd.concat(frames, ignore_index=True)
    return out[["group", *[c for c in out.columns if c != "group"]]]
