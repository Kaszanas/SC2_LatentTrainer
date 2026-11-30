"""
The paper's path comparison on the causal event model at one anchor time.

The flat model charts a path from a loser's whole-game latent. Here the start is
the loser's latent at the anchor tick ``t`` (the last tick at or before the
anchor), from validation games still running at ``t``. Where winning lies comes
from training games at the same tick and of the same matchup: a winner's
latent counts as a target when the winner played the loser's race and beat the
opponent's race. Everything after that (strategies, three-signal feedback,
metrics, tables) is the paper's code, through :class:`EventRunContext`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.neighbors import KernelDensity

from latent_trainer.evaluation.predict import _loader, load_event_model
from latent_trainer.features.data_utils import collate_event_sequences, load_event_cache
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import at_ticks, last_pair_tick
from latent_trainer.paths.adapter import (
    EventPathModel,
    anchor_rank_scale,
    decode_grid,
    grid_feature_names,
    is_advice_channel,
)
from latent_trainer.paths.compare.results import (
    ComparisonReport,
    MethodSpec,
    PathRunResult,
)
from latent_trainer.paths.compare.runners import run_method

# Winners needed in a matchup before its losers are analysed (the linear
# strategies average the 50 winners whose beaten opponent is closest).
MIN_BANK = 50
KDE_BANDWIDTH = 0.5
# A channel is constant at the anchor (never ranked) above this share at one value.
MAX_SHARE = 0.99


@dataclass
class AnchorLatents:
    """
    Both players' latents at an anchor tick, for the games running at it.

    Parameters
    ----------
    dataset : EventSequenceDataset
        The split cropped at the anchor; row ``i`` is ``dataset[i]``.
    mu : torch.Tensor
        Posterior means at the anchor tick, ``[N, 2, D]``.
    labels : np.ndarray
        ``[N]``; 1 = player 1 won.
    race : np.ndarray
        Race id per player, ``[N, 2]``.
    """

    dataset: EventSequenceDataset
    mu: torch.Tensor
    labels: np.ndarray
    race: np.ndarray


@torch.no_grad()
def encode_at_anchor(
    model,
    split: EventSplit,
    anchor_s: float,
    device: torch.device,
    batch_size: int = 32,
) -> AnchorLatents:
    """
    Encode every game of a split that runs until the anchor, cropped there.

    The model is causal, so the latent at the crop's last tick equals the
    whole game's latent at that tick.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model, in eval mode on ``device``.
    split : EventSplit
        Split to encode.
    anchor_s : float
        Anchor in game seconds.
    device : torch.device
        Device of the model.
    batch_size : int
        Games per batch, by default 32.

    Returns
    -------
    AnchorLatents
        Latents of the games whose horizon reaches the anchor.
    """
    dataset, loader = _loader(model, split, crop_s=anchor_s, batch_size=batch_size)
    mus, labels, races = [], [], []
    for cpu_batch in loader:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        mu, _ = model.model.encode(batch)
        mus.append(at_ticks(mu, last_pair_tick(batch)).float())
        labels.append(cpu_batch["label"].numpy())
        races.append(cpu_batch["race"].numpy())
    return AnchorLatents(
        dataset=dataset,
        mu=torch.cat(mus),
        labels=np.concatenate(labels),
        race=np.concatenate(races),
    )


def values_at(
    split: EventSplit, replays: np.ndarray, loops: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    """
    Return every reference player's raw stats at the grid loops.

    Each player's value at a loop is their last tick at or before it.

    Parameters
    ----------
    split : EventSplit
        Split holding the reference games.
    replays : np.ndarray
        Replay indices of the reference games in ``split``.
    loops : np.ndarray
        Grid loops, ``[T]``.
    keep : np.ndarray
        Raw channel indices the model keeps, ``[C]``.

    Returns
    -------
    np.ndarray
        ``[2 * len(replays), T, C]`` float64; NaN before a player's first tick.
    """
    offsets = split.stat_offsets.numpy()
    stat_loops = split.stat_loops.numpy()
    values = split.stat_values.numpy()[:, keep]
    rows = []
    for replay in replays:
        for player in (0, 1):
            start, end = offsets[2 * replay + player], offsets[2 * replay + player + 1]
            at = np.searchsorted(stat_loops[start:end], loops, side="right") - 1
            picked = values[start + np.clip(at, 0, None)].astype(np.float64)
            picked[at < 0] = np.nan
            rows.append(picked)
    return np.stack(rows)


def feature_scale(values: np.ndarray) -> np.ndarray:
    """
    Return the raw-unit std of each decoded feature over reference players.

    Parameters
    ----------
    values : np.ndarray
        Output of :func:`values_at`, ``[M, T, C]``.

    Returns
    -------
    np.ndarray
        Std per (time, channel), time-major, ``[T * C]``; ``inf`` where the
        reference games never vary (or have no value), so such a feature is
        never ranked as feedback or counted as changed.
    """
    std = np.nanstd(values, axis=0)  # [T, C]
    # A feature no reference game varies on is never ranked or counted:
    std[~(std > 0)] = np.inf
    return std.reshape(-1)


def unranked_channels(
    anchor_values: np.ndarray, channels: list[str], max_share: float = MAX_SHARE
) -> dict[str, str]:
    """
    Return the channels never ranked as feedback at an anchor, with the reason.

    A channel is left out when it is not advice (:func:`is_advice_channel`) or
    when at least ``max_share`` of the reference players share one value at
    the anchor tick (a constant channel: any decoded change is noise).

    Parameters
    ----------
    anchor_values : np.ndarray
        Reference players' raw stats at the anchor tick, ``[M, C]``.
    channels : list[str]
        Channel names, length ``C``.
    max_share : float
        Largest share of players at one value a ranked channel may have, by
        default 0.99.

    Returns
    -------
    dict[str, str]
        Channel name to reason, in channel order.
    """
    unranked = {}
    for column, name in enumerate(channels):
        if not is_advice_channel(name):
            unranked[name] = "not advice"
            continue
        present = anchor_values[:, column]
        present = present[~np.isnan(present)]
        _, counts = np.unique(present, return_counts=True)
        share = counts.max() / len(present) if len(present) else 1.0
        if share >= max_share:
            unranked[name] = f"constant at the anchor ({share:.1%} share one value)"
    return unranked


@dataclass
class MatchupBank:
    """
    Reference winners of one matchup at the anchor tick.

    Parameters
    ----------
    win : torch.Tensor
        Winners' latents, ``[M, D]``.
    loss : torch.Tensor
        Latent of the opponent each winner beat, ``[M, D]``.
    kde : KernelDensity
        Fitted to ``win``'s supervised dims.
    """

    win: torch.Tensor
    loss: torch.Tensor
    kde: KernelDensity


def matchup_banks(
    reference: AnchorLatents, supervised_dim: int
) -> dict[tuple[int, int], MatchupBank]:
    """
    Group the reference winners by (winner's race, beaten opponent's race).

    Parameters
    ----------
    reference : AnchorLatents
        Training games at the anchor.
    supervised_dim : int
        Supervised dims the KDE is fitted on.

    Returns
    -------
    dict[tuple[int, int], MatchupBank]
        One bank per matchup seen.
    """
    rows = np.arange(len(reference.labels))
    winner = np.where(reference.labels == 1, 0, 1)
    win = reference.mu[rows, winner]
    loss = reference.mu[rows, 1 - winner]
    win_race = reference.race[rows, winner]
    loss_race = reference.race[rows, 1 - winner]
    banks = {}
    for key in sorted(set(zip(win_race.tolist(), loss_race.tolist()))):
        members = torch.as_tensor(
            np.flatnonzero((win_race == key[0]) & (loss_race == key[1])),
            device=win.device,
        )
        kde = KernelDensity(kernel="gaussian", bandwidth=KDE_BANDWIDTH)
        kde.fit(win[members, :supervised_dim].cpu().numpy())
        banks[key] = MatchupBank(win=win[members], loss=loss[members], kde=kde)
    return banks


@dataclass
class EventRunContext:
    """
    One analysed loser at the anchor, as ``paths.compare.runners`` needs it.

    Parameters
    ----------
    chosen : int
        Row of the game in the analysed :class:`AnchorLatents`.
    player_idx : int
        The losing player, 0 or 1.
    sample_z : torch.Tensor
        Their latent at the anchor tick, ``[D]``.
    opponent_z : torch.Tensor
        The winner's latent at the anchor tick, ``[D]``.
    model : EventPathModel
        Scoring, decoding and re-encoding for the loser.
    """

    chosen: int
    player_idx: int
    sample_z: torch.Tensor
    opponent_z: torch.Tensor
    model: EventPathModel


def run_event_comparison(
    *,
    checkpoint: Path,
    cache_path: Path,
    anchor_s: float,
    method_specs: Sequence[MethodSpec],
    n_samples: int,
    n_steps: int,
    top_k: int,
    seed: int,
    device: torch.device,
) -> tuple[ComparisonReport, list[dict], dict[str, str]]:
    """
    Run the paper's path methods on validation losers at one anchor time.

    Parameters
    ----------
    checkpoint : Path
        Event model checkpoint.
    cache_path : Path
        ``events`` cache (validation: analysed games; train: reference).
    anchor_s : float
        Anchor in game seconds.
    method_specs : Sequence[MethodSpec]
        Methods to run (``neural_flow`` is not supported).
    n_samples : int
        Losers to analyse; 0 uses all eligible.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    seed : int
        Seed of the sample selection.
    device : torch.device
        Device for the model.

    Returns
    -------
    tuple[ComparisonReport, list[dict], dict[str, str]]
        The report (``sample_idx`` is the row in the validation games at the
        anchor), one record per analysed game (row, replay index, loser,
        races), and the channels never ranked as feedback with the reason.

    Raises
    ------
    ValueError
        If a method needs a flow model.
    """
    if any(spec.requires_flow_checkpoint for spec in method_specs):
        raise ValueError("neural_flow is not available for the event model yet")

    model = load_event_model(checkpoint, device)
    vae = model.model
    bundle = load_event_cache(cache_path)

    print(f"Encoding games at {anchor_s:g} s...")
    reference = encode_at_anchor(model, bundle.train, anchor_s, device)
    analysed = encode_at_anchor(model, bundle.val, anchor_s, device)
    banks = matchup_banks(reference, vae.supervised_dim)
    print(
        f"  train: {len(reference.labels)} games, "
        f"val: {len(analysed.labels)} games at the anchor"
    )

    loops = decode_grid(anchor_s)
    channels = list(vae.transform.output_names)
    names = grid_feature_names(loops, channels)
    values = values_at(
        bundle.train,
        reference.dataset.replay_indices.numpy(),
        loops,
        vae.transform.keep_index.cpu().numpy(),
    )
    scale = feature_scale(values)
    unranked = unranked_channels(values[:, -2], channels)  # -2: the anchor tick
    rank = anchor_rank_scale(
        scale, len(loops), np.array([name in unranked for name in channels])
    )
    print(f"  never ranked as feedback: {len(unranked)} of {len(channels)} channels")
    grid_loops = torch.as_tensor(loops, device=device)

    # Losers whose matchup has enough reference winners:
    loser = analysed.labels.astype(int)  # label 1: player 1 won, player 2 lost
    rows = np.arange(len(loser))
    matchup = list(
        zip(
            analysed.race[rows, loser].tolist(), analysed.race[rows, 1 - loser].tolist()
        )
    )
    eligible = [
        row
        for row in rows
        if matchup[row] in banks and len(banks[matchup[row]].win) >= MIN_BANK
    ]
    if n_samples and n_samples < len(eligible):
        rng = np.random.default_rng(seed)
        eligible = sorted(rng.choice(eligible, size=n_samples, replace=False).tolist())
    print(f"  analysing {len(eligible)} losers x {len(method_specs)} methods")

    collate = functools.partial(
        collate_event_sequences,
        max_events_per_slice=model.hparams["data_config"]["max_events_per_slice"],
    )
    results: list[PathRunResult] = []
    records = []
    for count, row in enumerate(eligible, start=1):
        row = int(row)
        player = int(loser[row])
        path_model = EventPathModel(
            vae=vae,
            opponent_z=analysed.mu[row, 1 - player],
            player_idx=player,
            race=int(analysed.race[row, player]),
            grid_loops=grid_loops,
            names=names,
            scale=scale,
            rank=rank,
            game=analysed.dataset[row],
            collate=collate,
        )
        ctx = EventRunContext(
            chosen=row,
            player_idx=player,
            sample_z=analysed.mu[row, player],
            opponent_z=analysed.mu[row, 1 - player],
            model=path_model,
        )
        bank = banks[matchup[row]]
        for spec in method_specs:
            result = run_method(
                spec=spec,
                ctx=ctx,
                n_steps=n_steps,
                top_k=top_k,
                flow_model=None,
                win_latents=bank.win,
                loss_latents=bank.loss,
                all_latents=bank.win,
                win_kde=bank.kde,
            )
            results.append(result)
            if result.error is not None and count == 1:
                print(f"  [first failure, {spec.name}]\n{result.error}")
        records.append(
            {
                "sample_idx": row,
                "replay_index": int(analysed.dataset.replay_indices[row]),
                "loser": player,
                "loser_race": matchup[row][0],
                "opponent_race": matchup[row][1],
                "bank_size": len(bank.win),
            }
        )
        if count % 25 == 0 or count == len(eligible):
            print(f"  [{count}/{len(eligible)}]")

    report = ComparisonReport(
        n_samples_requested=n_samples,
        n_samples_evaluated=len(eligible),
        methods=tuple(method_specs),
        results=tuple(results),
        seed=seed,
        model_path=checkpoint,
        dataset_path=cache_path,
    )
    return report, records, unranked
