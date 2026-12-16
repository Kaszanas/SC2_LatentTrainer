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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.neighbors import KernelDensity

from latent_trainer.evaluation.predict import _loader, load_event_model
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import RACE_IDS
from latent_trainer.features.type import (
    EventDataBundle,
    EventSequenceDataset,
    EventSplit,
)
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
from latent_trainer.paths.flow import ConditionedFlow, LitOTFlowMatching
from latent_trainer.paths.flow_event import matchup_id
from latent_trainer.paths.latents import TickLatents, at_cutoff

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
    target_p : float | None
        Median P(win) of the winners against the opponents they beat: what
        championship players reach here (set by :func:`prepare_anchor`).
    bandwidth : float | None
        Scott's-rule KDE bandwidth of the winners' supervised dims (set by
        :func:`prepare_anchor`).
    """

    win: torch.Tensor
    loss: torch.Tensor
    kde: KernelDensity
    target_p: float | None = None
    bandwidth: float | None = None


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
class ReferenceStates:
    """
    Training games' states at an anchor: what the banks and scales are built from.

    Parameters
    ----------
    mu : torch.Tensor
        Both players' latents at the anchor tick, ``[N, 2, D]``.
    labels : np.ndarray
        ``[N]``; 1 = player 1 won.
    race : np.ndarray
        Race id per player, ``[N, 2]``.
    replay_indices : np.ndarray
        Replay index of each game in the training split, ``[N]``.
    """

    mu: torch.Tensor
    labels: np.ndarray
    race: np.ndarray
    replay_indices: np.ndarray

    @classmethod
    def from_anchor(cls, latents: AnchorLatents) -> ReferenceStates:
        """
        Take the states of games encoded at the anchor.

        Parameters
        ----------
        latents : AnchorLatents
            Output of :func:`encode_at_anchor`.

        Returns
        -------
        ReferenceStates
            The same states.
        """
        return cls(
            mu=latents.mu,
            labels=latents.labels,
            race=latents.race,
            replay_indices=latents.dataset.replay_indices.numpy(),
        )

    @classmethod
    def from_export(
        cls, latents: TickLatents, anchor_s: float, device: torch.device
    ) -> ReferenceStates:
        """
        Take the states at the anchor from the exported per-tick latents.

        :func:`~latent_trainer.paths.latents.at_cutoff` picks the games and
        ticks :func:`encode_at_anchor` would (the model is causal), so no
        training game is encoded again; values are the export's (float16).

        Parameters
        ----------
        latents : TickLatents
            Exported training latents.
        anchor_s : float
            Anchor in game seconds.
        device : torch.device
            Device of the latents.

        Returns
        -------
        ReferenceStates
            States of the games running at the anchor, in replay order.
        """
        rows = at_cutoff(latents.meta, anchor_s)
        meta = latents.meta.iloc[rows]
        race = np.stack(
            [meta[f"race_{p}"].map(RACE_IDS).to_numpy() for p in (0, 1)], axis=1
        )
        return cls(
            mu=torch.as_tensor(latents.mu[rows], device=device),
            labels=meta["label"].to_numpy(),
            race=race.astype(np.int64),
            replay_indices=meta["game"].to_numpy(),
        )


@dataclass
class AnchorSetup:
    """
    Everything the path methods need at one anchor time, shared by its games.

    Parameters
    ----------
    anchor_s : float
        Anchor in game seconds.
    banks : dict[tuple[int, int], MatchupBank]
        Reference winners per (winner race, beaten opponent race).
    grid_loops : torch.Tensor
        Decoded game loops, ``[T]``.
    channels : list[str]
        Decoded channel names.
    names : list[str]
        Names of the ``T * C`` decoded features.
    scale : np.ndarray
        Raw-unit std of each decoded feature over the reference players.
    rank : np.ndarray
        Scale feedback is ranked in.
    unranked : dict[str, str]
        Channels never ranked as feedback here, with the reason.
    min_bank : int
        Reference winners a matchup needs, by default ``MIN_BANK``.
    """

    anchor_s: float
    banks: dict[tuple[int, int], MatchupBank]
    grid_loops: torch.Tensor
    channels: list[str]
    names: list[str]
    scale: np.ndarray
    rank: np.ndarray
    unranked: dict[str, str]
    min_bank: int = MIN_BANK

    def bank_for(
        self, analysed: AnchorLatents, row: int, player: int
    ) -> MatchupBank | None:
        """
        Return the reference bank of a player's matchup, if it is large enough.

        Parameters
        ----------
        analysed : AnchorLatents
            Analysed games at this anchor.
        row : int
            Game row.
        player : int
            Analysed player.

        Returns
        -------
        MatchupBank | None
            The bank of (player's race, opponent's race), or None when it has
            fewer than ``min_bank`` winners.
        """
        key = (int(analysed.race[row, player]), int(analysed.race[row, 1 - player]))
        bank = self.banks.get(key)
        return bank if bank is not None and len(bank.win) >= self.min_bank else None


@torch.no_grad()
def winner_target(vae, bank: MatchupBank) -> None:
    """
    Set what a bank's winners reach: their median P(win) and a KDE bandwidth.

    The P(win) of each winner is the outcome head on (winner, the opponent
    they beat), so the target is opponent-aware like every other score. The
    bandwidth follows Scott's rule on the winners' supervised dims.

    Parameters
    ----------
    vae : suEventGuidedVAE
        The model's VAE.
    bank : MatchupBank
        Bank to fill in place.
    """
    pairs = torch.stack([bank.win, bank.loss], dim=1).float()
    p_win = torch.sigmoid(vae.cls(pairs)[..., 0])
    bank.target_p = float(p_win.median())
    sup = bank.win[:, : vae.supervised_dim].float()
    n, d = sup.shape
    bank.bandwidth = float(sup.std(dim=0).mean()) * n ** (-1.0 / (d + 4))


def gradient_ascent_for(spec: MethodSpec, bank: MatchupBank) -> MethodSpec:
    """
    Fit a gradient- or coordinate-ascent spec to a bank (the winners' target).

    With ``target: "winners"`` the ascent stops at the median P(win) of
    championship players in this situation (checked every step, quietly)
    instead of a fixed 0.95, and its density uses the bank's bandwidth.
    Other specs are returned unchanged.

    Parameters
    ----------
    spec : MethodSpec
        Method to run.
    bank : MatchupBank
        Reference bank of the analysed player.

    Returns
    -------
    MethodSpec
        The spec to run for this player.
    """
    climbs = spec.strategy in ("gradient_ascent", "coordinate_ascent")
    if not climbs or spec.params.get("target") != "winners":
        return spec
    params = {
        **spec.params,
        "convergence_threshold": bank.target_p,
        "kde_bandwidth": bank.bandwidth,
        "check_every": 1,
        "verbose": False,
    }
    return MethodSpec(
        name=spec.name,
        display_name=spec.display_name,
        strategy=spec.strategy,
        params=params,
        requires_flow_checkpoint=spec.requires_flow_checkpoint,
    )


def prepare_anchor(
    vae,
    train: EventSplit,
    reference: ReferenceStates,
    anchor_s: float,
    device: torch.device,
) -> AnchorSetup:
    """
    Build the banks, decode grid and feature scales of one anchor time.

    Parameters
    ----------
    vae : suEventGuidedVAE
        The model's VAE.
    train : EventSplit
        Training split (raw stats of the reference games).
    reference : ReferenceStates
        Training games' states at the anchor.
    anchor_s : float
        Anchor in game seconds.
    device : torch.device
        Device of the model.

    Returns
    -------
    AnchorSetup
        The shared setup.
    """
    banks = matchup_banks(reference, vae.supervised_dim)
    for bank in banks.values():
        winner_target(vae, bank)
    loops = decode_grid(anchor_s)
    channels = list(vae.transform.output_names)
    values = values_at(
        train,
        reference.replay_indices,
        loops,
        vae.transform.keep_index.cpu().numpy(),
    )
    scale = feature_scale(values)
    unranked = unranked_channels(values[:, -2], channels)  # -2: the anchor tick
    rank = anchor_rank_scale(
        scale, len(loops), np.array([name in unranked for name in channels])
    )
    return AnchorSetup(
        anchor_s=anchor_s,
        banks=banks,
        grid_loops=torch.as_tensor(loops, device=device),
        channels=channels,
        names=grid_feature_names(loops, channels),
        scale=scale,
        rank=rank,
        unranked=unranked,
    )


def event_collate(model) -> Callable[[list[dict]], dict]:
    """
    Return the model's collate function (with its event cap).

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model.

    Returns
    -------
    Callable[[list[dict]], dict]
        ``collate_event_sequences`` bound to the model's cap.
    """
    return functools.partial(
        collate_event_sequences,
        max_events_per_slice=model.hparams["data_config"]["max_events_per_slice"],
    )


def analyse_player(
    *,
    vae,
    setup: AnchorSetup,
    analysed: AnchorLatents,
    row: int,
    player: int,
    chosen: int,
    method_specs: Sequence[MethodSpec],
    n_steps: int,
    top_k: int,
    collate: Callable[[list[dict]], dict],
    report_first_failure: bool = False,
    flow_model: LitOTFlowMatching | None = None,
) -> tuple[list[PathRunResult], MatchupBank]:
    """
    Run every path method from one player's state at the anchor.

    Parameters
    ----------
    vae : suEventGuidedVAE
        The model's VAE.
    setup : AnchorSetup
        Shared setup of the anchor.
    analysed : AnchorLatents
        Analysed games at the anchor.
    row : int
        Game row in ``analysed``.
    player : int
        Analysed player (0 = player 1); the other is the opponent.
    chosen : int
        Sample id written to every result.
    method_specs : Sequence[MethodSpec]
        Methods to run.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    collate : Callable[[list[dict]], dict]
        Output of :func:`event_collate`.
    report_first_failure : bool
        Print a method's error, by default False.
    flow_model : LitOTFlowMatching | None
        Flow for ``neural_flow``; a conditioned (championship) flow is bound
        to the anchor's game time and the player's matchup, by default None.

    Returns
    -------
    tuple[list[PathRunResult], MatchupBank]
        One result per method, and the reference bank used.

    Raises
    ------
    ValueError
        If the player's matchup bank is missing or too small.
    """
    bank = setup.bank_for(analysed, row, player)
    if bank is None:
        raise ValueError(f"no reference bank for row {row}, player {player}")
    path_model = EventPathModel(
        vae=vae,
        opponent_z=analysed.mu[row, 1 - player],
        player_idx=player,
        race=int(analysed.race[row, player]),
        grid_loops=setup.grid_loops,
        names=setup.names,
        scale=setup.scale,
        rank=setup.rank,
        game=analysed.dataset[row],
        collate=collate,
    )
    ctx = EventRunContext(
        chosen=chosen,
        player_idx=player,
        sample_z=analysed.mu[row, player],
        opponent_z=analysed.mu[row, 1 - player],
        model=path_model,
    )
    flow: LitOTFlowMatching | ConditionedFlow | None = flow_model
    if flow_model is not None and flow_model.conditional:
        flow = ConditionedFlow(
            flow_model,
            minutes=setup.anchor_s / 60.0,
            matchup=matchup_id(
                int(analysed.race[row, player]), int(analysed.race[row, 1 - player])
            ),
        )
    results = []
    earlier: dict[str, np.ndarray] = {}
    # Staircases follow their base strategy's path, so they run last:
    ordered = sorted(method_specs, key=lambda spec: spec.strategy == "staircase")
    for spec in ordered:
        result = run_method(
            spec=gradient_ascent_for(spec, bank),
            ctx=ctx,
            n_steps=n_steps,
            top_k=top_k,
            flow_model=flow,
            win_latents=bank.win,
            loss_latents=bank.loss,
            all_latents=bank.win,
            win_kde=bank.kde,
            earlier=earlier,
        )
        results.append(result)
        if result.error is None:
            earlier[spec.name] = result.path_z
        if result.error is not None and report_first_failure:
            print(f"  [first failure, {spec.name}]\n{result.error}")
    return results, bank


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
    reference: EventDataBundle,
    analysed_split: EventSplit,
    dataset_path: Path,
    anchor_s: float,
    method_specs: Sequence[MethodSpec],
    n_samples: int,
    n_steps: int,
    top_k: int,
    seed: int,
    device: torch.device,
    flow_model: LitOTFlowMatching | None = None,
) -> tuple[ComparisonReport, list[dict], dict[str, str]]:
    """
    Run the paper's path methods on the losers of analysed games at one anchor.

    Parameters
    ----------
    checkpoint : Path
        Event model checkpoint.
    reference : EventDataBundle
        Main cache; its training games are the reference winners.
    analysed_split : EventSplit
        Games whose losers are analysed (val, test or ood).
    dataset_path : Path
        Cache file recorded in the report.
    anchor_s : float
        Anchor in game seconds.
    method_specs : Sequence[MethodSpec]
        Methods to run (``neural_flow`` needs ``flow_model``).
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
    flow_model : LitOTFlowMatching | None
        Championship flow for ``neural_flow``, by default None.

    Returns
    -------
    tuple[ComparisonReport, list[dict], dict[str, str]]
        The report (``sample_idx`` is the row in the analysed games at the
        anchor), one record per analysed game (row, replay index, loser,
        races), and the channels never ranked as feedback with the reason.

    Raises
    ------
    ValueError
        If a method needs a flow model and none is given.
    """
    if flow_model is None and any(s.requires_flow_checkpoint for s in method_specs):
        raise ValueError("neural_flow needs a flow model (--flow_checkpoint)")

    model = load_event_model(checkpoint, device)
    vae = model.model

    print(f"Encoding games at {anchor_s:g} s...")
    reference_states = encode_at_anchor(model, reference.train, anchor_s, device)
    analysed = encode_at_anchor(model, analysed_split, anchor_s, device)
    setup = prepare_anchor(
        vae,
        reference.train,
        ReferenceStates.from_anchor(reference_states),
        anchor_s,
        device,
    )
    unranked = setup.unranked
    print(
        f"  train: {len(reference_states.labels)} games, "
        f"analysed: {len(analysed.labels)} games at the anchor"
    )
    print(
        f"  never ranked as feedback: {len(unranked)} of {len(setup.channels)} channels"
    )

    # Losers whose matchup has enough reference winners:
    loser = analysed.labels.astype(int)  # label 1: player 1 won, player 2 lost
    rows = np.arange(len(loser))
    eligible = [
        row
        for row in rows
        if setup.bank_for(analysed, int(row), int(loser[row])) is not None
    ]
    if n_samples and n_samples < len(eligible):
        rng = np.random.default_rng(seed)
        eligible = sorted(rng.choice(eligible, size=n_samples, replace=False).tolist())
    print(f"  analysing {len(eligible)} losers x {len(method_specs)} methods")

    collate = event_collate(model)
    results: list[PathRunResult] = []
    records = []
    for count, row in enumerate(eligible, start=1):
        row = int(row)
        player = int(loser[row])
        found, bank = analyse_player(
            vae=vae,
            setup=setup,
            analysed=analysed,
            row=row,
            player=player,
            chosen=row,
            method_specs=method_specs,
            n_steps=n_steps,
            top_k=top_k,
            collate=collate,
            report_first_failure=count == 1,
            flow_model=flow_model,
        )
        results.extend(found)
        records.append(
            {
                "sample_idx": row,
                "replay_index": int(analysed.dataset.replay_indices[row]),
                "loser": player,
                "loser_race": int(analysed.race[row, player]),
                "opponent_race": int(analysed.race[row, 1 - player]),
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
        dataset_path=dataset_path,
    )
    return report, records, unranked
