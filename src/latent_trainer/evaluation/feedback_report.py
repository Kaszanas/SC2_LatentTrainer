"""
Assemble feedback per moment and per game from the saved analyses.

Nothing here runs the outcome model; the decoder is only queried to size the
championship flow's advice. One record per moment joins:

* **when:** the window, the calibrated win chance before and after, jump or
  drift, fight or not, seed agreement (``moments``);
* **why:** the player's top own causes and their share of the drop (Part A);
* **what to do:** the flow's top changes towards where winners of the matchup
  stand at that time, sized by decoding the path's start and end, plus the
  channels at least three of the five strategies agree on; only channels a
  player controls (no kill or loss totals, which record how fights went and
  had no real-outcome support in ``advice-outcome``);
* **what similar players did:** held-on vs dropped vs the player (Part C);
* **what it would have saved:** the recovered share of the drop (Part B);
* **confidence:** high when A's cause is among C's top three *and* C's top
  three recover at least a quarter of the drop, medium when one holds, low
  when neither holds or C abstained (then no "do this" advice is given).

Per game, the player's moments are summed up: the timeline, the total drop,
the recurring themes (stat channels named at several moments, weighted by
each moment's drop) and the biggest moment.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.advice_outcome import is_controllable
from latent_trainer.paths.adapter import is_advice_channel

RECOVER = 0.25
TOP = 3
CONSENSUS = 3
FEATURE = re.compile(r"^(t|next)(\d+):(\d\d)_(.+)$")

_RESOURCE = {"minerals": "minerals", "vespene": "gas"}
_PART = {"Army": "army", "Economy": "economy", "Technology": "tech"}
_FIXED = {
    "foodUsed": "supply used",
    "foodMade": "supply cap",
    "workersActiveCount": "workers",
    "mineralsCollectionRate": "mineral income",
    "vespeneCollectionRate": "gas income",
    "mineralsCurrent": "unspent minerals",
    "vespeneCurrent": "unspent gas",
    "pac_cycles": "action cycles",
    "pac_actions": "actions",
    "pac_latency_s": "reaction time",
    "pac_gap_s": "pause between action cycles",
    "pac_has_latency": "reaction measured",
}
_EVENT = {"started": "{} started", "finished": "{} finished", "lost": "{} lost"}


def channel_phrase(name: str) -> str:
    """
    Turn a stat channel name into plain words.

    Parameters
    ----------
    name : str
        Raw channel name (e.g. ``mineralsLostArmy``).

    Returns
    -------
    str
        E.g. ``army lost (minerals)``; unknown names are split into words.
    """
    if name in _FIXED:
        return _FIXED[name]
    match = re.match(
        r"^(minerals|vespene)(Killed|Lost|FriendlyFire|UsedCurrent|UsedInProgress|"
        r"UsedActiveForces)(Army|Economy|Technology)?$",
        name,
    )
    if match:
        resource, what, part = match.groups()
        unit = _RESOURCE[resource]
        if what == "UsedActiveForces":
            return f"army in the field ({unit})"
        thing = _PART.get(part or "", "")
        verb = {
            "Killed": f"{thing} killed",
            "Lost": f"{thing} lost",
            "FriendlyFire": f"own {thing} destroyed",
            "UsedCurrent": f"{thing} value",
            "UsedInProgress": f"{thing} in production",
        }[what]
        return f"{verb} ({unit})"
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).replace("_", " ").lower()


def item_phrase(kind: str, item: str) -> str:
    """
    Turn a Part C item into plain words.

    Parameters
    ----------
    kind : str
        ``stat`` or an event kind (``started``, ``finished``, ``lost``).
    item : str
        Channel or unit name.

    Returns
    -------
    str
        E.g. ``supply used`` or ``Probe lost``.
    """
    return channel_phrase(item) if kind == "stat" else _EVENT[kind].format(item)


def parse_feature(name: str) -> tuple[float, str] | None:
    """
    Split a decoded feature name into its game time and channel.

    Parameters
    ----------
    name : str
        ``t<mm:ss>_<channel>`` or ``next<mm:ss>_<channel>``.

    Returns
    -------
    tuple[float, str] | None
        Seconds and channel; None for other names.
    """
    match = FEATURE.match(name)
    if match is None:
        return None
    _, minutes, seconds, channel = match.groups()
    return int(minutes) * 60.0 + int(seconds), channel


def clock(seconds: float) -> str:
    """
    Format game seconds as ``m:ss``.

    Parameters
    ----------
    seconds : float
        Game seconds.

    Returns
    -------
    str
        Minutes and seconds.
    """
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def confidence(agree: bool, recovered: float, abstain: bool) -> tuple[str, str]:
    """
    Return the confidence of one moment's advice and its reason.

    Parameters
    ----------
    agree : bool
        Whether A's top cause is among C's top three differences.
    recovered : float
        Share of the drop C's top three recover (Part B); NaN if unpriced.
    abstain : bool
        Whether Part C had too few held-on or dropped players.

    Returns
    -------
    tuple[str, str]
        ``high``, ``medium`` or ``low``, and the reason.
    """
    if abstain:
        return "low", "too few similar players to compare with"
    recovers = bool(np.isfinite(recovered) and recovered >= RECOVER)
    if agree and recovers:
        return "high", "model and similar players agree, and the change recovers"
    if agree:
        return "medium", "model and similar players agree; the change recovers little"
    if recovers:
        return "medium", "the change recovers, but the model points elsewhere"
    return "low", "model and similar players disagree and the change recovers little"


def moment_key(frame: pd.DataFrame) -> pd.Series:
    """
    Return each row's moment key: game, player and start rounded to 1 ms.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``game, player, start_s``.

    Returns
    -------
    pd.Series
        Tuples, aligned with ``frame``.
    """
    return pd.Series(
        list(
            zip(
                frame["game"].astype(int),
                frame["player"].astype(int),
                frame["start_s"].astype(float).round(3),
            )
        ),
        index=frame.index,
    )


def own_causes(causes: pd.DataFrame, n: int = TOP) -> pd.DataFrame:
    """
    Return each moment's top own advice channels by share of the drop (Part A).

    Parameters
    ----------
    causes : pd.DataFrame
        Part A ``causes.parquet``.
    n : int
        Channels kept, by default 3.

    Returns
    -------
    pd.DataFrame
        ``sample_idx, rank, channel, share``.
    """
    own = causes[(causes["kind"] == "channel") & (causes["role"] == "own")]
    own = own[own["name"].map(is_advice_channel)]
    own = own.sort_values(["sample_idx", "share"], ascending=[True, False])
    top = own.groupby("sample_idx").head(n).copy()
    top["rank"] = top.groupby("sample_idx").cumcount()
    return top.rename(columns={"name": "channel"})[
        ["sample_idx", "rank", "channel", "share"]
    ]


def can_advise(channel: str) -> bool:
    """
    Tell whether a channel may be offered as something to do.

    Parameters
    ----------
    channel : str
        Stat channel name.

    Returns
    -------
    bool
        An advice channel that the player controls (not a kill or loss total).
    """
    return is_advice_channel(channel) and is_controllable(channel)


def top_features(names: str, n: int = TOP) -> list[tuple[float, str]]:
    """
    Return the first ``n`` distinct channels a player can act on, by rank.

    Parameters
    ----------
    names : str
        ``|``-joined ranked feature names (``top_k_features_weighted``).
    n : int
        Channels kept, by default 3.

    Returns
    -------
    list[tuple[float, str]]
        ``(seconds, channel)``, most important first; a channel appears once,
        at its highest-ranked time.
    """
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    for name in str(names).split("|"):
        parsed = parse_feature(name)
        if parsed is None or parsed[1] in seen or not can_advise(parsed[1]):
            continue
        seen.add(parsed[1])
        out.append(parsed)
        if len(out) == n:
            break
    return out


def consensus_channels(runs: pd.DataFrame, minimum: int = CONSENSUS) -> pd.Series:
    """
    Return the channels in the top features of at least ``minimum`` strategies.

    Parameters
    ----------
    runs : pd.DataFrame
        ``runs.csv`` of a strategy run (``sample_idx, method_name,
        top_k_features_weighted``).
    minimum : int
        Strategies that must agree, by default 3.

    Returns
    -------
    pd.Series
        Per ``sample_idx``, the agreed channels, most frequent first.
    """
    out = {}
    for sample, part in runs.groupby("sample_idx"):
        counts: Counter[str] = Counter()
        for names in part["top_k_features_weighted"].dropna():
            channels = set()
            for name in str(names).split("|"):
                parsed = parse_feature(name)
                if parsed is not None and can_advise(parsed[1]):
                    channels.add(parsed[1])
            # Sorted: ties keep a fixed order across runs (string hashes vary).
            counts.update(sorted(channels))
        out[sample] = [c for c, k in counts.most_common() if k >= minimum]
    return pd.Series(out, dtype=object)


@torch.no_grad()
def decode_change(
    vae, start: np.ndarray, end: np.ndarray, seconds: list[float], race: int
) -> np.ndarray:
    """
    Return the decoded values of a path's end minus its start at given times.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    start, end : np.ndarray
        ``[D]`` latents.
    seconds : list[float]
        Game times to decode at.
    race : int
        Race id of the player.

    Returns
    -------
    np.ndarray
        ``[len(seconds), C_kept]`` raw-unit change.
    """
    device = next(vae.parameters()).device
    z = torch.as_tensor(np.stack([start, end]), dtype=torch.float32, device=device)
    times = torch.as_tensor(seconds, dtype=torch.float32, device=device)
    races = torch.full((2,), int(race), device=device)
    scaled = vae.decode(z, times.expand(2, -1), races)
    raw = vae.transform.inverse(scaled).double().cpu().numpy()
    return raw[1] - raw[0]


def flow_advice(
    vae,
    results: list,
    race_of: pd.Series,
    kept: list[str],
    method: str = "neural_flow",
    n: int = TOP,
) -> pd.DataFrame:
    """
    Return one strategy's top changes per moment, sized in raw units.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    results : list
        ``PathRunResult`` objects of the strategy run.
    race_of : pd.Series
        Race id per strategy-run ``sample_idx``.
    kept : list[str]
        Decoded channel names (``vae.transform.output_names``).
    method : str
        Strategy used for the advice, by default the championship flow.
    n : int
        Changes kept, by default 3.

    Returns
    -------
    pd.DataFrame
        ``sample_idx, rank, channel, time_s, change`` (end minus start, at
        the feature's time), keyed by the strategy run's ``sample_idx``.
    """
    rows = []
    for result in results:
        if result.method_name != method or result.error is not None:
            continue
        top = top_features("|".join(result.top_k_features_weighted), n)
        if not top:
            continue
        change = decode_change(
            vae,
            result.path_z[0],
            result.path_z[-1],
            [seconds for seconds, _ in top],
            int(race_of[result.sample_idx]),
        )
        for rank, (seconds, channel) in enumerate(top):
            rows.append(
                {
                    "sample_idx": int(result.sample_idx),
                    "rank": rank,
                    "channel": channel,
                    "time_s": seconds,
                    "change": float(change[rank, kept.index(channel)]),
                }
            )
    return pd.DataFrame(rows)


def similar_items(
    c_moment: pd.Series, c_items: pd.DataFrame, n: int = TOP
) -> list[tuple[str, str, float, float, float]]:
    """
    Return Part C's top differences of one moment with the three medians.

    Parameters
    ----------
    c_moment : pd.Series
        Part C ``per_moment.csv`` row (``top_items``).
    c_items : pd.DataFrame
        Part C items of that moment.
    n : int
        Items kept, by default 3.

    Returns
    -------
    list[tuple[str, str, float, float, float]]
        ``(kind, item, held_median, dropped_median, player)``.
    """
    rows = c_items.drop_duplicates(["kind", "item"]).set_index(["kind", "item"])
    out = []
    for entry in str(c_moment["top_items"]).split("|"):
        if ":" not in entry:
            continue
        kind, item = entry.split(":", 1)
        if (kind, item) in rows.index:
            row = rows.loc[(kind, item)]
            out.append(
                (
                    kind,
                    item,
                    float(row["held_median"]),
                    float(row["dropped_median"]),
                    float(row["player"]),
                )
            )
        if len(out) == n:
            break
    return out


def build_records(
    moments: pd.DataFrame,
    a_causes: pd.DataFrame,
    a_split: pd.DataFrame,
    c_moments: pd.DataFrame,
    c_items: pd.DataFrame,
    b_moments: pd.DataFrame,
    flow: pd.DataFrame,
    consensus: pd.Series,
) -> pd.DataFrame:
    """
    Join every part into one record per moment.

    Parameters
    ----------
    moments : pd.DataFrame
        Part A's ``moments.parquet`` (the moments all parts used).
    a_causes : pd.DataFrame
        :func:`own_causes` of Part A.
    a_split : pd.DataFrame
        Part A ``per_moment.csv`` (``sample_idx, own_window_shapley``).
    c_moments, c_items : pd.DataFrame
        Part C ``per_moment.csv`` and ``items.parquet``.
    b_moments : pd.DataFrame
        Part B ``per_moment.csv`` (``sample_idx, c_top3, a_c_agree``).
    flow : pd.DataFrame
        :func:`flow_advice`, re-keyed to Part A's ``sample_idx``.
    consensus : pd.Series
        :func:`consensus_channels`, re-keyed to Part A's ``sample_idx``.

    Returns
    -------
    pd.DataFrame
        One row per moment: plain fields plus the lists ``why`` (channel,
        share), ``what_to_do`` (channel, time, change), ``consensus`` and
        ``similar`` (kind, item, held, dropped, player).

    Raises
    ------
    ValueError
        If Part C does not cover exactly Part A's moments.
    """
    if set(c_moments["sample_idx"]) != set(moments["sample_idx"]):
        raise ValueError("Part C does not cover the same moments as Part A")
    why = {
        idx: list(zip(part["channel"], part["share"]))
        for idx, part in a_causes.groupby("sample_idx")
    }
    todo = {
        idx: list(zip(part["channel"], part["time_s"], part["change"]))
        for idx, part in (flow.groupby("sample_idx") if len(flow) else [])
    }
    c = c_moments.set_index("sample_idx")
    items = {idx: part for idx, part in c_items.groupby("sample_idx")}
    b = b_moments.set_index("sample_idx")
    split = a_split.set_index("sample_idx")
    records = []
    for moment in moments.itertuples():
        idx = int(moment.sample_idx)
        abstain = bool(c.at[idx, "abstain"])
        similar = (
            [] if abstain or idx not in items else similar_items(c.loc[idx], items[idx])
        )
        priced = idx in b.index
        recovered = float(b.at[idx, "c_top3"]) if priced else float("nan")
        agree = bool(b.at[idx, "a_c_agree"]) if priced else False
        level, reason = confidence(agree, recovered, abstain)
        records.append(
            {
                "sample_idx": idx,
                "game": int(moment.game),
                "replay_id": moment.replay_id,
                "player": int(moment.player),
                "won": bool(moment.won),
                "start_s": float(moment.start_s),
                "end_s": float(moment.end_s),
                "p_start": float(moment.p_start),
                "p_end": float(moment.p_end),
                "drop": float(moment.p_start - moment.p_end),
                "kind": moment.kind,
                "fight": bool(moment.fight),
                "n_seeds": int(moment.n_seeds),
                "own_share": float(split.at[idx, "own_window_shapley"])
                if idx in split.index
                else float("nan"),
                "why": why.get(idx, []),
                "what_to_do": todo.get(idx, []),
                "consensus": list(consensus.get(idx, [])),
                "similar": similar,
                "n_similar": int(c.at[idx, "n_neighbours"]),
                "n_held": int(c.at[idx, "n_held"]),
                "n_dropped": int(c.at[idx, "n_dropped"]),
                "abstain": abstain,
                "recovered": recovered,
                "agree": agree,
                "confidence": level,
                "confidence_reason": reason,
            }
        )
    return pd.DataFrame(records)


def game_summaries(records: pd.DataFrame, n_themes: int = TOP) -> pd.DataFrame:
    """
    Sum up each player's moments in a game.

    Parameters
    ----------
    records : pd.DataFrame
        :func:`build_records`.
    n_themes : int
        Recurring themes kept, by default 3.

    Returns
    -------
    pd.DataFrame
        Per ``(game, player)``: ``replay_id, won, n_moments, total_drop``
        (sum of the moments' falls in win chance), ``biggest`` (sample_idx of
        the largest fall), ``themes`` (stat channels named by A, the flow or
        C at two or more moments, or at the only one, weighted by each
        moment's fall: ``(channel, weight, n_moments)``), ``n_high`` and
        ``sample_idxs`` in time order.
    """
    rows = []
    for (game, player), part in records.groupby(["game", "player"]):
        part = part.sort_values("start_s")
        weight: Counter[str] = Counter()
        count: Counter[str] = Counter()
        for record in part.itertuples():
            named = {channel for channel, _ in record.why}
            named |= {channel for channel, _, _ in record.what_to_do}
            named |= {item for kind, item, *_ in record.similar if kind == "stat"}
            for channel in sorted(named):
                weight[channel] += record.drop
                count[channel] += 1
        themes = [
            (channel, float(w), int(count[channel]))
            for channel, w in weight.most_common()
            if count[channel] >= 2 or len(part) == 1
        ][:n_themes]
        rows.append(
            {
                "game": int(game),
                "player": int(player),
                "replay_id": part["replay_id"].iloc[0],
                "won": bool(part["won"].iloc[0]),
                "n_moments": len(part),
                "total_drop": float(part["drop"].sum()),
                "biggest": int(part.loc[part["drop"].idxmax(), "sample_idx"]),
                "themes": themes,
                "n_high": int((part["confidence"] == "high").sum()),
                "sample_idxs": part["sample_idx"].tolist(),
            }
        )
    return pd.DataFrame(rows)


def _signed(value: float) -> str:
    """
    Format a change with its sign and a sensible precision.

    Parameters
    ----------
    value : float
        Change.

    Returns
    -------
    str
        E.g. ``+6`` or ``-0.35``.
    """
    return f"{value:+,.0f}" if abs(value) >= 10 else f"{value:+.2g}"


def _share(value: float) -> str:
    """
    Format a share of the drop; above 1 other channels pull the other way.

    Parameters
    ----------
    value : float
        Share of the drop.

    Returns
    -------
    str
        E.g. ``42%`` or ``more than all of it``.
    """
    return f"{value:.0%}" if value <= 1 else "more than all of it"


def _count(value: float) -> str:
    """
    Format an event count.

    Parameters
    ----------
    value : float
        Count (a median, so possibly a half).

    Returns
    -------
    str
        E.g. ``3`` or ``2.5``.
    """
    return f"{value:g}"


def render_moment(record: pd.Series) -> str:
    """
    Write one moment's feedback as a short paragraph.

    Parameters
    ----------
    record : pd.Series
        One row of :func:`build_records`.

    Returns
    -------
    str
        Markdown; no "do this" advice when confidence is low.
    """
    shape = "a sudden drop" if record["kind"] == "jump" else "a slow slide"
    fight = " during a fight" if record["fight"] else ""
    lines = [
        f"**{clock(record['start_s'])}-{clock(record['end_s'])}, {shape}{fight}: "
        f"your chance of winning fell from {record['p_start']:.0%} to "
        f"{record['p_end']:.0%}.**"
    ]
    if record["why"]:
        listed = ", ".join(
            f"{channel_phrase(c)} ({_share(s)})" for c, s in record["why"]
        )
        lines.append(f"The model puts the drop on {listed}.")
    level = record["confidence"]
    if level != "low" and record["what_to_do"]:
        advice = ", ".join(
            f"{channel_phrase(c)} {_signed(v)} at {clock(t)}"
            for c, t, v in record["what_to_do"]
        )
        lines.append(
            f"Towards where winners of this matchup stand at this time: {advice}."
        )
    if record["similar"]:
        parts = []
        for kind, item, h, d, y in record["similar"]:
            show = _signed if kind == "stat" else _count
            parts.append(
                f"{item_phrase(kind, item)}: held on {show(h)}, dropped {show(d)}, "
                f"you {show(y)}"
            )
        lines.append(
            f"Of {record['n_similar']} similar players, {record['n_held']} held on "
            f"and {record['n_dropped']} dropped; over the same window "
            f"({'; '.join(parts)})."
        )
    if level != "low" and np.isfinite(record["recovered"]):
        lines.append(
            "Doing what those who held on did would have kept about "
            f"{max(record['recovered'], 0.0):.0%} of what you lost."
        )
    lines.append(f"*Confidence: {level}* ({record['confidence_reason']}).")
    return " ".join(lines)


def render_game(summary: pd.Series, records: pd.DataFrame) -> str:
    """
    Write one player's game feedback: a summary, then each moment.

    Parameters
    ----------
    summary : pd.Series
        One row of :func:`game_summaries`.
    records : pd.DataFrame
        :func:`build_records`, indexed by ``sample_idx``.

    Returns
    -------
    str
        Markdown.
    """
    moments = records.loc[summary["sample_idxs"]]
    times = ", ".join(clock(t) for t in moments["start_s"])
    lines = [
        f"**Your chance of winning fell at {summary['n_moments']} moment(s) "
        f"({times}), by {summary['total_drop'] * 100:.0f} percentage points in total.**"
    ]
    if summary["themes"]:
        listed = ", ".join(
            f"{channel_phrase(c)} ({k} of {summary['n_moments']})"
            for c, _, k in summary["themes"]
        )
        lines.append(f"Recurring: {listed}.")
    biggest = records.loc[summary["biggest"]]
    lines.append(f"The biggest fall was at {clock(biggest['start_s'])}.")
    lines.append(
        f"{summary['n_high']} of {summary['n_moments']} moment(s) come with "
        "high-confidence advice."
    )
    out = [" ".join(lines), ""]
    out += [f"- {render_moment(record)}" for _, record in moments.iterrows()]
    return "\n".join(out)
