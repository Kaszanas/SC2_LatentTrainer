"""
Tables and figures of the win-probability curves (feedback probe, part 1).

Everything is computed from the saved ``curves.parquet`` of
:func:`~latent_trainer.evaluation.wpa.win_curves`, so the report can be
rebuilt without a model. Every summary is given on both scales
(probability, as WPA, and logit), and fights are measured both by army value
lost and by unit deaths, so the choice between them can be made after seeing
whether they agree.

Definitions:

* A **jump** is a step whose absolute change is in the top 1% of all steps
  (per seed and scale).
* A **fight** step has combined (both players) army value lost, or unit
  deaths, in the top 10% of the non-zero steps; a **quiet** step has no army
  value lost and no deaths. Fights are widened to the neighbouring steps (one
  step either side), since a fight's effect can land a tick late, and a quiet
  step needs quiet neighbours.
* **Concentration** is the share of a game's total absolute change that its
  top 5% of steps carry: near 1 for a step-like curve, low for drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.stats import spearmanr

from latent_trainer.analysis.eda import style
from latent_trainer.evaluation.interpret import format_mmss
from latent_trainer.evaluation.wpa import SCALES, shapley_steps

JUMP_QUANTILE = 0.99
FIGHT_QUANTILE = 0.90
TOP_SHARE = 0.05
N_BOOT = 1000
FIGHT_MEASURES: dict[str, tuple[str, str]] = {
    "army_value": ("lost_army_p0", "lost_army_p1"),
    "deaths": ("deaths_p0", "deaths_p1"),
}
PHASES: tuple[str, ...] = ("early", "mid", "late", "tail")
EXAMPLE_GROUPS: tuple[str, ...] = ("clear", "close", "comeback", "long")
LONG_GAME_S = 25 * 60.0
ROLE_COLORS: dict[str, str] = {"winner": style.NEUTRAL_COLOR, "loser": "#008a17"}


def _per_game(frame: pd.DataFrame) -> list[str]:
    """
    Return the columns that identify one curve.

    Parameters
    ----------
    frame : pd.DataFrame
        Step table, with or without ``seed``.

    Returns
    -------
    list[str]
        ``["seed", "game"]`` or ``["game"]``.
    """
    return ["seed", "game"] if "seed" in frame.columns else ["game"]


def _near(flag: pd.Series, frame: pd.DataFrame, how: str) -> pd.Series:
    """
    Widen a per-step flag to the neighbouring steps of the same game.

    Parameters
    ----------
    flag : pd.Series
        Boolean per step, aligned with ``frame`` (sorted by game and step).
    frame : pd.DataFrame
        Step table.
    how : str
        ``"any"``: true if the step or a neighbour is flagged; ``"all"``:
        true only if the step and both neighbours are (missing neighbours at
        the ends of a game count as flagged).

    Returns
    -------
    pd.Series
        The widened flag.
    """
    grouped = flag.groupby([frame[key] for key in _per_game(frame)], sort=False)
    fill = how != "any"
    before = grouped.shift(1).fillna(fill).astype(bool)
    after = grouped.shift(-1).fillna(fill).astype(bool)
    if how == "any":
        return flag | before | after
    return flag & before & after


def jump_flags(steps: pd.DataFrame) -> pd.Series:
    """
    Flag the steps whose absolute change is in the top 1% of their seed.

    Parameters
    ----------
    steps : pd.DataFrame
        Output of :func:`~latent_trainer.evaluation.wpa.shapley_steps`.

    Returns
    -------
    pd.Series
        Boolean per step; step 0 is never a jump.
    """
    size = steps["delta"].abs()
    if "seed" in steps.columns:
        threshold = size.groupby(steps["seed"]).transform(
            lambda values: values.quantile(JUMP_QUANTILE)
        )
    else:
        threshold = pd.Series(size.quantile(JUMP_QUANTILE), index=steps.index)
    return (size >= threshold) & size.notna()


def activity_flags(
    steps: pd.DataFrame, measure: str
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Fight size, fight steps and quiet steps of a step table.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table sorted by game and step.
    measure : str
        Key of :data:`FIGHT_MEASURES`.

    Returns
    -------
    tuple[pd.Series, pd.Series, pd.Series]
        Combined fight size per step, fights at or next to the step, and
        quiet steps with quiet neighbours.
    """
    first, second = FIGHT_MEASURES[measure]
    size = steps[first] + steps[second]
    threshold = size[size > 0].quantile(FIGHT_QUANTILE) if (size > 0).any() else np.inf
    fight = _near((size > 0) & (size >= threshold), steps, "any")
    quiet_step = (steps["lost_army_p0"] + steps["lost_army_p1"] == 0) & (
        steps["deaths_p0"] + steps["deaths_p1"] == 0
    )
    quiet = _near(quiet_step, steps, "all") & ~fight
    return size, fight, quiet


def noise_floor(steps: pd.DataFrame) -> pd.DataFrame:
    """
    Absolute change per step on quiet steps, steps with events and all steps.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table of one scale.

    Returns
    -------
    pd.DataFrame
        ``group, n, median, q90, q99`` of ``|delta|``.
    """
    size = steps["delta"].abs()
    no_events = steps["events_p0"] + steps["events_p1"] == 0
    no_losses = steps["lost_army_p0"] + steps["lost_army_p1"] == 0
    groups = {
        "no events, no losses": no_events & no_losses,
        "with events or losses": ~(no_events & no_losses),
        "all": pd.Series(True, index=steps.index),
    }
    rows = []
    for name, chosen in groups.items():
        values = size[chosen & size.notna()]
        rows.append(
            {
                "group": name,
                "n": len(values),
                "median": values.median(),
                "q90": values.quantile(0.9),
                "q99": values.quantile(0.99),
            }
        )
    return pd.DataFrame(rows)


def concentration(steps: pd.DataFrame) -> pd.DataFrame:
    """
    Share of each game's total absolute change carried by its top 5% steps.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table of one scale.

    Returns
    -------
    pd.DataFrame
        One row per curve: the identifying columns, ``n_steps``,
        ``total_change`` and ``top_share``.
    """

    def one(group: pd.DataFrame) -> pd.Series:
        size = np.sort(group["delta"].abs().dropna().to_numpy())[::-1]
        total = size.sum()
        top = max(1, math.ceil(TOP_SHARE * len(size)))
        return pd.Series(
            {
                "n_steps": len(size),
                "total_change": total,
                "top_share": size[:top].sum() / total if total > 0 else np.nan,
            }
        )

    return (
        steps.groupby(_per_game(steps), sort=False)[["delta"]].apply(one).reset_index()
    )


def jumps_vs_fights(
    steps: pd.DataFrame, measure: str, n_boot: int = N_BOOT, seed: int = 0
) -> dict[str, float]:
    """
    How much more often jumps happen near fights than on quiet stretches.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table of one scale and seed.
    measure : str
        Key of :data:`FIGHT_MEASURES`.
    n_boot : int
        Bootstrap replicates over games, by default 1000.
    seed : int
        Bootstrap seed, by default 0.

    Returns
    -------
    dict[str, float]
        Step counts, jump rates near fights and on quiet stretches, their
        ratio with a 95% game-bootstrap interval, and the Spearman
        correlation of ``|delta|`` with the fight size.
    """
    size, fight, quiet = activity_flags(steps, measure)
    jump = jump_flags(steps)
    valid = steps["delta"].notna()
    columns = ["jump_fight", "fight", "jump_quiet", "quiet"]
    per_game = (
        pd.DataFrame(
            {
                "game": steps["game"],
                "jump_fight": jump & fight & valid,
                "fight": fight & valid,
                "jump_quiet": jump & quiet & valid,
                "quiet": quiet & valid,
            }
        )
        .groupby("game")[columns]
        .sum()
    )
    totals = per_game.sum().to_numpy(float)

    def ratio(counts: np.ndarray) -> float:
        jump_fight, fights, jump_quiet, quiets = counts
        if fights == 0 or quiets == 0 or jump_quiet == 0:
            return np.nan
        return float((jump_fight / fights) / (jump_quiet / quiets))

    rng = np.random.default_rng(seed)
    matrix = per_game.to_numpy(float)
    weights = rng.multinomial(
        len(matrix), np.full(len(matrix), 1 / len(matrix)), n_boot
    )
    replicates = np.array([ratio(row) for row in weights @ matrix])
    replicates = replicates[np.isfinite(replicates)]
    rho = spearmanr(steps["delta"].abs()[valid], size[valid]).statistic
    return {
        "fight_steps": totals[1],
        "quiet_steps": totals[3],
        "jump_rate_fight": totals[0] / max(totals[1], 1.0),
        "jump_rate_quiet": totals[2] / max(totals[3], 1.0),
        "ratio": ratio(totals),
        "ratio_low": float(np.quantile(replicates, 0.025))
        if len(replicates)
        else np.nan,
        "ratio_high": float(np.quantile(replicates, 0.975))
        if len(replicates)
        else np.nan,
        "spearman_size": float(rho),
    }


def split_reliability(steps: pd.DataFrame) -> pd.DataFrame:
    """
    Size of the order interaction relative to the change it splits.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table of one scale.

    Returns
    -------
    pd.DataFrame
        For all steps and for jumps: summed ``|interaction|`` over summed
        ``|delta|``, and the median per-step ratio where the change is above
        the median change.
    """
    jump = jump_flags(steps)
    rows = []
    for name, chosen in (("all steps", steps["delta"].notna()), ("jumps", jump)):
        part = steps[chosen]
        size = part["delta"].abs()
        big = size > size.median()
        rows.append(
            {
                "steps": name,
                "n": len(part),
                "interaction_share": part["interaction"].abs().sum() / size.sum(),
                "median_ratio_large_changes": (
                    part["interaction"].abs()[big] / size[big]
                ).median(),
            }
        )
    return pd.DataFrame(rows)


def phase_of(steps: pd.DataFrame) -> pd.Series:
    """
    Third of the kept game each step falls in, or the dropped tail.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table with ``t_s`` and ``full_horizon_s``.

    Returns
    -------
    pd.Series
        One of :data:`PHASES` per step.
    """
    position = (steps["t_s"] / steps["full_horizon_s"].clip(lower=1.0)).to_numpy()
    index = np.minimum((position * 3).astype(int), 2)
    labels = np.where(position > 1.0, "tail", np.asarray(PHASES)[index])
    return pd.Series(labels, index=steps.index)


def who_moves(steps: pd.DataFrame) -> pd.DataFrame:
    """
    Each role's change of their own win chance, per game phase.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table of one scale.

    Returns
    -------
    pd.DataFrame
        ``phase, role, mean, sd, n_games``: per game the sum of the role's
        own share over the phase's steps, then the mean and sd over games.
    """
    keys = _per_game(steps)
    winner = steps["winner"].to_numpy()
    own_p0 = steps["own_p0"].to_numpy()
    own_p1 = steps["own_p1"].to_numpy()
    table = pd.DataFrame(
        {
            **{key: steps[key] for key in keys},
            "phase": phase_of(steps),
            "winner": np.where(winner == 0, own_p0, own_p1),
            "loser": np.where(winner == 0, own_p1, own_p0),
        }
    )
    sums = table.groupby([*keys, "phase"])[["winner", "loser"]].sum().reset_index()
    long = sums.melt(id_vars=[*keys, "phase"], var_name="role", value_name="change")
    out = long.groupby(["phase", "role"])["change"].agg(["mean", "std", "count"])
    out = out.rename(columns={"std": "sd", "count": "n_games"}).reset_index()
    out["phase"] = pd.Categorical(out["phase"], PHASES, ordered=True)
    return out.sort_values(["phase", "role"]).reset_index(drop=True)


def seed_agreement(steps: pd.DataFrame) -> pd.DataFrame:
    """
    How alike the seeds' curves and jumps are, game by game.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table of one scale with a ``seed`` column.

    Returns
    -------
    pd.DataFrame
        One row per seed pair: mean per-game correlation of the curves and
        mean per-game Jaccard overlap of the jump steps (over games where
        either seed has a jump). Empty with fewer than two seeds.
    """
    seeds = sorted(steps["seed"].unique()) if "seed" in steps.columns else []
    if len(seeds) < 2:
        return pd.DataFrame()
    steps = steps.assign(jump=jump_flags(steps).astype(float))
    values = steps.pivot_table(index=["game", "step"], columns="seed", values="value")
    jumps = steps.pivot_table(index=["game", "step"], columns="seed", values="jump")
    rows = []
    for i, first in enumerate(seeds):
        for second in seeds[i + 1 :]:
            pair = values[[first, second]].dropna()
            correlation = pair.groupby(level="game").apply(
                lambda group, a=first, b=second: (
                    group[a].corr(group[b]) if len(group) > 2 else np.nan
                )
            )
            both = jumps[[first, second]].fillna(0).astype(bool)
            union = (both[first] | both[second]).groupby(level="game").sum()
            overlap = (both[first] & both[second]).groupby(level="game").sum()
            jaccard = (overlap / union)[union > 0]
            rows.append(
                {
                    "seed_a": first,
                    "seed_b": second,
                    "curve_correlation": correlation.mean(),
                    "jump_jaccard": jaccard.mean(),
                    "games_with_jumps": int((union > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def winner_curve(steps: pd.DataFrame) -> pd.Series:
    """
    Return the winner's win probability at each step.

    Parameters
    ----------
    steps : pd.DataFrame
        Probability-scale step table.

    Returns
    -------
    pd.Series
        ``value`` for games player 0 won, ``1 - value`` otherwise.
    """
    return pd.Series(
        np.where(steps["label"] == 1, steps["value"], 1.0 - steps["value"]),
        index=steps.index,
    )


def example_games(
    steps: pd.DataFrame, per_group: int = 5, seed: int = 0
) -> dict[str, list[int]]:
    """
    Pick example games by a fixed rule (one seed, probability scale).

    Groups, filled in order and without repeats: ``clear`` (the winner is
    ahead on at least 90% of steps), ``close`` (the curve crosses one half
    at least three times), ``comeback`` (the eventual loser reached 0.8) and
    ``long`` (at least 25 minutes).

    Parameters
    ----------
    steps : pd.DataFrame
        Probability-scale step table of one seed.
    per_group : int
        Games per group, by default 5.
    seed : int
        Seed of the draw within each group, by default 0.

    Returns
    -------
    dict[str, list[int]]
        Game indices per group (fewer when too few games qualify).
    """
    table = steps.assign(winner_p=winner_curve(steps))

    def describe(group: pd.DataFrame) -> pd.Series:
        ahead = group["winner_p"] > 0.5
        return pd.Series(
            {
                "ahead_share": ahead.mean(),
                "crossings": int((ahead != ahead.shift()).iloc[1:].sum()),
                "loser_peak": (1.0 - group["winner_p"]).max(),
                "horizon_s": group["horizon_s"].iloc[0],
            }
        )

    games = table.groupby("game")[["winner_p", "horizon_s"]].apply(describe)
    rules = {
        "clear": games["ahead_share"] >= 0.9,
        "close": games["crossings"] >= 3,
        "comeback": games["loser_peak"] >= 0.8,
        "long": games["horizon_s"] >= LONG_GAME_S,
    }
    rng = np.random.default_rng(seed)
    picked: dict[str, list[int]] = {}
    used: set[int] = set()
    for name in EXAMPLE_GROUPS:
        candidates = sorted(set(games.index[rules[name]].tolist()) - used)
        size = min(per_group, len(candidates))
        chosen: list[int] = (
            rng.choice(candidates, size=size, replace=False).tolist() if size else []
        )
        picked[name] = sorted(int(game) for game in chosen)
        used.update(picked[name])
    return picked


def _mmss_axis(ax: plt.Axes) -> None:
    """
    Label an axis of game seconds as ``m:ss``.

    Parameters
    ----------
    ax : plt.Axes
        Axes whose x axis is in game seconds.
    """
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format_mmss(value)))


def plot_example_group(
    steps: pd.DataFrame,
    games: list[int],
    name: str,
    out_dir: Path,
    min_t_s: float = 0.0,
) -> None:
    """
    Curves and per-step shares of one group of example games.

    Each game gets two rows: the winner's win probability over game time
    (the untrained start and the dropped tail shaded, fights as grey marks
    sized by army value lost), and each role's share of every step's change
    of their own win chance.

    Parameters
    ----------
    steps : pd.DataFrame
        Probability-scale step table of one seed.
    games : list[int]
        Games to draw.
    name : str
        Group name (file name ``examples_<name>``).
    out_dir : Path
        Figure directory.
    min_t_s : float
        Earliest game second the model was trained on, by default 0.
    """
    if not games:
        return
    width, _ = style.figure_size("double")
    fig, axes = plt.subplots(
        2 * len(games),
        1,
        figsize=(width, 0.3 * width * len(games) + 0.6),
        gridspec_kw={"height_ratios": [2, 1] * len(games), "hspace": 0.45},
    )
    size, fight, _ = activity_flags(steps, "army_value")
    for index, game in enumerate(games):
        top, bottom = axes[2 * index], axes[2 * index + 1]
        rows = steps[steps["game"] == game]
        seconds = rows["t_s"].to_numpy()
        tail_start = rows["full_horizon_s"].iloc[0]
        for ax in (top, bottom):
            for start, end in ((seconds.min(), min_t_s), (tail_start, seconds.max())):
                if end > start:
                    ax.axvspan(start, end, color=style.GRID_COLOR, alpha=0.6, lw=0)
            _mmss_axis(ax)
            ax.set_xlim(seconds.min(), seconds.max())
        top.plot(seconds, winner_curve(rows), color=ROLE_COLORS["winner"], lw=1.2)
        top.axhline(0.5, color=style.INK_SECONDARY, lw=0.5, linestyle=":")
        marked = fight[rows.index] & (size[rows.index] > 0)
        if marked.any():
            biggest = size[rows.index].max()
            top.scatter(
                rows["t_s"][marked],
                np.full(int(marked.sum()), 0.04),
                s=4 + 40 * size[rows.index][marked] / biggest,
                color=style.INK_SECONDARY,
                alpha=0.6,
                linewidths=0,
            )
        top.set_ylim(0, 1)
        top.set_ylabel("P(winner\nwins)")
        top.tick_params(labelbottom=False)
        top.text(
            0.005,
            0.95,
            f"{name}: {rows['replay_id'].iloc[0]}",
            transform=top.transAxes,
            va="top",
            fontsize="small",
        )

        winner = int(rows["winner"].iloc[0])
        step_width = float(np.median(np.diff(seconds))) if len(seconds) > 1 else 1.0
        bottom.bar(
            seconds - step_width / 4,
            rows[f"own_p{winner}"],
            width=step_width / 2,
            color=ROLE_COLORS["winner"],
            label="Winner's share",
        )
        bottom.bar(
            seconds + step_width / 4,
            rows[f"own_p{1 - winner}"],
            width=step_width / 2,
            color=ROLE_COLORS["loser"],
            hatch="///",
            edgecolor="white",
            lw=0,
            label="Loser's share",
        )
        bottom.axhline(0, color=style.INK_SECONDARY, lw=0.5)
        bottom.set_ylabel("Own\nchange")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncols=2,
        fontsize="small",
        frameon=False,
    )
    axes[-1].set_xlabel(
        "Game time (m:ss); shaded: before training cutoffs, dropped tail"
    )
    style.save_figure(fig, out_dir, f"examples_{name}")


def plot_summary(steps: pd.DataFrame, shares: pd.DataFrame, out_dir: Path) -> None:
    """
    Concentration per game and change per step against fight size.

    Parameters
    ----------
    steps : pd.DataFrame
        Probability-scale step table of one seed.
    shares : pd.DataFrame
        Output of :func:`concentration` for the same steps.
    out_dir : Path
        Figure directory.
    """
    width, _ = style.figure_size("double")
    fig, (left, right) = plt.subplots(1, 2, figsize=(width, width * 0.32))
    left.hist(shares["top_share"].dropna(), bins=30, color=style.NEUTRAL_COLOR)
    left.set_xlabel("Share of a game's change in its top 5% of steps")
    left.set_ylabel("Games")

    size, _, quiet = activity_flags(steps, "army_value")
    change = steps["delta"].abs()
    valid = change.notna()
    losing = valid & (size > 0)
    if losing.sum() >= 10:
        bins = pd.qcut(size[losing], 10, duplicates="drop")
        means = change[losing].groupby(bins, observed=True).mean()
        centers = size[losing].groupby(bins, observed=True).median()
        right.plot(
            centers,
            means,
            marker="o",
            markersize=3,
            color=style.NEUTRAL_COLOR,
            label="Steps with losses (deciles)",
        )
        right.set_xscale("log")
    right.axhline(
        change[valid & quiet].mean(),
        color=style.INK_SECONDARY,
        linestyle="--",
        lw=0.8,
        label="Quiet steps",
    )
    right.set_xlabel("Army value lost in the step (both players)")
    right.set_ylabel("Mean |change of P|")
    right.legend(loc="upper left")
    style.save_figure(fig, out_dir, "curve_summary")


def in_distribution(steps: pd.DataFrame, min_t_s: float) -> pd.DataFrame:
    """
    Keep the steps whose change starts at or after ``min_t_s``.

    Training cut games no earlier than ``min_crop_s``, so the model never
    saw a shorter prefix and its probability before then is not meaningful.
    A step is kept when the step before it is already past that point, so
    no kept change starts from an unseen prefix.

    Parameters
    ----------
    steps : pd.DataFrame
        Step table sorted by curve and step.
    min_t_s : float
        Earliest game second the model was trained on.

    Returns
    -------
    pd.DataFrame
        The kept steps with a fresh index.
    """
    previous = steps.groupby(_per_game(steps), sort=False)["t_s"].shift(1)
    return steps[previous >= min_t_s].reset_index(drop=True)


def build_wpa_report(
    curves: pd.DataFrame, served_seed: int, out_dir: Path, min_t_s: float = 0.0
) -> dict[str, list[int]]:
    """
    Write every table and figure of the curve run.

    Parameters
    ----------
    curves : pd.DataFrame
        Saved curves (with a ``seed`` column).
    served_seed : int
        Seed whose curves are drawn and used for the per-seed statistics.
    out_dir : Path
        Run directory (``tables/`` and ``figures/`` are created).
    min_t_s : float
        Earliest game second the model was trained on (``min_crop_s``);
        statistics and example choice use only later changes, by default 0.

    Returns
    -------
    dict[str, list[int]]
        The example games per group.
    """
    style.apply_style(style.active_style())
    table_dir, figure_dir = out_dir / "tables", out_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)

    floors, shares, fights, splits, moves, agreement = [], [], [], [], [], []
    for scale in SCALES:
        steps = in_distribution(shapley_steps(curves, scale), min_t_s)
        served = steps[steps["seed"] == served_seed].reset_index(drop=True)
        floors.append(noise_floor(served).assign(scale=scale))
        shares.append(concentration(served).assign(scale=scale))
        for measure in FIGHT_MEASURES:
            fights.append(
                {"scale": scale, "fight_measure": measure}
                | jumps_vs_fights(served, measure)
            )
        splits.append(split_reliability(served).assign(scale=scale))
        moves.append(who_moves(served).assign(scale=scale))
        agreement.append(seed_agreement(steps).assign(scale=scale))

    pd.concat(floors).to_csv(table_dir / "noise_floor.csv", index=False)
    all_shares = pd.concat(shares)
    all_shares.to_csv(table_dir / "concentration_per_game.csv", index=False)
    all_shares.groupby("scale")["top_share"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]
    ).to_csv(table_dir / "concentration.csv")
    pd.DataFrame(fights).to_csv(table_dir / "jumps_vs_fights.csv", index=False)
    pd.concat(splits).to_csv(table_dir / "split_reliability.csv", index=False)
    pd.concat(moves).to_csv(table_dir / "who_moves.csv", index=False)
    pd.concat(agreement).to_csv(table_dir / "seed_agreement.csv", index=False)

    probability = shapley_steps(curves[curves["seed"] == served_seed], "prob")
    trained = in_distribution(probability, min_t_s)
    examples = example_games(trained)
    (table_dir / "examples.json").write_text(json.dumps(examples, indent=2))
    for name, games in examples.items():
        plot_example_group(probability, games, name, figure_dir, min_t_s)
    plot_summary(trained, all_shares[all_shares["scale"] == "prob"], figure_dir)
    return examples
