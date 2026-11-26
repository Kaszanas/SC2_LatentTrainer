"""
Tables and figures of the test evaluation, built from the saved predictions.

Nothing here touches a model: every output is computed from the long per-game
table and the reconstruction profile written by the ``test`` command, so the
report can be regenerated (``report`` command) after any style change.
Figures reuse the EDA style module; each figure's numbers are also saved as
CSV next to it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from latent_trainer.analysis.eda import style
from latent_trainer.evaluation.metrics import sigmoid
from latent_trainer.evaluation.strata import (
    FULL,
    across_seeds,
    overlap_summary,
    per_seed,
    readability,
    served_intervals,
    with_time_to_end,
)

MAIN_CONDITIONS: tuple[str, ...] = (FULL, "5min", "10min", "15min")
BREAKDOWN_CONDITIONS: tuple[str, ...] = (FULL, "5min", "10min")
CONDITION_LABELS: dict[str, str] = {FULL: "Whole game (90%)"}
# Pools of the readability curve: blue is the EDA's single-series colour; the
# cohort takes reference slot 6 (green), unused by the EDA's race and outcome
# colours. Validated as a pair; the cohort is also dashed and direct-labelled.
POOL_COLORS: dict[str, str] = {"all": style.NEUTRAL_COLOR, "cohort": "#008a17"}
POOL_LINESTYLES: dict[str, str] = {"all": "-", "cohort": "--"}
CALIBRATION_BINS = 10
MIN_SLICES_PER_MINUTE = 100
# Cells with fewer games are shown as "--" in the LaTeX tables (kept in CSV).
MIN_GAMES_SHOWN = 30
DEFAULT_COHORT_MIN = 15.0


def condition_label(name: str) -> str:
    """
    Return the display name of a condition.

    Parameters
    ----------
    name : str
        ``"full"`` or e.g. ``"5min"``.

    Returns
    -------
    str
        E.g. ``"Whole game (90%)"`` or ``"5 min"``.
    """
    return CONDITION_LABELS.get(name, name.replace("min", " min"))


def order_conditions(long: pd.DataFrame) -> pd.DataFrame:
    """
    Make ``condition`` an ordered categorical: whole game, then by cutoff.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table with ``condition`` and ``crop_min``.

    Returns
    -------
    pd.DataFrame
        A copy with the ordered ``condition``.
    """
    cutoffs = long.loc[long["crop_min"].notna(), ["condition", "crop_min"]]
    timed = cutoffs.drop_duplicates().sort_values("crop_min")["condition"].tolist()
    order = [FULL, *timed] if (long["condition"] == FULL).any() else timed
    out = long.copy()
    out["condition"] = pd.Categorical(out["condition"], categories=order, ordered=True)
    return out


def _mean_sd(mean: float, sd: float, percent: bool) -> str:
    """
    Format ``mean ± sd`` (percent with one decimal, else three decimals).

    Parameters
    ----------
    mean : float
        Mean over seeds.
    sd : float
        Standard deviation over seeds.
    percent : bool
        Show as a percentage.

    Returns
    -------
    str
        The formatted cell.
    """
    if percent:
        return f"{100 * mean:.1f} ± {100 * sd:.1f}"
    return f"{mean:.3f} ± {sd:.3f}"


def _interval(value: float, low: float, high: float, percent: bool) -> str:
    """
    Format ``value [low, high]``.

    Parameters
    ----------
    value : float
        Point estimate.
    low : float
        Lower bound.
    high : float
        Upper bound.
    percent : bool
        Show as a percentage.

    Returns
    -------
    str
        The formatted cell.
    """
    if percent:
        return f"{100 * value:.1f} [{100 * low:.1f}, {100 * high:.1f}]"
    return f"{value:.3f} [{low:.3f}, {high:.3f}]"


def metric_table(
    long: pd.DataFrame, by: list[str], served_seed: int, n_boot: int
) -> pd.DataFrame:
    """
    Seed mean ± sd of every metric and the served model's intervals, per group.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table (already filtered to the wanted conditions).
    by : list[str]
        Grouping columns.
    served_seed : int
        Seed whose clustered-bootstrap intervals are reported.
    n_boot : int
        Bootstrap replicates.

    Returns
    -------
    pd.DataFrame
        The numeric table: group columns, ``n``, ``n_seeds``,
        ``<metric>_mean/_std`` and ``served_<metric>``/``_low``/``_high``.
    """
    summary = across_seeds(per_seed(long, by), by)
    served = served_intervals(long, served_seed, by, n_boot=n_boot)
    served = served.drop(columns="n").rename(
        columns=lambda c: c if c in by else f"served_{c}"
    )
    return summary.merge(served, on=by, how="left")


def display_table(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """
    Format a :func:`metric_table` for the paper.

    Parameters
    ----------
    table : pd.DataFrame
        Output of :func:`metric_table`.
    by : list[str]
        Its grouping columns, shown first.

    Returns
    -------
    pd.DataFrame
        String cells: accuracy and AUC as seed mean ± sd plus the served
        model's interval, log-loss, Brier and ECE as mean ± sd.
    """
    out = pd.DataFrame()
    for column in by:
        values = table[column].astype(str)
        out[column] = values.map(condition_label) if column == "condition" else values
    out["Games"] = table["n"].astype(int)
    for metric, label, percent in (
        ("accuracy", "Accuracy (%)", True),
        ("auc", "AUC", False),
        ("log_loss", "Log-loss", False),
        ("brier", "Brier", False),
        ("ece", "ECE", False),
    ):
        out[label] = [
            _mean_sd(m, s, percent)
            for m, s in zip(
                table[f"{metric}_mean"], table[f"{metric}_std"], strict=True
            )
        ]
    for metric, label, percent in (
        ("accuracy", "Served acc. [95% CI]", True),
        ("auc", "Served AUC [95% CI]", False),
    ):
        out[label] = [
            _interval(v, lo, hi, percent)
            for v, lo, hi in zip(
                table[f"served_{metric}"],
                table[f"served_{metric}_low"],
                table[f"served_{metric}_high"],
                strict=True,
            )
        ]
    small = (table["n"] < MIN_GAMES_SHOWN).to_numpy()
    metric_columns = [c for c in out.columns if c not in (*by, "Games")]
    out.loc[small, metric_columns] = "--"
    return out.rename(columns={"condition": "Condition"})


def plot_readability(summary: pd.DataFrame, cohort_min: float, out_dir: Path) -> None:
    """
    Accuracy, AUC and games per cutoff minute, for all games and the cohort.

    Parameters
    ----------
    summary : pd.DataFrame
        :func:`across_seeds` of :func:`readability` by ``pool`` and ``minute``.
    cohort_min : float
        The cohort's cutoff, for the labels.
    out_dir : Path
        Figure directory.
    """
    width, _ = style.figure_size("single")
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(width, width * 1.35),
        gridspec_kw={"height_ratios": [2, 2, 1.1]},
    )
    cohort_n = int(summary.loc[summary["pool"] == "cohort", "n"].iloc[0])
    labels = {
        "all": "All games still running",
        "cohort": f"Games lasting {cohort_min:g}+ min (n = {cohort_n})",
    }
    for ax, metric, scale, ylabel in (
        (axes[0], "accuracy", 100, "Accuracy (%)"),
        (axes[1], "auc", 1, "AUC"),
    ):
        for pool in ("all", "cohort"):
            rows = summary[summary["pool"] == pool]
            mean = rows[f"{metric}_mean"] * scale
            sd = rows[f"{metric}_std"].fillna(0) * scale
            ax.fill_between(
                rows["minute"],
                mean - sd,
                mean + sd,
                color=POOL_COLORS[pool],
                alpha=style.BAND_ALPHA,
                linewidth=0,
            )
            ax.plot(
                rows["minute"],
                mean,
                color=POOL_COLORS[pool],
                linestyle=POOL_LINESTYLES[pool],
                marker="o",
                markersize=2.5,
                label=labels[pool],
            )
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="upper left")

    running = summary[summary["pool"] == "all"]
    axes[2].bar(running["minute"], running["n"], width=0.7, color=style.NEUTRAL_COLOR)
    axes[2].set_ylabel("Games")
    axes[2].set_xlabel("Cutoff (game minutes)")
    axes[2].set_xticks(np.arange(2, running["minute"].max() + 1, 2))
    fig.align_ylabels(axes)
    style.save_figure(fig, out_dir, "readability")


def plot_calibration(
    long: pd.DataFrame, served_seed: int, out_dir: Path
) -> pd.DataFrame:
    """
    Reliability diagrams of the served model, whole game and at 10 minutes.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table.
    served_seed : int
        The served model's seed.
    out_dir : Path
        Figure directory.

    Returns
    -------
    pd.DataFrame
        The plotted bins: ``condition``, ``bin``, ``n``, ``mean_p`` and
        ``win_rate``.
    """
    rows = []
    conditions = [c for c in (FULL, "10min") if (long["condition"] == c).any()]
    width, _ = style.figure_size("single")
    fig, axes = plt.subplots(1, len(conditions), figsize=(width, width * 0.55))
    axes = np.atleast_1d(axes)
    for ax, condition in zip(axes, conditions, strict=True):
        games = long[(long["seed"] == served_seed) & (long["condition"] == condition)]
        probs = sigmoid(games["logit"].to_numpy())
        bins = np.minimum((probs * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
        table = (
            pd.DataFrame({"bin": bins, "p": probs, "y": games["label"].to_numpy()})
            .groupby("bin")
            .agg(n=("y", "size"), mean_p=("p", "mean"), win_rate=("y", "mean"))
            .reset_index()
            .assign(condition=condition)
        )
        rows.append(table)
        ax.plot([0, 1], [0, 1], color=style.INK_SECONDARY, linewidth=0.6, linestyle=":")
        ax.plot(
            table["mean_p"], table["win_rate"], color=style.NEUTRAL_COLOR, marker="o"
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted P(player 1 wins)")
        ax.text(0.04, 0.92, condition_label(condition), transform=ax.transAxes)
    axes[0].set_ylabel("Observed win rate")
    style.save_figure(fig, out_dir, "calibration")
    return pd.concat(rows, ignore_index=True)


def reconstruction_tables(
    profile: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mean squared reconstruction error per channel and per game minute.

    Parameters
    ----------
    profile : pd.DataFrame
        Reconstruction profiles of every seed (``seed``, ``minute``,
        ``channel``, ``sq_sum``, ``n``).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Per channel and per minute: ``mse_mean`` and ``mse_std`` over seeds
        (per minute also ``n``, the observed player-slices), in scaled units.
    """
    channel = profile.groupby(["seed", "channel"])[["sq_sum", "n"]].sum()
    channel = (channel["sq_sum"] / channel["n"]).rename("mse").reset_index()
    by_channel = (
        channel.groupby("channel")["mse"]
        .agg(mse_mean="mean", mse_std="std")
        .sort_values("mse_mean", ascending=False)
        .reset_index()
    )
    minute = profile.groupby(["seed", "minute"]).agg(
        sq_sum=("sq_sum", "sum"), n=("n", "first")
    )
    n_channels = profile["channel"].nunique()
    minute["mse"] = minute["sq_sum"] / (minute["n"] * n_channels)
    minute = minute.reset_index()
    by_minute = (
        minute.groupby("minute")
        .agg(mse_mean=("mse", "mean"), mse_std=("mse", "std"), n=("n", "first"))
        .reset_index()
    )
    return by_channel, by_minute


def plot_reconstruction(
    by_channel: pd.DataFrame, by_minute: pd.DataFrame, out_dir: Path
) -> None:
    """
    Reconstruction error per channel (bars) and over game time (line).

    Parameters
    ----------
    by_channel : pd.DataFrame
        Per-channel table of :func:`reconstruction_tables`.
    by_minute : pd.DataFrame
        Per-minute table of :func:`reconstruction_tables`.
    out_dir : Path
        Figure directory.
    """
    width, _ = style.figure_size("single")
    fig, ax = plt.subplots(figsize=(width, 0.13 * len(by_channel) + 0.6))
    rows = by_channel.iloc[::-1]
    ax.barh(
        rows["channel"],
        rows["mse_mean"],
        xerr=rows["mse_std"].fillna(0),
        height=0.7,
        color=style.NEUTRAL_COLOR,
        error_kw={"elinewidth": 0.6, "ecolor": style.INK_SECONDARY},
    )
    ax.set_xlabel("Mean squared error (scaled units)")
    ax.tick_params(axis="y", labelsize=style.active_style().font_size - 2)
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.01)
    style.save_figure(fig, out_dir, "reconstruction_channels")

    kept = by_minute[by_minute["n"] >= MIN_SLICES_PER_MINUTE]
    fig, ax = plt.subplots(figsize=style.figure_size("single", 0.55))
    sd = kept["mse_std"].fillna(0)
    ax.fill_between(
        kept["minute"],
        kept["mse_mean"] - sd,
        kept["mse_mean"] + sd,
        color=style.NEUTRAL_COLOR,
        alpha=style.BAND_ALPHA,
        linewidth=0,
    )
    ax.plot(kept["minute"], kept["mse_mean"], color=style.NEUTRAL_COLOR)
    ax.set_xlabel("Game minute")
    ax.set_ylabel("Mean squared error")
    style.save_figure(fig, out_dir, "reconstruction_time")


def build_report(
    long: pd.DataFrame,
    profile: pd.DataFrame,
    context: pd.DataFrame,
    served_seed: int,
    out_dir: Path,
    cohort_min: float = DEFAULT_COHORT_MIN,
    n_boot: int = 2000,
) -> list[Path]:
    """
    Write every table (CSV and LaTeX) and figure of the test evaluation.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table with the game context merged in.
    profile : pd.DataFrame
        Reconstruction profiles of every seed.
    context : pd.DataFrame
        Game context of the evaluated split.
    served_seed : int
        The served model's seed.
    out_dir : Path
        Report directory (``tables/`` and ``figures/`` are created).
    cohort_min : float
        Cohort cutoff of the readability curve, by default 15.
    n_boot : int
        Bootstrap replicates, by default 2000.

    Returns
    -------
    list[Path]
        The written LaTeX tables.
    """
    style.apply_style(style.active_style())
    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    long = order_conditions(long)
    written = []

    def save(table: pd.DataFrame, name: str, by: list[str], caption: str) -> None:
        table.to_csv(tables / f"{name}.csv", index=False)
        written.append(
            style.write_latex_table(
                display_table(table, by),
                tables / f"{name}.tex",
                caption=caption,
                label=f"tab:eval-{name}",
            )
        )

    main = long[long["condition"].isin(MAIN_CONDITIONS)]
    save(
        metric_table(main, ["condition"], served_seed, n_boot),
        "overall",
        ["condition"],
        "Test results per condition: mean ± sd over 5 seeds and the served "
        "model's series-clustered 95% interval.",
    )
    every = metric_table(long, ["condition"], served_seed, n_boot)
    every.to_csv(tables / "all_conditions.csv", index=False)

    breakdown = long[long["condition"].isin(BREAKDOWN_CONDITIONS)]
    for column, name, caption in (
        ("duration_bucket", "duration", "Test results by total game length (minutes)."),
        ("matchup", "matchup", "Test results by matchup."),
        (
            "experience_bucket",
            "experience",
            "Test results by the training games of the less experienced player.",
        ),
    ):
        save(
            metric_table(breakdown, ["condition", column], served_seed, n_boot),
            name,
            ["condition", column],
            caption,
        )
    save(
        metric_table(with_time_to_end(long), ["to_end_bucket"], served_seed, n_boot),
        "time_to_end",
        ["to_end_bucket"],
        "Test results over all fixed cutoffs, by minutes from the cutoff to the "
        "end of the game.",
    )

    curve = across_seeds(readability(long, cohort_min), ["pool", "minute"])
    curve.to_csv(tables / "readability.csv", index=False)
    plot_readability(curve, cohort_min, figures)

    plot_calibration(long, served_seed, figures).to_csv(
        tables / "calibration.csv", index=False
    )
    by_channel, by_minute = reconstruction_tables(profile)
    by_channel.to_csv(tables / "reconstruction_channels.csv", index=False)
    by_minute.to_csv(tables / "reconstruction_time.csv", index=False)
    plot_reconstruction(by_channel, by_minute, figures)

    overlap = overlap_summary(context)
    (tables / "overlap_summary.json").write_text(json.dumps(overlap, indent=2))
    return written
