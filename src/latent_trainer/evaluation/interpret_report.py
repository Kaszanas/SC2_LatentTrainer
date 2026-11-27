"""
Tables and figures of the interpretation run, built from its saved tables.

Every number is computed from the parquet tables of
:func:`~latent_trainer.evaluation.interpret.interpret_split`, so the report
can be rebuilt without a model. Summaries are means over the seeds' models
with the standard deviation across seeds; the target player is the winner, so
a positive contribution is something that pushed the model towards the
correct answer.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr

from latent_trainer.analysis.eda import style

N_POSITION_BINS = 10
TOP_CHANNELS = 15
TOP_UNITS = 20
MIN_UNIT_GAMES = 30
UNIT_KINDS: dict[str, str] = {"built": "what was built", "lost": "what was lost"}
# Roles: blue for the winner's own play, green for the loser's (validated
# pair; the loser is also dashed or hatched). Deletion methods add violet,
# and random is a dashed grey reference.
ROLE_COLORS: dict[bool, str] = {True: style.NEUTRAL_COLOR, False: "#008a17"}
ROLE_LINESTYLES: dict[bool, str] = {True: "-", False: "--"}
ROLE_LABELS: dict[bool, str] = {True: "Winner's play", False: "Loser's play"}
METHOD_STYLES: dict[str, tuple[str, str, str]] = {
    "occlusion": (style.NEUTRAL_COLOR, "-", "Occlusion"),
    "gradients": ("#008a17", "--", "Integrated gradients"),
    "attention": ("#6a4ce2", "-.", "Attention rollout"),
    "random": (style.INK_SECONDARY, ":", "Random"),
}


def _seed_summary(frame: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    """
    Mean of a value per group and seed, then mean and sd across seeds.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``seed``, the grouping columns and ``value``.
    by : list[str]
        Grouping columns.
    value : str
        Column to average.

    Returns
    -------
    pd.DataFrame
        ``by`` plus ``mean``, ``sd`` and ``n_seeds``.
    """
    per_seed = frame.groupby([*by, "seed"], observed=True)[value].mean()
    grouped = per_seed.groupby(level=list(range(len(by))))
    return pd.DataFrame(
        {"mean": grouped.mean(), "sd": grouped.std(ddof=1), "n_seeds": grouped.size()}
    ).reset_index()


def position_bin(minute: pd.Series, horizon_s: pd.Series) -> pd.Series:
    """
    Decile of the kept game in which each minute's midpoint falls.

    Parameters
    ----------
    minute : pd.Series
        Game minute.
    horizon_s : pd.Series
        Kept game length in seconds (the same rows).

    Returns
    -------
    pd.Series
        Bin 0..9 (0 = first tenth of the game).
    """
    position = (minute + 0.5) * 60.0 / horizon_s.clip(lower=1.0)
    return (position * N_POSITION_BINS).clip(0, N_POSITION_BINS - 1).astype(int)


def time_profiles(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarise importance by position in the game, per method and role.

    Occlusion is the mean contribution of one player-minute; attention and
    gradients are each game's share of the summary token's rollout weight and
    of the absolute attributions, so all three are comparable across games.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables.

    Returns
    -------
    pd.DataFrame
        ``method, is_target, position, mean, sd, n_seeds``.
    """
    games = tables["games"][["game", "horizon_s"]]
    occlusion = tables["minute_occlusion"].merge(games, on="game")
    occlusion["position"] = position_bin(occlusion["minute"], occlusion["horizon_s"])
    frames = [
        _seed_summary(occlusion, ["is_target", "position"], "contribution").assign(
            method="occlusion"
        )
    ]
    for name, column, method in (
        ("attention_minute", "rollout", "attention"),
        ("gradients_minute", "abs_attribution", "gradients"),
    ):
        table = tables[name].merge(games, on="game")
        total = table.groupby(["seed", "game"])[column].transform("sum")
        table["share"] = table[column] / total.where(total > 0)
        table["position"] = position_bin(table["minute"], table["horizon_s"])
        summed = (
            table.groupby(["seed", "game", "is_target", "position"])["share"]
            .sum()
            .reset_index()
        )
        frames.append(
            _seed_summary(summed, ["is_target", "position"], "share").assign(
                method=method
            )
        )
    return pd.concat(frames, ignore_index=True)


def channel_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Stat-channel importance: occlusion contribution and gradient share.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables.

    Returns
    -------
    pd.DataFrame
        One row per channel and role: ``occlusion_mean/_sd`` (mean
        contribution per game) and ``gradient_share_mean/_sd`` (share of the
        game's absolute attribution), sorted by the winner's occlusion.
    """
    occlusion = _seed_summary(
        tables["channel_occlusion"], ["channel", "is_target"], "contribution"
    ).rename(columns={"mean": "occlusion_mean", "sd": "occlusion_sd"})
    gradients = tables["gradients_channel"].copy()
    total = gradients.groupby(["seed", "game"])["abs_attribution"].transform("sum")
    gradients["share"] = gradients["abs_attribution"] / total.where(total > 0)
    gradient = _seed_summary(gradients, ["channel", "is_target"], "share").rename(
        columns={"mean": "gradient_share_mean", "sd": "gradient_share_sd"}
    )
    merged = occlusion.drop(columns="n_seeds").merge(
        gradient.drop(columns="n_seeds"), on=["channel", "is_target"]
    )
    order = (
        merged[merged["is_target"]]
        .set_index("channel")["occlusion_mean"]
        .sort_values(ascending=False)
    )
    merged["rank"] = merged["channel"].map({c: i for i, c in enumerate(order.index)})
    return merged.sort_values(["rank", "is_target"], ascending=[True, False])


def unit_table(tables: dict[str, pd.DataFrame], unit_names: list[str]) -> pd.DataFrame:
    """
    Summarise what removing a unit's events does to the winner's logit.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables.
    unit_names : list[str]
        The model's unit vocabulary.

    Returns
    -------
    pd.DataFrame
        One row per unit, kind (``built`` or ``lost``) and role with
        ``mean``, ``sd`` (across seeds) and ``games`` (games with such
        events).
    """
    units = tables["unit_occlusion"]
    by = ["unit", "kind", "is_target"]
    summary = _seed_summary(units, by, "contribution")
    first_seed = units["seed"].iloc[0]
    games = (
        units[units["seed"] == first_seed].groupby(by).size().rename("games")
    ).reset_index()
    out = summary.merge(games, on=by)
    out["unit_name"] = [unit_names[u] for u in out["unit"]]
    return out


def deletion_table(deletion: pd.DataFrame) -> pd.DataFrame:
    """
    Accuracy and mean winner logit after deleting each share of minutes.

    Parameters
    ----------
    deletion : pd.DataFrame
        ``deletion`` table of the served model.

    Returns
    -------
    pd.DataFrame
        ``method, fraction, accuracy, mean_logit`` plus ``auc`` per method
        (area under accuracy over the deleted share; lower = the ranking
        found what the prediction depends on).
    """
    curve = (
        deletion.groupby(["method", "fraction"])
        .agg(accuracy=("correct", "mean"), mean_logit=("target_logit", "mean"))
        .reset_index()
    )
    areas = {
        method: float(np.trapezoid(group["accuracy"], group["fraction"]))
        for method, group in curve.groupby("method")
    }
    curve["auc"] = curve["method"].map(areas)
    return curve


def rank_agreement(tables: dict[str, pd.DataFrame], seed: int) -> pd.DataFrame:
    """
    Per-game Spearman correlation of minute rankings against occlusion.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables.
    seed : int
        Model to compare on (the served one).

    Returns
    -------
    pd.DataFrame
        ``method`` (attention or gradients), ``mean_rho``, ``sd_rho`` and
        ``games`` (games with at least three minutes).
    """

    def per_minute(name: str, column: str) -> pd.Series:
        table = tables[name]
        return table[table["seed"] == seed].groupby(["game", "minute"])[column].sum()

    occlusion = per_minute("minute_occlusion", "contribution").rename("occlusion")
    rows = []
    for method, name, column in (
        ("attention", "attention_minute", "rollout"),
        ("gradients", "gradients_minute", "abs_attribution"),
    ):
        joined = pd.concat(
            [occlusion, per_minute(name, column).rename("other")],
            axis=1,
            join="inner",
        ).reset_index()
        rhos = np.asarray(
            [
                spearmanr(group["occlusion"], group["other"]).statistic
                for _, group in joined.groupby("game")
                if len(group) >= 3
            ],
            dtype=float,
        )
        rhos = rhos[np.isfinite(rhos)]
        rows.append(
            {
                "method": method,
                "mean_rho": float(rhos.mean()) if rhos.size else np.nan,
                "sd_rho": float(rhos.std(ddof=1)) if rhos.size > 1 else np.nan,
                "games": int(rhos.size),
            }
        )
    return pd.DataFrame(rows)


def example_games(
    tables: dict[str, pd.DataFrame], deletion: pd.DataFrame
) -> dict[str, int]:
    """
    Pick three example games by a fixed rule, not by how their maps look.

    Among games the served model gets right: ``clear`` is the most confident
    game within two minutes of the median length, ``close`` the least
    confident game, and ``long`` the longest game.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables.
    deletion : pd.DataFrame
        The served model's ``deletion`` table (fraction 0 holds each game's
        winner logit).

    Returns
    -------
    dict[str, int]
        Game index per example name.
    """
    base = deletion[(deletion["fraction"] == 0.0) & (deletion["method"] == "random")]
    games = tables["games"].merge(base[["game", "target_logit"]], on="game")
    right = games[games["target_logit"] > 0]
    median = right["horizon_s"].median()
    typical = right[(right["horizon_s"] - median).abs() <= 120]
    return {
        "clear": int(typical.loc[typical["target_logit"].idxmax(), "game"]),
        "close": int(right.loc[right["target_logit"].idxmin(), "game"]),
        "long": int(right.loc[right["horizon_s"].idxmax(), "game"]),
    }


def plot_time_profiles(profiles: pd.DataFrame, out_dir: Path) -> None:
    """
    Plot importance by position in the game for the three methods.

    Parameters
    ----------
    profiles : pd.DataFrame
        Output of :func:`time_profiles`.
    out_dir : Path
        Figure directory.
    """
    width, _ = style.figure_size("single")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(width, width * 1.35))
    centres = (np.arange(N_POSITION_BINS) + 0.5) * 100 / N_POSITION_BINS
    for ax, method, ylabel in (
        (axes[0], "occlusion", "Contribution\n(winner logit)"),
        (axes[1], "attention", "Attention share"),
        (axes[2], "gradients", "Gradient share"),
    ):
        for role in (True, False):
            rows = profiles[
                (profiles["method"] == method) & (profiles["is_target"] == role)
            ].sort_values("position")
            x = centres[rows["position"].to_numpy()]
            mean = rows["mean"].to_numpy()
            sd = rows["sd"].fillna(0).to_numpy()
            ax.fill_between(
                x,
                mean - sd,
                mean + sd,
                color=ROLE_COLORS[role],
                alpha=style.BAND_ALPHA,
                linewidth=0,
            )
            ax.plot(
                x,
                mean,
                color=ROLE_COLORS[role],
                linestyle=ROLE_LINESTYLES[role],
                marker="o",
                markersize=2.5,
                label=ROLE_LABELS[role],
            )
        ax.set_ylabel(ylabel)
    axes[0].axhline(0, color=style.INK_SECONDARY, linewidth=0.6)
    axes[0].legend(loc="upper left")
    axes[2].set_xlabel("Position in the game (% of the kept game)")
    axes[2].set_xticks(np.arange(0, 101, 20))
    fig.align_ylabels(axes)
    style.save_figure(fig, out_dir, "importance_over_game")


def plot_channels(channels: pd.DataFrame, out_dir: Path) -> None:
    """
    Top stat channels of the winner by occlusion, with the gradient share.

    Parameters
    ----------
    channels : pd.DataFrame
        Output of :func:`channel_table`.
    out_dir : Path
        Figure directory.
    """
    top = channels[channels["is_target"]].head(TOP_CHANNELS).iloc[::-1]
    width, _ = style.figure_size("double")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(width, 0.16 * len(top) + 0.7))
    for ax, column, label in (
        (axes[0], "occlusion", "Contribution when set to its mean\n(winner logit)"),
        (axes[1], "gradient_share", "Share of absolute gradient attribution"),
    ):
        ax.barh(
            top["channel"],
            top[f"{column}_mean"],
            xerr=top[f"{column}_sd"].fillna(0),
            height=0.7,
            color=style.NEUTRAL_COLOR,
            error_kw={"elinewidth": 0.6, "ecolor": style.INK_SECONDARY},
        )
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].axvline(0, color=style.INK_SECONDARY, linewidth=0.6)
    style.save_figure(fig, out_dir, "channel_importance")


def plot_units(units: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """
    Units whose built and lost events most support the prediction.

    One panel per kind; each shows the units with the largest effect on the
    winner's logit when removed from the winner's stream, and the same units
    removed from the loser's stream.

    Parameters
    ----------
    units : pd.DataFrame
        Output of :func:`unit_table`.
    out_dir : Path
        Figure directory.

    Returns
    -------
    pd.DataFrame
        The plotted rows.
    """
    per_kind = TOP_UNITS // 2
    width, _ = style.figure_size("double")
    fig, axes = plt.subplots(1, len(UNIT_KINDS), figsize=(width, 0.19 * per_kind + 0.9))
    plotted = []
    for ax, (kind, title) in zip(np.atleast_1d(axes), UNIT_KINDS.items(), strict=True):
        part = units[units["kind"] == kind]
        common = part.groupby("unit")["games"].min() >= MIN_UNIT_GAMES
        eligible = part[part["unit"].map(common)]
        winner = eligible[eligible["is_target"]]
        ranked = winner.loc[winner["mean"].abs().sort_values(ascending=False).index]
        names = ranked["unit_name"].head(per_kind).tolist()[::-1]
        rows = eligible[eligible["unit_name"].isin(names)]
        plotted.append(rows)
        y = {name: i for i, name in enumerate(names)}
        for role, offset in ((True, 0.15), (False, -0.15)):
            role_rows = rows[rows["is_target"] == role]
            ax.errorbar(
                role_rows["mean"],
                role_rows["unit_name"].map(y) + offset,
                xerr=role_rows["sd"].fillna(0),
                fmt="o" if role else "s",
                color=ROLE_COLORS[role],
                markersize=3.5,
                elinewidth=0.6,
                label=ROLE_LABELS[role],
            )
        ax.set_yticks(range(len(names)), names)
        ax.axvline(0, color=style.INK_SECONDARY, linewidth=0.6)
        ax.set_xlabel(f"Contribution of {title}\n(winner logit)")
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].legend(loc="lower right")
    style.save_figure(fig, out_dir, "unit_importance")
    return pd.concat(plotted, ignore_index=True)


def plot_deletion(curve: pd.DataFrame, out_dir: Path) -> None:
    """
    Accuracy as each method's top-ranked minutes are deleted.

    Parameters
    ----------
    curve : pd.DataFrame
        Output of :func:`deletion_table`.
    out_dir : Path
        Figure directory.
    """
    fig, ax = plt.subplots(figsize=style.figure_size("single", 0.7))
    for method, (color, linestyle, label) in METHOD_STYLES.items():
        rows = curve[curve["method"] == method].sort_values("fraction")
        if rows.empty:
            continue
        ax.plot(
            rows["fraction"] * 100,
            rows["accuracy"] * 100,
            color=color,
            linestyle=linestyle,
            marker="o",
            markersize=2.5,
            label=f"{label} (area {rows['auc'].iloc[0] * 100:.1f})",
        )
    ax.set_xlabel("Minutes deleted, most important first (% of the game)")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="lower left")
    style.save_figure(fig, out_dir, "deletion_curves")


def plot_examples(
    tables: dict[str, pd.DataFrame],
    seed: int,
    examples: dict[str, int],
    out_dir: Path,
) -> None:
    """
    Minute-by-minute contributions of both players in the example games.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables.
    seed : int
        The served model's seed.
    examples : dict[str, int]
        Output of :func:`example_games`.
    out_dir : Path
        Figure directory.
    """
    minutes = tables["minute_occlusion"]
    minutes = minutes[minutes["seed"] == seed]
    width, _ = style.figure_size("double")
    fig, axes = plt.subplots(
        1, len(examples), figsize=(width, width * 0.3), sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, (name, game) in zip(axes, examples.items(), strict=True):
        rows = minutes[minutes["game"] == game]
        for role, offset in ((True, -0.2), (False, 0.2)):
            part = rows[rows["is_target"] == role]
            ax.bar(
                part["minute"] + offset,
                part["contribution"],
                width=0.4,
                color=ROLE_COLORS[role],
                hatch=None if role else "///",
                edgecolor="white",
                label=ROLE_LABELS[role],
            )
        ax.axhline(0, color=style.INK_SECONDARY, linewidth=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Game minute")
        ax.text(0.02, 0.95, name.capitalize(), transform=ax.transAxes, va="top")
    axes[0].set_ylabel("Contribution\n(winner logit)")
    axes[0].legend(loc="lower left")
    style.save_figure(fig, out_dir, "example_games")


def build_interpret_report(
    tables: dict[str, pd.DataFrame],
    unit_names: list[str],
    served_seed: int,
    out_dir: Path,
) -> dict[str, int]:
    """
    Write every table (CSV, LaTeX for units and channels) and figure.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Saved interpretation tables of one condition.
    unit_names : list[str]
        The model's unit vocabulary.
    served_seed : int
        The served model's seed (deletion curves, agreement, examples).
    out_dir : Path
        Condition directory (``tables/`` and ``figures/`` are created).

    Returns
    -------
    dict[str, int]
        The example games picked (empty without deletion curves).
    """
    style.apply_style(style.active_style())
    table_dir, figure_dir = out_dir / "tables", out_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)

    profiles = time_profiles(tables)
    profiles.to_csv(table_dir / "importance_over_game.csv", index=False)
    plot_time_profiles(profiles, figure_dir)

    channels = channel_table(tables)
    channels.to_csv(table_dir / "channel_importance.csv", index=False)
    plot_channels(channels, figure_dir)
    top_channels = channels[channels["is_target"]].head(TOP_CHANNELS)
    style.write_latex_table(
        top_channels[
            ["channel", "occlusion_mean", "occlusion_sd", "gradient_share_mean"]
        ].rename(
            columns={
                "channel": "Channel",
                "occlusion_mean": "Occlusion",
                "occlusion_sd": "SD",
                "gradient_share_mean": "Gradient share",
            }
        ),
        table_dir / "channel_importance.tex",
        caption="Winner's stat channels that most support the prediction: "
        "change of the winner logit when the channel is set to its mean "
        "(mean and sd over 5 seeds) and share of the absolute gradient "
        "attribution.",
        label="tab:interpret-channels",
    )

    units = unit_table(tables, unit_names)
    units.to_csv(table_dir / "unit_importance.csv", index=False)
    plotted = plot_units(units, figure_dir)
    if not plotted.empty:
        wide = plotted.pivot_table(
            index=["kind", "unit_name"],
            columns="is_target",
            values=["mean", "games"],
        )
        wide.columns = [
            f"{value}_{'winner' if role else 'loser'}" for value, role in wide.columns
        ]
        wide = wide.reset_index().sort_values(
            ["kind", "mean_winner"],
            key=lambda column: column.abs() if column.name == "mean_winner" else column,
            ascending=[True, False],
        )
        style.write_latex_table(
            wide.rename(columns={"kind": "Kind", "unit_name": "Unit"}),
            table_dir / "unit_importance.tex",
            caption="Units whose built or lost events most change the winner "
            "logit when removed from the winner's or the loser's stream (mean "
            "over 5 seeds), with the games containing such events.",
            label="tab:interpret-units",
        )

    examples: dict[str, int] = {}
    deletion = tables["deletion"]
    if not deletion.empty:
        curve = deletion_table(deletion)
        curve.to_csv(table_dir / "deletion_curves.csv", index=False)
        plot_deletion(curve, figure_dir)
        rank_agreement(tables, served_seed).to_csv(
            table_dir / "rank_agreement.csv", index=False
        )
        examples = example_games(tables, deletion)
        plot_examples(tables, served_seed, examples, figure_dir)

    check = tables["gradients_check"]
    relative = (check["total"] - check["gap"]).abs() / check["gap"].abs().clip(
        lower=1e-3
    )
    pd.DataFrame(
        {
            "median_relative_error": [float(relative.median())],
            "p95_relative_error": [float(relative.quantile(0.95))],
        }
    ).to_csv(table_dir / "gradients_completeness.csv", index=False)
    return examples
