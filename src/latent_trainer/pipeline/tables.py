"""Collect the tables the paper reports into one folder, with an index."""

from __future__ import annotations

import shutil
from pathlib import Path

# (paper item, path under output/eval/; "{exp}" is the served experiment):
PAPER_TABLES = (
    ("Architecture comparison", "architectures_val/summary.csv"),
    ("Architecture selection", "architectures_val/selection.json"),
    ("AUC per minute, per architecture", "architectures_val/minute_auc.csv"),
    ("Calibration (val)", "{exp}/calibration_val/tables/calibration.csv"),
    ("Latent probes over time", "{exp}/atlas_val/tables/probe.csv"),
    ("Free-dim probe (mean vs sample)", "{exp}/free_probe_val/summary.csv"),
    ("WPA concentration", "{exp}/wpa_val/tables/concentration.csv"),
    ("WPA jumps vs fights", "{exp}/wpa_val/tables/jumps_vs_fights.csv"),
    ("Moments (val)", "{exp}/moments_val/tables/summary.csv"),
    ("Tail check", "tail_check_train/collapse_medians.csv"),
    ("Strategies at 5 min, 5 seeds", "{exp}/paths_val/5min_5seed/strategies_5seed.csv"),
    (
        "Strategies at 10 min, 5 seeds",
        "{exp}/paths_val/10min_5seed/strategies_5seed.csv",
    ),
    (
        "Strategies at moments, 5 seeds",
        "{exp}/paths_val/moments_end_5seed/strategies_5seed.csv",
    ),
    ("Part A: causes per moment", "{exp}/moment_causes_val_all/tables/per_moment.csv"),
    ("Part A: deletion test", "{exp}/moment_causes_val_all/tables/deletion.csv"),
    ("Part C: neighbours per moment", "{exp}/neighbours_val_all/per_moment.csv"),
    ("Part B: recovered share", "{exp}/moment_pricing_val_all/summary.csv"),
    ("Part B: by A-C agreement", "{exp}/moment_pricing_val_all/by_agreement.csv"),
    (
        "Real-outcome advice test (controllable)",
        "{exp}/advice_outcome_val_controllable_allmoments/summary.csv",
    ),
    (
        "Real-outcome advice test (all channels)",
        "{exp}/advice_outcome_val_allmoments/summary.csv",
    ),
    ("Staircase first step vs others", "{exp}/staircase_order_val/compare.csv"),
    ("Staircase first step: verdict", "{exp}/staircase_order_val/verdict.csv"),
    ("Feedback confidence mix", "{exp}/feedback_val_all/summary.csv"),
    (
        "Confidence vs real outcome",
        "{exp}/feedback_val_all/confidence_vs_outcome.csv",
    ),
    ("Feedback examples", "{exp}/feedback_val_all/examples.md"),
    ("Path geometry per strategy", "{exp}/path_geometry_val/summary.csv"),
    ("Path geometry, 5 seeds", "{exp}/path_geometry_val/summary_seeds.csv"),
    (
        "Path geometry vs real outcome",
        "{exp}/path_geometry_val/outcome_interaction.csv",
    ),
    ("Test: overall", "{exp}/test/tables/overall.csv"),
    ("Test: readability per minute", "{exp}/test/tables/readability.csv"),
    ("Test: calibration", "{exp}/test/tables/calibration.csv"),
    ("Test: per matchup", "{exp}/test/tables/matchup.csv"),
    ("Test: per game length", "{exp}/test/tables/duration.csv"),
    ("Test: player overlap", "{exp}/test/tables/experience.csv"),
    ("Test: moments", "{exp}/moments_test/tables/summary.csv"),
    ("Test: feedback", "{exp}/feedback_test_all/summary.csv"),
    (
        "Test: advice test",
        "{exp}/advice_outcome_test_controllable_allmoments/summary.csv",
    ),
    ("Test: frozen path hypotheses", "{exp}/path_geometry_test/confirm.csv"),
    ("Test: frozen staircase hypothesis", "{exp}/staircase_order_test/confirm.csv"),
    ("Test: WPA jumps vs fights", "{exp}/wpa_test/tables/jumps_vs_fights.csv"),
    ("Test: Part A deletion test", "{exp}/moment_causes_test_all/tables/deletion.csv"),
    ("Test: strategies at moments", "{exp}/paths_test/moments_end/breakdown.csv"),
    ("Test: route realism", "{exp}/realism_test/summary.csv"),
    ("Test: frozen realism hypotheses", "{exp}/realism_test/confirm.csv"),
    ("Test: free-dim probe", "{exp}/free_probe_test/summary.csv"),
    ("Test: readability, served model", "{exp}/test/tables/readability_served.csv"),
    ("Test: frozen free-dim probe hypothesis", "{exp}/free_probe_test/confirm.csv"),
    ("Amateurs: overall", "{exp}/ood/tables/overall.csv"),
    ("Amateurs: readability per minute", "{exp}/ood/tables/readability.csv"),
    ("Amateurs: calibration", "{exp}/ood/tables/calibration.csv"),
    ("Amateurs: moments", "{exp}/moments_ood/tables/summary.csv"),
    ("Amateurs: feedback", "{exp}/feedback_ood_d4000/summary.csv"),
    ("Amateurs: advice test", "{exp}/advice_outcome_ood_controllable/summary.csv"),
    ("Amateurs: frozen path hypotheses", "{exp}/path_geometry_ood/confirm.csv"),
    (
        "Amateurs: frozen staircase hypothesis",
        "{exp}/staircase_order_ood/confirm.csv",
    ),
    ("Amateurs: route realism", "{exp}/realism_ood/summary.csv"),
    ("Amateurs: frozen realism hypotheses", "{exp}/realism_ood/confirm.csv"),
    ("Amateurs: readability, served model", "{exp}/ood/tables/readability_served.csv"),
    ("Part D: channels the advice names", "{exp}/advice_content_val/d1_channels.csv"),
    ("Part D: effective channels", "{exp}/advice_content_val/d1_effective.csv"),
    ("Part D: cosine to A", "{exp}/advice_content_val/d2_cosine_vs_A.csv"),
    ("Part D: player-specific share", "{exp}/advice_content_val/d3_player_share.csv"),
    ("Part D: trivial advice", "{exp}/advice_content_val/d4_trivial.csv"),
    ("Part D: advice vs trivial", "{exp}/advice_content_val/d4_vs_trivial.csv"),
    ("Part D: advice beyond A", "{exp}/advice_content_val/d5_residual.csv"),
    ("Part D: step rankings", "{exp}/advice_content_val/d6_step_rankings.csv"),
    ("Part E: tail cut, seed means", "tail_cut_val/tail.csv"),
    ("Part E: AUC per share of the game", "tail_cut_val/share_curve.csv"),
    ("Part E: no cut minus cut", "tail_cut_val/diff.csv"),
)


def collect_tables(output: Path, experiment: str, out_dir: Path) -> list[str]:
    """
    Copy the reported tables into one folder and index them.

    Each table keeps its file and gets a flat name (``01_<folder>_<file>``);
    ``index.md`` lists every item with its source, and the items not
    produced yet as missing.

    Parameters
    ----------
    output : Path
        Output root.
    experiment : str
        Served experiment.
    out_dir : Path
        Destination (``output/paper``).

    Returns
    -------
    list[str]
        Items that are missing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Paper tables ({experiment})",
        "",
        "| # | Item | File | Source |",
        "|---|---|---|---|",
    ]
    missing = []
    for number, (item, pattern) in enumerate(PAPER_TABLES, start=1):
        relative = pattern.format(exp=experiment)
        source = output / "eval" / relative
        if not source.exists():
            missing.append(item)
            lines.append(f"| {number} | {item} | missing | eval/{relative} |")
            continue
        name = f"{number:02d}_" + relative.replace("/", "_")
        shutil.copyfile(source, out_dir / name)
        lines.append(f"| {number} | {item} | {name} | eval/{relative} |")
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(PAPER_TABLES) - len(missing)} tables in {out_dir}; missing: {missing}")
    return missing
