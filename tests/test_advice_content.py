"""Tests of the advice-content definitions (Part D) on synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from latent_trainer.evaluation import advice_content as content
from latent_trainer.evaluation.advice_outcome import alignment


def test_participation_counts_equal_channels():
    """One channel gives 1, k equal channels give k, no advice gives NaN."""
    w = np.array(
        [
            [3.0, 0.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, np.nan],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    got = content.participation(w)
    assert got[0] == pytest.approx(1.0)
    assert got[1] == pytest.approx(3.0)
    assert np.isnan(got[2])


def test_phase_edges():
    """360 s starts mid and 720 s starts late."""
    got = content.phase_of(np.array([0.0, 359.9, 360.0, 719.9, 720.0, 3000.0]))
    assert list(got) == ["early", "early", "mid", "mid", "late", "late"]


def test_cell_r2_constant_per_cell_is_one_and_singletons_excluded():
    """Advice fixed by the cell explains everything; a lone row is left out."""
    cells = np.array(["a", "a", "b", "b", "b", "c"])
    u = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ]
    )
    got = content.cell_r2(u, cells)
    assert got["r2_cell"] == pytest.approx(1.0)
    assert got["player_share"] == pytest.approx(0.0)
    assert (got["n"], got["n_cells"], got["n_singletons"]) == (5, 2, 1)


def test_cell_r2_noise_is_near_zero():
    """Advice unrelated to the cell gives R2 near 0."""
    rng = np.random.default_rng(0)
    u = content.unit(rng.normal(size=(4000, 5)))
    cells = rng.integers(0, 10, size=4000).astype(str)
    assert content.cell_r2(u, cells)["r2_cell"] < 0.01


def test_residual_is_orthogonal_to_a_and_zero_for_a():
    """The residual has no part along A; advice equal to A leaves nothing."""
    rng = np.random.default_rng(1)
    w_a = rng.normal(size=(50, 6))
    w = rng.normal(size=(50, 6))
    w[:, 5] = np.nan
    r = content.residual(w, w_a)
    assert np.isnan(r[:, 5]).all()
    dot = np.nansum(r * np.where(np.isfinite(r), w_a, 0.0), axis=1)
    assert np.allclose(dot, 0.0, atol=1e-12)
    assert np.allclose(content.residual(3.0 * w_a, w_a), 0.0, atol=1e-12)


def test_row_cosine_uses_shared_channels():
    """Cosine is taken on channels finite in both rows."""
    first = np.array([[1.0, 0.0, np.nan], [1.0, 1.0, 5.0]])
    second = np.array([[2.0, 0.0, 1.0], [-1.0, -1.0, np.nan]])
    assert np.allclose(content.row_cosine(first, second), [1.0, -1.0])


def _partner_setup(seed: int = 2):
    """
    Build rows whose saved nulls come from known partners.

    Parameters
    ----------
    seed : int
        Seed of the synthetic data.

    Returns
    -------
    tuple
        observed, advice, scale, groups, games and the planted partner.
    """
    rng = np.random.default_rng(seed)
    n, c = 40, 5
    observed = rng.normal(size=(n, c))
    advice = rng.normal(size=(n, c))
    scale = rng.uniform(0.5, 2.0, size=(n, c))
    groups = np.repeat(["g0", "g1"], n // 2)
    games = np.arange(n) // 2
    half = n // 2
    planted = np.array([(i + 4) % half + (i // half) * half for i in range(n)])
    return observed, advice, scale, groups, games, planted


def test_recover_partners_finds_the_planted_partner():
    """Every saved null maps back to the row it was computed from."""
    observed, advice, scale, groups, games, planted = _partner_setup()
    saved = np.array(
        [alignment(observed[i], advice[j], scale[i]) for i, j in enumerate(planted)]
    )
    saved[0] = np.nan
    partner, status, _ = content.recover_partners(
        saved, observed, advice, scale, groups, games
    )
    assert status[0] == "none" and partner[0] == -1
    assert (partner[1:] == planted[1:]).all()
    assert (status[1:] == "unique").all()


def test_recover_partners_reports_ties_and_corruption():
    """Duplicate advice gives a tie (lowest row); a changed null is unmatched."""
    observed, advice, scale, groups, games, planted = _partner_setup()
    # Rows 6 and 8 (other games, same group) give identical advice:
    advice[8] = advice[6]
    saved = np.array(
        [alignment(observed[i], advice[j], scale[i]) for i, j in enumerate(planted)]
    )
    tied = int(np.flatnonzero(planted == 8)[0])
    saved[3] += 1e-9
    partner, status, ties = content.recover_partners(
        saved, observed, advice, scale, groups, games
    )
    assert status[tied] == "tie" and partner[tied] == 6 and ties[tied] == [6, 8]
    assert status[3] == "unmatched" and partner[3] == -1


def test_steps_of_a_straight_decoded_path_rank_like_the_whole():
    """A linear decoder gives every step the full change's ranking."""
    direction = np.array([5.0, -3.0, 1.0, 0.5])
    t = np.linspace(0.0, 1.0, 20)[:, None]
    decoded = np.array([1.0, 2.0, 3.0, 4.0]) + t * direction
    rho, same = content.step_rankings(decoded)
    assert len(rho) == 19
    assert np.allclose(rho, 1.0)
    assert same


def test_steps_ignore_zero_steps_and_missing_channels():
    """A zero step names no channel; a channel with NaN is dropped."""
    decoded = np.array(
        [[0.0, 0.0, np.nan], [2.0, 1.0, 0.0], [2.0, 1.0, 1.0], [4.0, 2.0, 2.0]]
    )
    rho, same = content.step_rankings(decoded)
    assert np.isnan(rho[1])
    assert same


def test_summarise_steps_handles_ragged_paths():
    """First, middle and last are taken per path."""
    rhos = [np.array([0.1, 0.5, 0.9]), np.array([0.3, 0.7])]
    got = content.summarise_steps(rhos, [True, False], "s").set_index("step")
    assert got.loc["first", "rho_median"] == pytest.approx(0.2)
    assert got.loc["middle", "rho_median"] == pytest.approx(0.6)
    assert got.loc["last", "rho_median"] == pytest.approx(0.8)
    assert got.loc["all", "n"] == 5
    assert got.loc["all", "share_same_top1"] == pytest.approx(0.5)


def test_channel_table_counts_top_channels():
    """Top-1 and top-3 shares and the signed mean of the unit advice."""
    w = np.array([[3.0, -1.0, 0.5, 0.0], [-0.1, -4.0, 0.2, 1.0]])
    phases = np.array(["early", "late"])
    got = content.channel_table(w, ["a", "b", "c", "d"], phases, "x")
    overall = got[got["phase"] == "all"].set_index("channel")
    assert overall.loc["a", "top1_share"] == 0.5
    assert overall.loc["b", "top1_share"] == 0.5
    assert overall.loc["b", "top3_share"] == 1.0
    assert overall.loc["b", "mean_signed_u"] < 0
    assert set(got["phase"]) == {"all", "early", "late"}


def test_trivial_advice_scaled_and_raw():
    """Scaled advice is equal per raised channel; raw advice is +1."""
    scale = np.array([[2.0, 4.0, 8.0]])
    names = ["a", "b", "c"]
    scaled = content.trivial_advice(names, scale, ("a", "b"))
    assert np.allclose(content.scaled(scaled, scale), [[1.0, 1.0, 0.0]])
    raw = content.trivial_advice(names, scale, ("a", "b"), raw=True)
    assert np.allclose(raw, [[1.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        content.trivial_advice(names, scale, ("z",))


def test_gate_fails_on_a_perturbed_alignment():
    """The gate passes on consistent inputs and stops on any change."""
    observed, advice, scale, *_ = _partner_setup()
    arrays = {"observed": observed, "scale": scale, "X": advice}
    states = pd.DataFrame(
        {
            "align_X": [
                alignment(observed[i], advice[i], scale[i])
                for i in range(len(observed))
            ]
        }
    )
    assert content.gate_alignments(states, arrays, ["X"]) == {"X": len(observed)}
    states.loc[5, "align_X"] += 1e-12
    with pytest.raises(ValueError):
        content.gate_alignments(states, arrays, ["X"])


def test_command_refuses_a_non_validation_run(tmp_path, monkeypatch):
    """advice-content reads only validation advice runs."""
    import latent_trainer.evaluation.__main__ as evaluation

    folder = tmp_path / "runs" / "exp"
    folder.mkdir(parents=True)
    results = folder / "final_results.json"
    results.write_text(json.dumps({"served": {"seed": 1, "checkpoint": "x"}}))
    advice = tmp_path / "eval" / "exp" / "advice_outcome_test_x"
    advice.mkdir(parents=True)
    for name in ("states.parquet", "advice.npz", "summary.csv"):
        (advice / name).write_text("")
    (advice / "run_info.json").write_text(json.dumps({"split": "test"}))
    monkeypatch.setattr(evaluation, "OUTPUT_DIR", tmp_path)
    out = CliRunner().invoke(
        evaluation.cli,
        ["advice-content", "--results", str(results), "--advice_run", advice.name],
    )
    assert out.exit_code != 0 and "validation advice run only" in out.output
    assert not (tmp_path / "eval" / "exp" / "advice_content_val").exists()
