"""Tests for the outcome metrics, clustered bootstrap and paired tests."""

import numpy as np
import pytest
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score

from latent_trainer.evaluation import metrics as m


def _data(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    logits = rng.normal(0, 1, n) + 1.5 * (labels - 0.5)
    return labels, logits


def test_accuracy_logit_zero_predicts_player_2():
    """A logit of exactly 0 predicts player 2, as in training."""
    assert m.accuracy(np.array([0, 1]), np.array([0.0, 0.0])) == 0.5
    assert m.accuracy(np.array([1, 0]), np.array([0.1, -0.1])) == 1.0


def test_auc_matches_sklearn_and_is_nan_for_one_class():
    """AUC equals sklearn's and is NaN when only one class is present."""
    labels, logits = _data()
    assert m.auc(labels, logits) == pytest.approx(roc_auc_score(labels, logits))
    assert np.isnan(m.auc(np.ones(5), np.arange(5.0)))


def test_log_loss_matches_sklearn_and_survives_huge_logits():
    """Log-loss equals sklearn's and stays finite for extreme logits."""
    labels, logits = _data()
    expected = sk_log_loss(labels, m.sigmoid(logits))
    assert m.log_loss(labels, logits) == pytest.approx(expected)
    assert np.isfinite(m.log_loss(np.array([1, 0]), np.array([-1e4, 1e4])))


def test_brier_and_ece_of_a_calibrated_constant():
    """A calibrated constant forecast has the known Brier score and zero ECE."""
    labels = np.array([1] * 7 + [0] * 3)
    logits = np.full(10, np.log(0.7 / 0.3))
    assert m.brier(labels, logits) == pytest.approx(0.21)
    assert m.ece(labels, logits) == pytest.approx(0.0, abs=1e-12)


def _brute_delong(scores_a, scores_b, labels):
    """DeLong covariance from its definition, O(m*n)."""
    pos, neg = labels == 1, labels == 0

    def components(s):
        psi = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (
            s[pos][:, None] == s[neg][None, :]
        )
        return psi.mean(axis=1), psi.mean(axis=0), psi.mean()

    v10a, v01a, auc_a = components(scores_a)
    v10b, v01b, auc_b = components(scores_b)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    cov = s10 / pos.sum() + s01 / neg.sum()
    return auc_a, auc_b, cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]


def test_delong_matches_its_definition_with_ties():
    """Fast DeLong equals the O(m*n) definition, ties included."""
    labels, logits_a = _data(200, seed=1)
    rng = np.random.default_rng(2)
    logits_b = np.round(logits_a + rng.normal(0, 0.8, 200), 1)  # rounded: ties
    result = m.delong_test(labels, logits_a, logits_b)
    auc_a, auc_b, variance = _brute_delong(logits_a, logits_b, labels)
    assert result["auc_a"] == pytest.approx(auc_a)
    assert result["auc_b"] == pytest.approx(auc_b)
    assert result["z"] == pytest.approx((auc_a - auc_b) / np.sqrt(variance))


def test_delong_of_identical_models_is_not_significant():
    """Identical scores give a zero difference and p = 1."""
    labels, logits = _data()
    result = m.delong_test(labels, logits, logits)
    assert result["diff"] == 0.0 and result["p"] == 1.0


def test_mcnemar_counts_and_exact_p():
    """Discordant counts and the exact binomial p-value."""
    labels = np.ones(30, dtype=int)
    logits_a = np.ones(30)
    logits_b = np.where(np.arange(30) < 10, -1.0, 1.0)  # B misses 10 games
    result = m.mcnemar_test(labels, logits_a, logits_b)
    assert (result["only_a"], result["only_b"]) == (10, 0)
    assert result["p"] == pytest.approx(2 * 0.5**10)
    assert m.mcnemar_test(labels, logits_a, logits_a)["p"] == 1.0


def test_holm_adjustment():
    """Holm adjusted p-values on a textbook example."""
    assert m.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert m.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_cluster_bootstrap_ignores_duplicates_within_a_cluster():
    """Tripling every game inside its own series must not narrow the interval."""
    labels, logits = _data(150, seed=3)
    series = np.arange(150)
    single = m.cluster_bootstrap(
        lambda idx: m.accuracy(labels[idx], logits[idx]), series, n_boot=300
    )
    labels3, logits3 = np.repeat(labels, 3), np.repeat(logits, 3)
    tripled = m.cluster_bootstrap(
        lambda idx: m.accuracy(labels3[idx], logits3[idx]),
        np.repeat(series, 3),
        n_boot=300,
    )
    assert tripled == pytest.approx(single)


def test_undefined_statistic_gets_an_undefined_interval():
    """A one-class group has no AUC on any resample, so its bounds are NaN."""
    labels, logits = np.ones(6, dtype=int), np.arange(6.0)
    value, low, high = m.cluster_bootstrap(
        lambda idx: m.auc(labels[idx], logits[idx]), np.arange(6), n_boot=20
    )
    assert np.isnan(value) and np.isnan(low) and np.isnan(high)


def test_summarise_reports_every_metric_with_an_interval():
    """Every metric comes with an interval around its value."""
    labels, logits = _data()
    out = m.summarise(labels, logits, clusters=np.arange(len(labels)) // 3, n_boot=200)
    assert out["n"]["value"] == len(labels)
    for name in m.METRICS:
        assert out[name]["low"] <= out[name]["value"] <= out[name]["high"]
