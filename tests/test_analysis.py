import numpy as np
import pandas as pd
import pytest

from analysis import interp_at, matched_frontier


def test_frontier_staircase():
    # Points: (acc, y). (0.70, 0.90) dominates (0.65, 0.80), which drops out;
    # the frontier interpolates between the remaining points, is flat to the
    # left of the least accurate one, and is undefined beyond the most accurate.
    acc = np.array([0.60, 0.65, 0.70, 0.80])
    y = np.array([0.95, 0.80, 0.90, 0.70])
    assert interp_at(acc, y, 0.65) == pytest.approx(0.925)
    assert interp_at(acc, y, 0.75) == 0.80
    assert interp_at(acc, y, 0.55) == 0.95
    assert np.isnan(interp_at(acc, y, 0.85))


def test_matched_frontier_recovers_known_gap():
    # Sweep arms a, b trade accuracy for agreement: (0.6, 0.9) and (0.8, 0.7).
    # The target sits at accuracy 0.7 with agreement 0.85, i.e. +0.05 above
    # the line between them. Trial noise is paired (same shift in all arms).
    rng = np.random.default_rng(0)
    rows = []
    for t in range(40):
        e = rng.normal(0, 0.01)
        for arm, acc, ag in (("a", 0.6, 0.9), ("b", 0.8, 0.7), ("x", 0.7, 0.85)):
            rows.append(dict(trial=t, arm=arm, acc=acc + e, agree=ag + e))
    est, se, cover = matched_frontier(pd.DataFrame(rows), ["a", "b"], "x", n_boot=200)
    assert abs(est - 0.05) < 0.005
    assert se < 0.01 and cover == 1.0


def test_frontier_uses_highest_agreement_at_duplicate_accuracy():
    acc = np.array([0.5, 0.5, 0.6])
    agree = np.array([0.75, 0.90, 0.65])
    for order in ([0, 1, 2], [1, 0, 2]):
        assert interp_at(acc[order], agree[order], 0.5) == pytest.approx(0.90)
        assert interp_at(acc[order], agree[order], 0.55) == pytest.approx(0.775)


def test_nonmonotone_dropout_sweep_has_two_agreement_matches():
    import analysis

    curve = pd.DataFrame(
        {"agree": [0.7, 0.9, 0.6], "acc": [0.6, 0.7, 0.8]}, index=[0.1, 0.3, 0.6]
    )
    matches = analysis.agreement_matches(curve, 0.8)
    np.testing.assert_allclose(matches, [(0.2, 0.65), (0.4, 0.7 + 0.1 / 3)])
    np.testing.assert_allclose(analysis.agreement_matches(curve, 0.9), [(0.3, 0.7)])
    assert analysis.agreement_matches(curve, 0.95) == []


def test_targeting_reports_undefined_log_variance_ratios(monkeypatch):
    import analysis

    names = ["DCT lam=5", "DCT lam=15", "dropout=0.5", "dropout=0.7", "wd=10"]
    arrays = {name: np.array([3.0, 0.0, 1.0, 1.0]) for name in names}
    arrays[analysis.REF] = np.arange(4.0)

    def stats(var, _, __):
        return var, np.arange(4.0), np.arange(4.0)

    monkeypatch.setattr(analysis, "point_stats", stats)
    df = analysis.targeting_table("sim", arrays, arrays, None, n_bins=1)
    row = df.loc[df.stat == "mean log reduction"].iloc[0]
    assert row.n_points == row.excluded == 2
    assert row.value == pytest.approx(np.log(6) / 2)


def test_identical_clipped_probabilities_have_zero_variance():
    import analysis

    p = np.tile(np.array([0, 1], dtype=np.float32), (30, 1))
    variance, _, _ = analysis.point_stats([p], [[]], np.array([True]))
    assert variance[0] == 0
