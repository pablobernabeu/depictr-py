"""Weights, links, labels and orders that the diagnostic, survival and
classification plots have to carry from the fit or the data to the figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.collections import PathCollection
from plotnine.composition import Compose

import depictr as dp


def _panels(plot):
    """The panels of a plot or composition, in reading order."""
    if not isinstance(plot, Compose):
        return [plot]
    return [panel for item in plot for panel in _panels(item)]


# --- influence and weights --------------------------------------------------


def test_influence_measures_of_a_glm_are_those_of_r():
    # hatvalues(), rstandard(type = "pearson") and cooks.distance() in R 4.6 for
    # glm(yield ~ rainfall + fertiliser, Gamma("log"), crop_yield).
    fit = smf.glm('Q("yield") ~ rainfall + fertiliser', dp.crop_yield(),
                  family=sm.families.Gamma(sm.families.links.Log())).fit()
    d = dp.influence_plot(fit).data
    np.testing.assert_allclose(d["leverage"][:4], [
        0.02508970875, 0.00786969614, 0.01460039748, 0.01406026835], rtol=1e-5)
    np.testing.assert_allclose(d["studentised"][:4], [
        0.315349678, 0.379219528, -0.662323267, 0.935392493], rtol=1e-4)
    assert d["cooks"].max() == pytest.approx(0.0744387949, rel=1e-4)
    assert np.argmax(d["cooks"]) == 85
    last = _panels(dp.residual_diagnostics_plot(fit))[3].data
    np.testing.assert_allclose(last["leverage"], d["leverage"])


@pytest.mark.parametrize("weights", ["var_weights", "freq_weights"])
@pytest.mark.parametrize("family", [sm.families.Binomial, sm.families.Gaussian])
def test_rows_with_zero_weight_are_left_out(weights, family):
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=60)})
    d["y"] = rng.binomial(1, 0.5, 60)
    w = np.r_[np.zeros(5), np.ones(55)]
    fit = smf.glm("y ~ x", d, family=family(), **{weights: w}).fit()
    without = smf.glm("y ~ x", d[5:], family=family()).fit()
    got, want = dp.influence_plot(fit).data, dp.influence_plot(without).data
    # statsmodels counts a row with a zero var_weight in the residual degrees of
    # freedom, so its estimated scale is smaller, and the residuals larger.
    ratio = np.sqrt(fit.scale / without.scale)
    np.testing.assert_allclose(got["leverage"], want["leverage"], rtol=1e-6)
    np.testing.assert_allclose(got["studentised"] * ratio, want["studentised"],
                               rtol=1e-6)
    np.testing.assert_allclose(dp.qq_plot(fit).data["sample"] * ratio,
                               dp.qq_plot(without).data["sample"], rtol=1e-6)
    for glm_panels in (True, False):
        grid = dp.residual_diagnostics_plot(fit, glm_panels=glm_panels, seed=1)
        assert [len(p.data) for p in _panels(grid)][1:] == [55, 55, 55]


def test_fractional_binomial_weights_plot_deviance_residuals():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=60)})
    d["y"] = rng.binomial(1, 1 / (1 + np.exp(-d["x"])))
    w = rng.uniform(0.5, 1.5, 60)
    w[:4] = 0
    fit = smf.glm("y ~ x", d, family=sm.families.Binomial(), var_weights=w).fit()
    qq = _panels(dp.residual_diagnostics_plot(fit, seed=1))[2]
    assert qq.labels.y == "Deviance residuals"
    np.testing.assert_allclose(qq.data["sample"], np.sort(fit.resid_deviance[4:]))


def test_a_missing_value_does_not_move_the_quantiles():
    x = np.random.default_rng(1).normal(size=20)
    want = dp.qq_plot(x)
    got = dp.qq_plot(np.r_[x, np.nan, np.inf])
    pd.testing.assert_frame_equal(got.data, want.data)
    with pytest.raises(ValueError, match="no finite residuals"):
        dp.qq_plot([np.nan, np.nan])


# --- survival_plot ----------------------------------------------------------


def test_the_logrank_test_counts_the_groups_at_risk():
    pytest.importorskip("lifelines")
    # survival::survdiff() in R gives chi-squared 6.04204987 on 1 degree of
    # freedom, p = 0.0139690553: group c is censored before the first event.
    time = [*range(1, 11), *range(3, 13), 0.1, 0.2, 0.3]
    event = [1] * 10 + [1, 0] * 5 + [0] * 3
    group = ["a"] * 10 + ["b"] * 10 + ["c"] * 3
    p = dp.survival_plot(time, event, group=group, logrank=True)
    assert p.logrank_stat == pytest.approx(6.04204987)
    assert p.logrank_p == pytest.approx(0.0139690553)
    assert "χ²(1) = 6.0" in p.labels.subtitle
    alone = dp.survival_plot(time[10:], event[10:], group=group[10:], logrank=True)
    assert alone.logrank_p is None and alone.logrank_stat is None
    assert getattr(alone.labels, "subtitle", None) is None


def test_any_categorical_container_gives_the_groups():
    pytest.importorskip("lifelines")
    g = ["b", "a", "b", "a"]
    for group in (pd.Series(g, dtype="category"), pd.Categorical(g),
                  pd.CategoricalIndex(g)):
        p = dp.survival_plot([1, 2, 3, 4], [1, 0, 1, 1], group=group, logrank=False)
        assert list(p.data["group"].cat.categories) == ["a", "b"]


# --- classification ---------------------------------------------------------


def test_the_precision_recall_curve_follows_the_thresholds():
    pytest.importorskip("sklearn")
    y = [1, 0, 1, 0, 0, 1, 0, 1]
    s = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    fig = dp.pr_curve_plot(y, s).draw(show=False)
    line = np.asarray([ln.get_xydata() for ln in fig.axes[0].lines
                       if len(ln.get_xydata()) > 2][0])
    plt.close(fig)
    if line[0, 0] > line[-1, 0]:
        line = line[::-1]
    # Counted by hand as the threshold falls past one score after another.
    want = [(0, 1), (0.25, 1), (0.25, 1 / 2), (0.5, 2 / 3), (0.5, 2 / 4),
            (0.5, 2 / 5), (0.75, 3 / 6), (0.75, 3 / 7), (1, 4 / 8)]
    np.testing.assert_allclose(line, want)


@pytest.mark.parametrize("labels", [("true", "false"), ("count", "other"),
                                    ("predicted", "label")])
def test_a_confusion_matrix_takes_any_class_label(labels):
    pytest.importorskip("sklearn")
    a, b = labels
    d = dp.confusion_matrix_plot([a, b, a, a], [a, a, b, a]).data
    cells = {(t, p): n for t, p, n in zip(d["true"], d["predicted"], d["count"],
                                          strict=True)}
    assert cells == {(a, a): 2, (a, b): 1, (b, a): 1, (b, b): 0}


@pytest.mark.parametrize("missing", [np.nan, None, pd.NA])
@pytest.mark.parametrize("labels", [(0, 1), ("no", "yes")])
def test_a_confusion_matrix_refuses_a_missing_class_by_name(labels, missing):
    pytest.importorskip("sklearn")
    a, b = labels
    whole, broken = [a, b, a, b], [a, b, a, missing]
    with pytest.raises(ValueError, match="`y_true` holds a missing value"):
        dp.confusion_matrix_plot(broken, whole)
    with pytest.raises(ValueError, match="`y_pred` holds a missing value"):
        dp.confusion_matrix_plot(pd.Series(whole), pd.Series(broken, dtype=object))
    with pytest.raises(ValueError, match="`y_true` holds a missing value"):
        dp.confusion_matrix_plot(pd.Categorical(broken, categories=[a, b]), whole)


@pytest.mark.parametrize("plot", [
    dp.roc_curve_plot, dp.pr_curve_plot, dp.calibration_plot, dp.gain_plot,
    dp.lift_plot, dp.threshold_plot])
def test_the_curves_refuse_a_missing_outcome_or_score(plot):
    pytest.importorskip("sklearn")
    y, score = [0, 1, 0, 1, 1, 0], [0.1, 0.8, 0.4, 0.6, 0.3, 0.2]
    for missing in (np.nan, None, pd.NA):
        with pytest.raises(ValueError, match="`y_true` (holds a missing|must hold)"):
            plot([0, 1, 0, 1, missing, 0], score)
        with pytest.raises(ValueError, match="`y_score` (holds a missing|must hold)"):
            plot(y, [0.1, 0.8, missing, 0.6, 0.3, 0.2])
    with pytest.raises(ValueError, match="must have the same length"):
        plot(y, score[:-1])
    # A nullable column without a gap is read as numbers.
    nullable = plot(pd.Series(y, dtype="Int64"), pd.Series(score, dtype="Float64"))
    pd.testing.assert_frame_equal(nullable.data, plot(y, score).data)


# --- point areas ------------------------------------------------------------


def _drawn_areas(plot):
    """The areas of the points, in the units of matplotlib, in data order."""
    fig = plot.draw(show=False)
    areas = np.concatenate([c.get_sizes() for c in fig.axes[0].collections
                            if isinstance(c, PathCollection)])
    plt.close(fig)
    return areas


def test_calibration_points_have_areas_in_proportion_to_their_cases():
    rng = np.random.default_rng(1)
    score = rng.uniform(size=95)
    p = dp.calibration_plot((rng.uniform(size=95) < score).astype(int), score)
    n = p.data["n"].to_numpy()
    assert set(n) == {9, 10}
    areas = _drawn_areas(p)
    # The outline adds a constant to every radius, so the ratio is near, not equal.
    np.testing.assert_allclose(areas[n == 9][0] / areas[n == 10][0], 0.9, atol=0.02)


def test_influence_points_have_areas_in_proportion_to_cooks_distance():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    fit = smf.ols("y ~ x", pd.DataFrame({"x": x, "y": [2.0, 3.0, 1.0, 2.0]})).fit()
    cooks = fit.get_influence().cooks_distance[0]
    areas = _drawn_areas(dp.influence_plot(fit))
    # 0.276 / 0.389, by hand from the leverages 0.7 and 0.3.
    np.testing.assert_allclose(cooks.min() / cooks.max(), 0.708, atol=0.001)
    np.testing.assert_allclose(areas.min() / areas.max(), 0.708, atol=0.03)
