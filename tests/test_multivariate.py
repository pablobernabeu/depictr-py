"""The multivariate plots build a figure, and the PCA biplot draws its loadings faithfully."""

import copy
import io
import warnings
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_hex
from matplotlib.text import Text
from plotnine import coord_fixed, ggplot, theme
from plotnine.exceptions import PlotnineWarning

from depictr._checks import _is_constant
from depictr.data import crop_yield, wellbeing_survey
from depictr.multivariate import (
    _standardise,
    cluster_plot,
    dendrogram_plot,
    pca_plot,
    scree_plot,
    silhouette_plot,
)
from depictr.palette import depictr_palette

# scikit-learn is the optional [classification] extra rather than a core
# dependency, so the tests of the sklearn-backed plots (PCA, k-means and the
# silhouettes) each skip when it is absent, as the rest of the suite does for
# its optional back-ends. The dendrogram is deliberately not among them: its
# documented contract is that scipy, a core dependency, is all it needs, so its
# tests run everywhere, including the minimum-versions CI job that installs the
# core floors alone.

WB = wellbeing_survey()
NUM = ["age", "income", "stress", "sleep_hours", "life_satisfaction"]


def _builds(p):
    assert isinstance(p, ggplot)
    p.draw(show=False)
    return True


def test_pca_plot_with_and_without_group():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    assert _builds(pca_plot(WB, cols=NUM))
    assert _builds(pca_plot(WB, cols=NUM, group="region", title="PCA"))


def test_pca_plot_default_numeric_columns():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    assert _builds(pca_plot(WB))


def _pca(frame):
    """Scores and unit loadings (one row per variable) on PC1 and PC2."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    scores = pca.fit_transform(_standardise(frame))
    return scores, pca.components_.T


def _draw_laid_out(p, size=(7, 4.5)):
    """Draw `p` at `size` inches and return its panel axes in final position.

    plotnine lays the panel out when the figure is rendered, so the figure is
    saved to a buffer first. Only then does the data-to-display transform carry
    the panel's final shape.
    """
    fig = (p + theme(figure_size=size)).draw(show=False)
    fig.savefig(io.BytesIO(), format="png")
    return fig.axes[0]


def _drawn_arrows(ax):
    """The loading arrows as drawn: an array of (variable, start/end, x/y)."""
    (arrows,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    return arrows, np.array(arrows.get_segments())


def _angles(seg):
    return np.arctan2(seg[:, 1, 1] - seg[:, 0, 1], seg[:, 1, 0] - seg[:, 0, 0])


def test_pca_plot_arrows_point_along_the_loadings():
    # The arrows were once scaled by a separate factor on each axis (8.43 for
    # PC1 and 3.81 for PC2 on the wellbeing_survey() of 0.3.0), which bent them
    # by up to 22 degrees. One factor for both axes keeps each arrow on its
    # loading's direction.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    scores, load = _pca(WB[NUM].dropna())
    _, seg = _drawn_arrows(_draw_laid_out(pca_plot(WB, cols=NUM, group="region")))
    np.testing.assert_allclose(
        _angles(seg), np.arctan2(load[:, 1], load[:, 0]), rtol=0, atol=1e-9
    )
    # The factor is the R twin's: the largest coordinate of any arrow is three
    # quarters of the largest absolute score.
    mult = 0.75 * np.abs(scores).max() / np.abs(load).max()
    np.testing.assert_allclose(seg[:, 1, :], load * mult, rtol=0, atol=1e-9)


def test_pca_plot_fixes_the_aspect_ratio():
    # With a free aspect ratio, the device stretches one axis against the other
    # and the arrows' angles on the page drift from their angles in the data.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    p = pca_plot(WB, cols=NUM, group="region")
    assert isinstance(p.coordinates, coord_fixed)
    assert p.coordinates.ratio == 1
    for size in [(8, 4), (4, 8)]:
        ax = _draw_laid_out(p, size)
        _, seg = _drawn_arrows(ax)
        on_page = np.array([ax.transData.transform(s) for s in seg])
        np.testing.assert_allclose(_angles(on_page), _angles(seg), rtol=0, atol=1e-9)


def test_pca_plot_labels_sit_beyond_their_arrows():
    # Each label continues its own arrow outward by 8% of the largest absolute
    # score, as in the R twin, so it names the arrow it sits on.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    scores, load = _pca(WB[NUM].dropna())
    ax = _draw_laid_out(pca_plot(WB, cols=NUM))
    _, seg = _drawn_arrows(ax)
    tip = seg[:, 1, :]
    at = {t.get_text(): np.asarray(t.get_position(), dtype=float) for t in ax.texts}
    labels = np.array([at[name.replace("_", " ")] for name in NUM])
    np.testing.assert_allclose(
        np.arctan2(labels[:, 1], labels[:, 0]), np.arctan2(load[:, 1], load[:, 0]),
        rtol=0, atol=1e-9,
    )
    np.testing.assert_allclose(
        np.hypot(*labels.T) - np.hypot(*tip.T), 0.08 * np.abs(scores).max(), rtol=1e-9
    )


def test_pca_plot_zero_length_arrow_keeps_its_label_at_the_origin():
    # A constant column loads on neither component, so its arrow has no
    # direction to continue. Dividing by the arrow's length would put the label
    # at NaN, and plotnine would drop it with a warning.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    frame = WB[NUM].dropna().assign(constant=7.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", PlotnineWarning)
        ax = _draw_laid_out(pca_plot(frame))
    _, seg = _drawn_arrows(ax)
    at = {t.get_text(): np.asarray(t.get_position(), dtype=float) for t in ax.texts}
    np.testing.assert_array_equal(seg[-1, 1, :], [0.0, 0.0])
    np.testing.assert_array_equal(at["constant"], [0.0, 0.0])


def test_pca_plot_loadings_are_neutral_grey():
    # The arrows used to take the accent, which is also the second group colour,
    # so they read as belonging to that group.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    ax = _draw_laid_out(pca_plot(WB, cols=NUM, group="region"))
    arrows, _ = _drawn_arrows(ax)
    arrow_colours = {to_hex(c) for c in arrows.get_edgecolor()}
    label_colours = {to_hex(t.get_color()) for t in ax.texts}
    assert arrow_colours == label_colours == {"#333333"}
    (points,) = [c for c in ax.collections
                 if isinstance(c, PathCollection) and len(c.get_offsets()) > len(NUM)]
    group_colours = {to_hex(c) for c in points.get_facecolor()}
    assert len(group_colours) == WB["region"].nunique()
    assert "#333333" not in group_colours | set(depictr_palette())


def test_pca_plot_mistyped_group_names_the_column():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    with pytest.raises(
        KeyError, match=r"Column 'regoin' \(argument `group`\) not found in the data\."
    ):
        pca_plot(WB, cols=NUM, group="regoin")


def _group_colours(p):
    """The groups of a pca_plot() in legend order, and each point's colour."""
    fig = p.draw(show=False)
    try:
        points = fig.axes[0].collections[0]
        colours = [to_hex(c) for c in points.get_facecolor()]
        levels = [t.get_text() for t in fig.findobj(Text)
                  if t.get_text() in set(p.data.iloc[:, 2].dropna().astype(str))]
    finally:
        plt.close(fig)
    return levels, colours


def test_pca_plot_aligns_the_group_by_position():
    # A frame made by pd.concat() repeats its index labels, and a row missing a
    # value leaves the decomposition with its group.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    frame = crop_yield()
    frame.loc[3, "yield"] = np.nan
    two = pd.concat([frame[:100].reset_index(drop=True),
                     frame[100:].reset_index(drop=True)])
    p = pca_plot(two, cols=["rainfall", "yield"], group="treatment")
    assert p.data["treatment"].tolist() == frame["treatment"].drop(3).tolist()
    assert _builds(p)


def test_pca_plot_draws_a_numeric_code_as_a_group():
    # The code is no variable of the decomposition unless `cols` names it.
    # Codes held as floats, as a missing one leaves them, are labelled as whole
    # numbers, and the point without one is drawn in grey.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    frame = crop_yield()
    plain = pca_plot(frame)
    coded = frame.assign(block=[11, 12, 13, 14] * 50)
    p = pca_plot(coded, group="block")
    assert (p.labels.x, p.labels.y) == (plain.labels.x, plain.labels.y)
    pd.testing.assert_frame_equal(p.layers[1]._data, plain.layers[1]._data)
    levels, colours = _group_colours(p)
    assert levels == ["11", "12", "13", "14"]
    assert colours[:4] == list(depictr_palette(4))
    named = pca_plot(coded, cols=["rainfall", "yield", "block"], group="block")
    assert named.layers[2]._data["label"].tolist() == ["rainfall", "yield", "block"]
    coded.loc[0, "block"] = np.nan
    levels, colours = _group_colours(pca_plot(coded, group="block"))
    assert levels == ["11", "12", "13", "14"]
    assert len(colours) == len(frame)
    assert colours[0] not in depictr_palette()
    assert colours[1:4] == list(depictr_palette(4))[1:]


def test_pca_plot_refuses_a_continuous_group():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    with pytest.raises(ValueError, match="it looks continuous, not categorical"):
        pca_plot(crop_yield(), group="yield")


def test_pca_plot_keeps_the_declared_order_of_its_group():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    frame = crop_yield()
    dose = np.array(["low", "mid", "high"])[np.arange(len(frame)) % 3]
    frame["dose"] = pd.Categorical(dose, categories=["none", "low", "mid", "high"])
    levels, colours = _group_colours(pca_plot(frame, group="dose"))
    assert levels == ["low", "mid", "high"]
    assert colours[:3] == list(depictr_palette(3))


def test_scree_plot():
    pytest.importorskip("sklearn", reason="the scree plot delegates to scikit-learn")
    assert _builds(scree_plot(WB, cols=NUM, title="Scree"))


def test_scree_plot_draws_the_cumulative_line_to_its_end(monkeypatch):
    # The y-axis stops at 1, and plotnine leaves out a point past it. These
    # shares add up to 1.0000000000000002 in floating point. They are set by
    # hand, since the last digit of a real decomposition varies by platform.
    pytest.importorskip("sklearn", reason="the scree plot delegates to scikit-learn")
    shares = np.array([0.4, 0.2, 0.15, 0.15, 0.1])
    assert np.cumsum(shares)[-1] > 1
    fitted = SimpleNamespace(explained_variance_ratio_=shares)
    monkeypatch.setattr("sklearn.decomposition.PCA",
                        lambda: SimpleNamespace(fit=lambda X: fitted))
    p = scree_plot(WB, cols=NUM)
    assert p.data["cumulative"].iloc[-1] == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", PlotnineWarning)
        fig = p.draw(show=False)
    (line,) = fig.axes[0].get_lines()
    plt.close(fig)
    np.testing.assert_array_equal(line.get_ydata(), p.data["cumulative"])


def test_cluster_plot():
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    assert _builds(cluster_plot(WB, cols=NUM, k=3, title="Clusters"))
    assert _builds(cluster_plot(WB, cols=NUM, k=4))


def _silhouette_bars(labels, X):
    """Silhouette widths sorted by cluster and width, as silhouette_plot draws them."""
    from sklearn.metrics import silhouette_samples

    labels = np.asarray(labels)
    widths = silhouette_samples(X, labels)
    order = np.lexsort((widths, labels))
    return labels[order], widths[order]


@pytest.mark.parametrize(
    ("frame", "cols", "k"),
    [
        (WB, NUM, 4),
        (crop_yield(), ["rainfall", "fertiliser", "soil_ph", "yield"], 4),
    ],
)
def test_cluster_plot_draws_the_partition_silhouette_plot_measures(frame, cols, k):
    # cluster_plot() once ran k-means on the two PCA scores, while
    # silhouette_plot() and the R twin cluster the full standardised data. The
    # two partitions agreed with an adjusted Rand index of 0.39 on crop_yield
    # and 0.42 on wellbeing_survey at k = 4, so the silhouette widths described
    # a partition the scatter did not show.
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    p = cluster_plot(frame, cols=cols, k=k)
    X = _standardise(frame[cols].dropna())
    # The labels the scatter colours its points by, in complete-case row order.
    clusters, widths = _silhouette_bars(p.data["cluster"].astype(int).to_numpy(), X)
    drawn = silhouette_plot(frame, cols=cols, k=k).data
    np.testing.assert_array_equal(clusters, drawn["cluster"].astype(int).to_numpy())
    np.testing.assert_allclose(widths, drawn["width"].to_numpy(), rtol=0, atol=1e-12)


def test_cluster_plot_projects_only_for_display():
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    from sklearn.decomposition import PCA

    frame = WB[NUM].dropna()
    pca = PCA(n_components=2)
    scores = pca.fit_transform(_standardise(frame))
    p = cluster_plot(WB, cols=NUM, k=3)
    # The points are the PCA scores of the complete-case rows, in their order.
    np.testing.assert_allclose(p.data[["PC1", "PC2"]].to_numpy(), scores, atol=1e-9)
    assert p.clusters.index.equals(frame.index)
    assert list(p.clusters) == list(p.data["cluster"].astype(int))
    # Each centroid sits at its cluster's mean score, which is where the
    # k-means centre in the full space projects to.
    built = copy.deepcopy(p)
    figure = built.draw(show=False)
    plt.close(figure)
    cent = built.layers[1].data.sort_values("x")
    means = (pd.DataFrame(scores, columns=["PC1", "PC2"])
             .groupby(p.clusters.to_numpy()).mean().sort_values("PC1"))
    np.testing.assert_allclose(cent[["x", "y"]].to_numpy(), means.to_numpy(),
                               atol=1e-6)
    # The axes report each component's share of the variance, as in the R twin
    # and pca_plot().
    share = pca.explained_variance_ratio_ * 100
    assert p.labels.x == f"PC1 ({share[0]:.1f}%)"
    assert p.labels.y == f"PC2 ({share[1]:.1f}%)"


def test_cluster_plot_draws_supplied_clusters():
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    frame = WB.copy()
    frame.loc[frame.index[:3], "income"] = np.nan
    supplied = np.where(np.arange(len(frame)) % 2 == 0, "even", "odd")
    p = cluster_plot(frame, cols=NUM, clusters=supplied)
    kept = frame[NUM].notna().all(axis=1).to_numpy()
    # The caller's labels survive, aligned to the complete-case rows.
    assert list(p.clusters) == list(supplied[kept])
    assert list(p.data["cluster"].astype(str)) == list(supplied[kept])
    assert _builds(p)


def test_cluster_plot_keeps_the_declared_order_of_supplied_clusters():
    # The R twin keeps the order of a factor's levels, without the levels no
    # row uses. Each centroid takes the colour of its own cluster.
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    frame = WB.copy()
    frame.loc[frame.index[:3], "income"] = np.nan
    kept = frame[NUM].notna().all(axis=1).to_numpy()
    dose = np.array(["low", "mid", "high"])[np.arange(len(frame)) % 3]
    declared = pd.Categorical(dose, categories=["none", "low", "mid", "high"],
                              ordered=True)
    for given in (declared, pd.Series(declared),
                  pd.Series(declared, index=frame.index)):
        p = cluster_plot(frame, cols=NUM, clusters=given)
        assert p.data["cluster"].cat.categories.tolist() == ["low", "mid", "high"]
        assert p.data["cluster"].tolist() == dose[kept].tolist()
        assert p.clusters.tolist() == dose[kept].tolist()
        assert p.clusters.index.equals(frame.index[kept])
        cent = p.layers[2]._data.set_index("cluster")
        means = p.data.groupby("cluster", observed=True)[["PC1", "PC2"]].mean()
        assert cent.index.categories.tolist() == ["low", "mid", "high"]
        for level in ("low", "mid", "high"):
            np.testing.assert_allclose(cent.loc[level], means.loc[level])
        assert _builds(p)
    # Plain labels are sorted, and come back as they were given.
    p = cluster_plot(frame, cols=NUM, clusters=dose)
    assert p.data["cluster"].cat.categories.tolist() == ["high", "low", "mid"]
    assert not isinstance(p.clusters.dtype, pd.CategoricalDtype)


def test_cluster_plot_supplied_clusters_must_match_the_rows():
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    with pytest.raises(ValueError, match="`clusters` must have one entry per row of `data`."):
        cluster_plot(WB, cols=NUM, clusters=[1, 2, 1])


def test_cluster_plot_with_one_cluster():
    pytest.importorskip("sklearn", reason="k-means delegates to scikit-learn")
    p = cluster_plot(WB, cols=NUM, k=1)
    assert set(p.clusters) == {1}
    assert _builds(p)


def test_dendrogram_plot_methods():
    assert _builds(dendrogram_plot(WB, cols=NUM, method="ward"))
    assert _builds(dendrogram_plot(WB, cols=NUM, method="average", title="Tree"))


def test_dendrogram_plot_needs_no_sklearn(monkeypatch):
    # The documented contract: scipy is a core dependency, so the dendrogram
    # needs no extra. Standardisation must therefore stay sklearn-free, however
    # the sklearn-backed plots standardise.
    import builtins

    real_import = builtins.__import__

    def no_sklearn(name, *args, **kwargs):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sklearn)
    assert _builds(dendrogram_plot(WB, cols=NUM))


def test_standardise_matches_standardscaler():
    # The z-score must reproduce StandardScaler, including its population
    # (ddof=0) deviation and the scale of 1 it substitutes for a zero-variance
    # column, so the sklearn-backed plots see the same input as before.
    pytest.importorskip("sklearn", reason="the comparison target is scikit-learn")
    from sklearn.preprocessing import StandardScaler

    frame = WB[NUM].dropna().assign(constant=7.0)
    expected = StandardScaler().fit_transform(frame.to_numpy(dtype=float))
    np.testing.assert_allclose(_standardise(frame), expected, atol=1e-12)


def test_a_column_constant_up_to_rounding_is_constant():
    # The totals of rows of proportions differ from 1 in the last digit alone,
    # and the mean of a column of 0.1 can differ from 0.1 there too. Neither
    # holds any variance to scale to 1, nor does what is left of the totals
    # once 1 is taken away.
    rng = np.random.default_rng(0)
    shares = rng.dirichlet([2, 3, 4], size=30)
    frame = pd.DataFrame(shares, columns=["a", "b", "c"])
    total = frame["a"] + frame["b"] + frame["c"] + np.tile([0, 2.3e-16], 15)
    assert total.nunique() > 1
    noisy = frame.assign(total=total, tenth=0.1, zero=0.0, left=total - 1)
    np.testing.assert_array_equal(_standardise(noisy)[:, 3:], 0.0)
    # The rule is relative to the size of a column, so small values that vary
    # keep their variance.
    small = _standardise(frame * 1e-9)
    np.testing.assert_allclose(small.std(axis=0), 1.0)
    np.testing.assert_allclose(small, _standardise(frame), atol=1e-9)


def test_a_column_constant_up_to_rounding_leaves_the_plots_unchanged():
    # Such a column takes no share of the variance and has an arrow of no
    # length, as an exactly constant one does.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    frame = WB[NUM].dropna().reset_index(drop=True)
    exact = frame.assign(k=0.3)
    noisy = frame.assign(k=np.where(np.arange(len(frame)) % 7 == 0, 0.1 + 0.2, 0.3))
    assert noisy["k"].nunique() == 2
    p, q = pca_plot(exact), pca_plot(noisy)
    assert (p.labels.x, p.labels.y) == (q.labels.x, q.labels.y)
    pd.testing.assert_frame_equal(p.layers[1]._data, q.layers[1]._data)
    assert q.layers[1]._data["xend"].iloc[-1] == 0
    scree = scree_plot(exact).data
    pd.testing.assert_frame_equal(scree, scree_plot(noisy).data)
    assert len(scree) == len(NUM) + 1
    np.testing.assert_allclose(scree["variance"].iloc[-1], 0, atol=1e-12)
    pd.testing.assert_series_equal(cluster_plot(exact).clusters,
                                   cluster_plot(noisy).clusters)
    pd.testing.assert_frame_equal(dendrogram_plot(exact).data,
                                  dendrogram_plot(noisy).data)


def test_a_single_column_that_varies_still_gives_a_figure():
    # The README and the help pages state that the R functions stop here.
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    frame = WB[NUM[:1]].dropna().assign(k=0.3)
    np.testing.assert_allclose(scree_plot(frame).data["variance"], [1, 0], atol=1e-12)
    np.testing.assert_allclose(pca_plot(frame).data["PC2"], 0, atol=1e-12)
    assert _builds(cluster_plot(frame, k=2))


@pytest.mark.parametrize(
    "plot", [pca_plot, scree_plot, cluster_plot, dendrogram_plot, silhouette_plot])
def test_an_infinite_value_is_refused_by_column(plot):
    if plot is not dendrogram_plot:
        pytest.importorskip("sklearn", reason="the plot delegates to scikit-learn")
    frame = crop_yield()[["rainfall", "fertiliser", "yield"]]
    frame.loc[0, "rainfall"] = np.nan
    frame.loc[[0, 1], "fertiliser"] = np.inf
    frame.loc[2, "yield"] = -np.inf
    message = rf"^{plot.__name__}\(\): infinite value\(s\) in column\(s\): "
    with pytest.raises(ValueError, match=message + "fertiliser, yield\\.$"):
        plot(frame)
    # The row with a missing value has left the analysis, infinite value and all.
    plot(frame.drop([1, 2]))


def test_silhouette_plot():
    pytest.importorskip("sklearn", reason="silhouettes delegate to scikit-learn")
    assert _builds(silhouette_plot(WB, cols=NUM, k=3, title="Silhouette"))


def test_needs_two_numeric_columns():
    # An empty list and a single name select fewer than two columns.
    for cols in (["age"], "age", []):
        with pytest.raises(ValueError, match="Need at least two numeric columns"):
            dendrogram_plot(WB, cols=cols)


@pytest.mark.parametrize(
    "plot", [pca_plot, scree_plot, cluster_plot, dendrogram_plot, silhouette_plot])
def test_cols_takes_any_sequence_of_names(plot):
    # A slice of the frame's columns is the usual way to name a run of them.
    if plot is not dendrogram_plot:
        pytest.importorskip("sklearn", reason="the plot delegates to scikit-learn")
    frame = crop_yield()
    names = frame.columns[2:6]
    expected = plot(frame, cols=list(names)).data
    for cols in (names, names.to_numpy(), tuple(names)):
        pd.testing.assert_frame_equal(plot(frame, cols=cols).data, expected)


@pytest.mark.parametrize(
    "plot", [pca_plot, scree_plot, cluster_plot, dendrogram_plot, silhouette_plot])
def test_a_duration_is_not_a_numeric_column(plot):
    # pandas' select_dtypes("number") takes a duration for a number, which the
    # R twin's is.numeric() does not. A datetime is left out by both.
    if plot is not dendrogram_plot:
        pytest.importorskip("sklearn", reason="the plot delegates to scikit-learn")
    frame = crop_yield()
    hours = np.random.default_rng(0).integers(1, 100, len(frame))
    timed = frame.assign(stay=pd.to_timedelta(hours, unit="h"),
                         seen=pd.Timestamp("2026-01-01"))
    pd.testing.assert_frame_equal(plot(timed).data, plot(frame).data)


def test_a_group_called_after_a_component_leaves_the_scores_alone():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    cy = crop_yield()
    cols = ["rainfall", "yield"]
    scores = pca_plot(cy, cols=cols).data
    cy["PC1"] = np.where(cy["yield"] > 5, "hi", "lo")
    p = pca_plot(cy, cols=cols, group="PC1")
    np.testing.assert_allclose(p.data["PC1_"], scores["PC1"])
    np.testing.assert_allclose(p.data["PC2"], scores["PC2"])
    assert set(p.data["PC1"]) == {"hi", "lo"}


def test_a_column_of_rounding_errors_is_constant_and_one_in_a_tiny_unit_is_not():
    pytest.importorskip("sklearn", reason="PCA delegates to scikit-learn")
    cy = crop_yield()[["rainfall", "fertiliser", "yield"]]
    shares = pca_plot(cy).labels.x
    cy["diff"] = (cy["rainfall"] + cy["fertiliser"] + cy["yield"]) - (
        cy["yield"] + cy["fertiliser"] + cy["rainfall"])
    assert cy["diff"].abs().max() > 0
    assert pca_plot(cy).labels.x == shares
    # Magnetic fields in tesla.
    tiny = pd.Series([1.31, -0.87, 2.04, 0.12]) * 1e-13
    assert not _is_constant(tiny)
    assert _is_constant(pd.Series([0.0, 0.0]))
