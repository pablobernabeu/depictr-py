"""Column names, dtypes, indexes and missing values that the exploratory plots
and the summary table have to draw as given."""

import copy
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from plotnine.composition import Compose

import depictr as dp


def _panels(plot):
    """The panels of a plot or composition, in reading order."""
    if not isinstance(plot, Compose):
        return [plot]
    return [panel for item in plot for panel in _panels(item)]


def built(p, layer):
    """The data of one layer as plotnine draws it."""
    p = copy.deepcopy(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p._build()
    return p.layers[layer].data


# --- dumbbell_plot ----------------------------------------------------------


@pytest.mark.parametrize("wave", [(0, 1), (False, True), (1.5, 2.5), ("pre", "site")])
def test_dumbbell_segments_end_at_the_points(wave):
    d = pd.DataFrame({"site": ["A", "A", "B", "B"], "wave": list(wave) * 2,
                      "score": [10.0, 20.0, 30.0, 35.0]})
    p = dp.dumbbell_plot(d, "site", "score", "wave")
    segments = built(p, 0).sort_values("y")
    assert segments["x"].tolist() == [10, 30]
    assert segments["xend"].tolist() == [20, 35]
    assert sorted(built(p, 1)["x"]) == [10, 20, 30, 35]


def test_dumbbell_names_the_categories_it_leaves_out():
    d = pd.DataFrame({"site": list("AABBC"), "t": ["pre", "post"] * 2 + ["pre"],
                      "v": [1.0, 2, 3, 4, 5]})
    with pytest.warns(UserWarning, match="value in only one group: C\\."):
        p = dp.dumbbell_plot(d, "site", "v", "t")
    assert len(built(p, 0)) == 2
    with pytest.raises(ValueError, match="No category has a value in both groups"):
        dp.dumbbell_plot(d.iloc[[0, 3]], "site", "v", "t")


# --- raw points -------------------------------------------------------------


def test_outliers_are_drawn_at_their_values():
    d = pd.DataFrame({"p": [*np.linspace(0.01, 0.09, 20), 0.5, 0.7]})
    p = dp.outlier_plot(d, "p")
    for _ in range(3):
        assert sorted(built(p, 1)["y"]) == [0.5, 0.7]


def test_raw_points_keep_their_values():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"g": ["a", "b"] * 50, "score": rng.integers(1, 6, 100)})
    box = built(dp.explore_bivariate(d, "g", "score"), 1)
    assert set(box["y"]) == {1, 2, 3, 4, 5}
    top = dp.estimation_plot(d, "score", "g", n_boot=50, seed=1, two_panel=True)
    raw = built(_panels(top)[0], 0)
    assert set(raw["y"]) == {1, 2, 3, 4, 5}


# --- names ------------------------------------------------------------------


def test_explore_pairs_draws_integer_column_labels():
    values = np.random.default_rng(1).normal(size=(30, 3))
    grid = dp.explore_pairs(pd.DataFrame(values))
    cell = built(_panels(grid)[1], 0)
    np.testing.assert_allclose(cell["x"], values[:, 1])
    np.testing.assert_allclose(cell["y"], values[:, 0])


@pytest.mark.parametrize("name", ["n", "value"])
@pytest.mark.parametrize("proportion", [True, False])
def test_explore_categorical_takes_any_column_name(name, proportion):
    d = pd.DataFrame({"x": list("uvuvuu"), "g": list("aabbab")})
    want = built(dp.explore_categorical(d, "x", "g", proportion=proportion), 0)
    for old in ("x", "g"):
        e = d.rename(columns={old: name})
        cols = [name if c == old else c for c in ("x", "g")]
        got = built(dp.explore_categorical(e, *cols, proportion=proportion), 0)
        assert got["ymax"].tolist() == want["ymax"].tolist()
        assert got["x"].tolist() == want["x"].tolist()


def test_a_tile_of_counts_takes_a_column_called_n():
    d = pd.DataFrame({"n": list("ppqqp"), "g": list("aabba")})
    assert sorted(built(dp.explore_bivariate(d, "n", "g"), 0).shape) == sorted(
        built(dp.explore_bivariate(d.rename(columns={"n": "m"}), "m", "g"), 0).shape)


@pytest.mark.parametrize("name", ["mean", "std", "count", "lower", "upper"])
def test_group_comparison_takes_any_group_name(name):
    ld = dp.lexical_decision()
    want = built(dp.group_comparison_plot(ld, "RT", "condition"), 1)
    got = built(dp.group_comparison_plot(
        ld.rename(columns={"condition": name}), "RT", name), 1)
    assert got["ymin"].tolist() == want["ymin"].tolist()


# --- correlation_heatmap and missingness_map ----------------------------------


def test_correlations_survive_reset_index_and_a_named_columns_axis():
    cy = dp.crop_yield()[["rainfall", "fertiliser", "yield"]]
    want = cy.corr()
    for d in (cy.reset_index(), cy.rename_axis(columns="variable")):
        long = dp.correlation_heatmap(d).data
        r = long.set_index([long["var1"].astype(str), long["var2"].astype(str)])["r"]
        for a in want.columns:
            for b in want.columns:
                assert r[a, b] == pytest.approx(want.loc[a, b])


@pytest.mark.parametrize("method, ab, ac, bc", [
    ("pearson", np.nan, 0.8, 0.328798), ("spearman", 31 / 35, 0.8, 0.3),
    ("kendall", 11 / 15, 0.6, 0.2)])
def test_an_infinite_value_is_correlated_as_in_r(method, ab, ac, bc):
    # The figures are those of R's cor(use = "pairwise.complete.obs"). The record
    # with the infinite value was left out without a word. c has no value beside
    # it, so the correlation of a and c is defined.
    d = pd.DataFrame({"a": [1, 2, 3, 4, 5, np.inf], "b": [2, 1, 4, 3, 6, 100],
                      "c": [1, 3, 2, 5, 4, np.nan]})
    own = np.nan if method == "pearson" else 1
    for data, sign in ((d, 1), (d.assign(a=-d["a"]), -1),
                       (d.astype({"b": "Int64"}), 1)):
        p = dp.correlation_heatmap(data, method=method)
        got = p.data["r"].to_numpy().reshape(3, 3)
        want = [[own, sign * ab, sign * ac], [sign * ab, 1, bc], [sign * ac, bc, 1]]
        np.testing.assert_allclose(got, want, atol=1e-6)
        assert p.data["label"].iloc[0] == ("n/a" if method == "pearson" else "1.00")
    # A column of one infinite value alone has no correlation, itself included.
    p = dp.correlation_heatmap(d.assign(a=np.inf), method=method)
    np.testing.assert_allclose(p.data["r"], [np.nan] * 4 + [1, bc, np.nan, bc, 1],
                               atol=1e-6)


def test_a_column_constant_up_to_rounding_is_dropped():
    d = pd.DataFrame({"a": [1.0, 2, 3, 5], "k": [0.1 + 0.2, 0.3, 0.3, 0.3],
                      "c": [3.0, 1, 2, 5], "tiny": [1e-9, 3e-9, 2e-9, 4e-9]})
    with pytest.warns(UserWarning, match=r"zero-variance column\(s\): k\."):
        long = dp.correlation_heatmap(d).data
    assert set(long["var1"]) == {"a", "c", "tiny"}
    assert long["r"].abs().max() <= 1 + 1e-12


def test_missingness_map_gives_every_record_a_row():
    m = pd.DataFrame({"a": [1, np.nan, 3], "b": [1.0, 2, 3]})
    twice = pd.concat([m, m.fillna(0)])
    cells = built(dp.missingness_map(twice), 0)
    assert len(cells[["x", "y"]].drop_duplicates()) == 12
    assert dp.missingness_map(twice).data["missing"].sum() == 1
    index = pd.MultiIndex.from_tuples([(1, 1), (1, 2), (2, 1)], names=["id", "wave"])
    for d in (m.set_index(index), m.rename(columns={"a": "row"}),
              m.rename(columns={"a": "missing"}), m.rename(columns={"a": "status"}),
              m.set_index(pd.Index(["x", "y", "z"]))):
        data = dp.missingness_map(d).data
        assert data["row"].tolist() == [0, 1, 2] * 2
        assert data.loc[data["missing"], "row"].tolist() == [1]


# --- missing categories -----------------------------------------------------


def test_missing_categories_get_no_bar_and_no_box():
    wb = dp.wellbeing_survey()
    wb.loc[:20, "education"] = None
    assert len(built(dp.explore_categorical(wb, "education"), 0)) == 3
    assert len(built(dp.explore_bivariate(wb, "education", "stress"), 0)) == 3


# --- summary_table ----------------------------------------------------------


def test_a_boolean_column_is_counted():
    for smoker in ([True, False, True, True],
                   pd.array([True, False, True, True], dtype="boolean")):
        tab = dp.summary_table(pd.DataFrame({"smoker": smoker}))
        assert tab["statistic"].tolist() == ["", "False", "True"]
        assert tab["Overall"].tolist() == ["4", "1 (25%)", "3 (75%)"]


def test_a_variable_called_n_keeps_its_name():
    tab = dp.summary_table(pd.DataFrame({"age": [20.0, 30, 40], "N": [10.0, 12, 20],
                                         "z": list("aab")}))
    assert tab["variable"].tolist() == ["N", "age", "N", "z", ""]


def test_group_levels_do_not_overwrite_the_tables_own_columns():
    for level in ("Overall", "variable", "statistic"):
        d = pd.DataFrame({"v": [1.0, 2, 3, 4], "g": [level, "b", "b", "b"]})
        tab = dp.summary_table(d, vars=["v"], group="g")
        assert set(tab.columns) == {"variable", "statistic", "Overall", "b",
                                    level + "_"}
        assert tab["Overall"].tolist() == ["4", "2.5 (1.3)"]
        assert tab[level + "_"].tolist() == ["1", "1.0 (n=1)"]
    mixed = pd.DataFrame({"v": [1.0, 2, 3], "g": [1, "1", "1"]})
    tab = dp.summary_table(mixed, vars=["v"], group="g")
    assert sorted(tab.iloc[0, 3:]) == ["1", "2"]


def test_numeric_groups_are_ordered_by_value_and_labelled_whole():
    d = pd.DataFrame({"k": [1, 2, 10, 10], "v": [1.0, 2, 3, 4]})
    assert dp.summary_table(d, vars=["v"], group="k").columns[3:].tolist() == [
        "1", "2", "10"]
    d["k"] = [1, 2, 10, None]
    tab = dp.summary_table(d, vars=["v"], group="k")
    assert tab.columns[3:].tolist() == ["1", "2", "10", "Missing"]
    assert tab.iloc[0, 2:].tolist() == ["4", "1", "1", "1", "1"]
    e = pd.DataFrame({"k": [1, 1, 2, 2, 10, 10, None], "v": np.arange(7.0)})
    p = dp.estimation_plot(e, "v", "k", n_boot=20, seed=1)
    assert p.differences["group"].tolist() == [2, 10]
    assert "(vs. 1)" in p.labels.y
    assert dp.estimation_plot(e, "v", "k", reference=2.0, n_boot=20,
                              seed=1).differences["reference"].tolist() == [2, 2]


@pytest.mark.parametrize("plot", [dp.correlation_heatmap, dp.explore_pairs])
def test_the_pairwise_plots_choose_their_columns_alike(plot):
    d = pd.DataFrame({"a": [1.0, 2, 4, 3], "b": [2.0, 1, 5, 5], "c": [3.0, 9, 1, 2],
                      "stay": pd.to_timedelta([1, 2, 3, 4], unit="D")})

    def shown(p):
        if plot is dp.correlation_heatmap:
            return list(p.data["var1"].cat.categories)
        return list(_panels(p)[0].data.columns)

    # A duration is no number, as in R, whose is.numeric() refuses a difftime.
    assert sorted(shown(plot(d))) == ["a", "b", "c"]
    for cols in (d.columns[:2], d.columns[:2].to_numpy(), ("a", "b")):
        assert sorted(shown(plot(d, cols=cols))) == ["a", "b"]
    for cols in ([], "a"):
        with pytest.raises(ValueError, match="at least two numeric columns"):
            plot(d, cols=cols)


def test_missingness_map_puts_the_first_record_at_the_top():
    d = pd.DataFrame({"a": [None, 1.0, 1.0], "b": [1.0, 1.0, 1.0]})
    fig = dp.missingness_map(d).draw(show=False)
    ax = fig.axes[0]
    low, high = (ax.transData.transform((1, y))[1] for y in ax.get_ylim())
    first, last = (ax.transData.transform((1, y))[1] for y in (0, -2))
    plt.close(fig)
    assert low < last < first < high
