"""Exploratory-data-analysis plots, themed consistently.

These cover the first look at a dataset: distributions, category counts,
correlations and missingness. Each is a function that returns a plotnine object
you can extend with ``+``.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from plotnine import (
    aes,
    after_stat,
    element_text,
    geom_bar,
    geom_density,
    geom_histogram,
    geom_path,
    geom_text,
    geom_tile,
    ggplot,
    guide_legend,
    guides,
    labs,
    scale_color_identity,
    scale_fill_gradientn,
    scale_fill_manual,
    scale_y_continuous,
    scale_y_reverse,
    theme,
)

from ._checks import _is_constant, _select_columns
from ._groups import _MAX_NUMERIC_GROUPS, _free_name, _group_scales, _prepare_group
from .audit import _legible_text_colour
from .palette import ACCENT, BRAND, depictr_palette
from .theme import (
    _scale_fills,
    theme_depictr,
)
from .theme import (
    legend_inside as _legend_inside,
)


class _geom_density_linekey(geom_density):
    """A density geom whose legend key is a coloured line, not a filled box.

    ``geom_density`` inherits ``geom_polygon``'s legend drawer, which always
    draws a filled rectangle. Using ``geom_path``'s drawer makes the key a
    short coloured line segment that matches the curve it labels.
    """

    draw_legend = staticmethod(geom_path.draw_legend)


def explore_distribution(data, x, group=None, kind="density", bins=30,
                         alpha=None, legend_inside=False, title=None):
    """Plot the distribution of a numeric variable, optionally split by a group.

    Parameters
    ----------
    data : pandas.DataFrame
        The data.
    x : str
        Name of the numeric column to display. Any other column, a boolean one
        included, raises ``TypeError``.
    group : str, optional
        A grouping column mapped to colour and fill. A numeric code counts as a
        group, but a numeric column with more than 20 distinct values raises
        ``ValueError``. Rows with a missing group are dropped with a warning,
        and categories without rows are left out of the plot and its palette.
    kind : {"density", "histogram", "both"}
        What to draw. Any other value raises ``ValueError``.
    bins : int
        Number of histogram bins.
    alpha : float, optional
        Fill transparency, useful when groups overlap. ``None``, the default,
        fills a grouped density at 0.2, light enough for overlapping curves to
        stay distinct, and everything else at 0.6. The R package's default is 0.6
        throughout. Over a histogram (``kind="both"``), a grouped density is
        drawn as an outline whatever ``alpha`` is, and the bars take the
        transparency.
    legend_inside : bool
        When ``True`` and a ``group`` is given, place the legend inside the
        top-right of the panel (a unimodal distribution leaves it empty) rather
        than in a right-hand margin.
    title : str, optional
        Plot title.

    Returns
    -------
    plotnine.ggplot

    Examples
    --------
    >>> import depictr as dp
    >>> ld = dp.lexical_decision()
    >>> p = dp.explore_distribution(ld, "RT", group="condition", kind="both")
    """
    if x not in data.columns:
        raise KeyError(f"{x!r} is not a column of `data`.")
    # An unknown kind would match neither layer and leave an empty panel, and a
    # text column has no density to draw. The R twin refuses both, and its
    # is.numeric() is FALSE for a logical column.
    if kind not in ("density", "histogram", "both"):
        raise ValueError("`kind` must be 'density', 'histogram' or 'both'.")
    if not is_numeric_dtype(data[x]) or is_bool_dtype(data[x]):
        raise TypeError("`x` must be a numeric variable.")
    # The grouped density's light default is kept apart from the 0.6 of every
    # other fill, so that an explicit alpha reaches it too.
    density_alpha = 0.2 if alpha is None else alpha
    alpha = 0.6 if alpha is None else alpha
    if group:
        # Rows missing x are not drawn, so they are left out before the groups
        # are formed, and the levels are those of the rows drawn.
        data, _, palette = _prepare_group(data.dropna(subset=[x]), group)
    mapping = aes(x=x, fill=group, color=group) if group else aes(x=x)
    p = ggplot(data, mapping)
    if kind in {"histogram", "both"}:
        y = aes(y=after_stat("density")) if kind == "both" else None
        if group:
            # Bars are filled by the group aesthetic; "none" hides the edge so
            # overlapping (identity-positioned) bars stay readable. A bare
            # fill=None would instead make the bars transparent, not group-filled.
            p = p + geom_histogram(y, bins=bins, alpha=alpha,
                                   position="identity", color="none")
        else:
            p = p + geom_histogram(y, bins=bins, alpha=alpha,
                                   position="identity", color="white", fill=BRAND)
    if kind in {"density", "both"}:
        if group:
            # A light fill (0.2 by default) keeps overlapping curves
            # distinguishable without the muddy overlap a heavier fill makes;
            # the coloured outline carries the comparison. For "both" the
            # density fill is dropped so it does not muddy the histogram
            # beneath it.
            p = p + _geom_density_linekey(
                alpha=0 if kind == "both" else density_alpha)
        else:
            p = p + geom_density(alpha=alpha, color=BRAND, fill=BRAND)
        # The density baseline sits at 0; drop the default lower pad so the
        # curves are flush with the x-axis, keeping a little headroom on top.
        p = p + scale_y_continuous(expand=(0, 0, 0.05, 0))
    if group:
        p = p + _group_scales(palette)
        if kind in {"density", "both"}:
            # The density line is the keyed geom, so show a single legend keyed
            # by its colour: drop the redundant fill legend and make the key
            # fully opaque so it matches the curve.
            p = p + guides(
                color=guide_legend(override_aes={"alpha": 1, "size": 1.2}),
                fill=False,
            )
    y_lab = "Count" if kind == "histogram" else "Density"
    p = p + labs(x=x, y=y_lab, title=title) + theme_depictr()
    if legend_inside and group:
        p = p + _legend_inside("top right")
    return p


def explore_categorical(data, x, group=None, proportion=True, title=None):
    """Bar chart of a categorical variable, optionally grouped (dodged).

    Parameters
    ----------
    data : pandas.DataFrame
    x : str
        The categorical column. A numeric column is accepted only when it has
        at most 20 distinct values, such as a 0/1 coding or a Likert item. A
        continuous one would be drawn as one bar per value, so it raises
        ``ValueError``. Rows with a missing category are not counted.
    group : str, optional
        A second categorical column mapped to fill, drawn side by side. A
        numeric code counts as a group, but a numeric column with more than 20
        distinct values raises ``ValueError``. Rows with a missing group are
        dropped with a warning, and categories without rows are left out of
        the plot and its palette. A category that a group never takes is drawn
        as a bar of height zero, so every bar keeps its own slot.
    proportion : bool
        Show proportions within each group rather than raw counts. It applies
        only with a ``group``: without one, the bars show counts.
    title : str, optional

    Returns
    -------
    plotnine.ggplot

    Examples
    --------
    >>> import depictr as dp
    >>> wb = dp.wellbeing_survey()
    >>> p = dp.explore_categorical(wb, "education", group="region")
    """
    if x not in data.columns:
        raise KeyError(f"{x!r} is not a column of `data`.")
    # A continuous column would be drawn as one bar per distinct value. A
    # numeric column with a handful of values is a coding, and the R twin draws
    # it, with the threshold _prepare_group() also applies to a group.
    if is_numeric_dtype(data[x]) and not is_bool_dtype(data[x]):
        n_distinct = int(data[x].dropna().nunique())
        if n_distinct > _MAX_NUMERIC_GROUPS:
            raise ValueError(
                f"`x` ({x}) is numeric with {n_distinct} distinct values; it "
                "looks continuous, not categorical. Use "
                "`explore_distribution()` instead, or convert it to a "
                "categorical first."
            )
    data = data.dropna(subset=[x])
    if group:
        # Rows missing x were left out before the groups are formed, so the
        # levels are those of the rows counted.
        data, levels, palette = _prepare_group(data, group)
        n = _free_name("n", [group, x])
        value = _free_name("value", [group, x])
        counts = data.groupby([group, x], observed=True).size().rename(n)
        # A category that a group never takes has no row, and plotnine then
        # gives the other group's bar the whole width of the category, where it
        # reads as a total. Each such cell is counted as zero, as the R twin's
        # table() counts it, so every bar keeps its own slot.
        cells = pd.MultiIndex.from_product(
            [levels, counts.index.get_level_values(x).unique()],
            names=[group, x])
        counts = counts.reindex(cells, fill_value=0).reset_index()
        counts[group] = pd.Categorical(counts[group], categories=levels)
        counts[x] = counts[x].astype(data[x].dtype)
        if proportion:
            group_total = counts.groupby(group, observed=True)[n].transform("sum")
            counts[value] = counts[n] / group_total
        else:
            counts[value] = counts[n]
        p = (ggplot(counts, aes(x=x, y=value, fill=group))
             + geom_bar(stat="identity", position="dodge")
             + _group_scales(palette, ("fill",)))
        y_lab = "Proportion" if proportion else "Count"
    else:
        p = ggplot(data, aes(x=x)) + geom_bar(fill=BRAND)
        y_lab = "Count"
    return p + labs(x=x, y=y_lab, title=title) + theme_depictr()


def correlation_heatmap(data, cols=None, method="pearson", show_values=True,
                        digits=2, title=None):
    """Heatmap of pairwise correlations among numeric columns.

    Each cell can be labelled with its correlation, drawn in black or white,
    whichever has the higher contrast against the cell.

    Parameters
    ----------
    data : pandas.DataFrame
    cols : list of str, optional
        Columns to include. Defaults to all numeric columns. A named column
        that is not numeric or boolean, such as text or a datetime, raises
        ``TypeError``, and fewer than two columns left once the zero-variance
        ones are dropped raise ``ValueError``.
    method : {"pearson", "spearman", "kendall"}
        The correlation coefficient, computed by
        ``pandas.DataFrame.corr`` over the pairwise-complete
        observations, as the R package's default ``use =
        "pairwise.complete.obs"`` computes it. Spearman's and Kendall's
        coefficients measure monotone association, which suits skewed or
        ordinal data. Kendall's is tau-b, as in R's ``cor()``. Both place an
        infinite value above or below every other, as R does.
    show_values : bool
        Whether to label each cell with its correlation.
    digits : int
        The number of decimal places in the labels.
    title : str, optional

    Returns
    -------
    plotnine.ggplot
        Zero-variance columns are dropped with a warning, and any correlation
        that remains undefined is labelled ``n/a`` rather than left blank. So is
        any Pearson correlation computed from a record with an infinite value.

    Examples
    --------
    >>> import depictr as dp
    >>> wb = dp.wellbeing_survey()
    >>> p = dp.correlation_heatmap(wb)
    >>> q = dp.correlation_heatmap(wb, method="spearman", show_values=False)
    """
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError(
            "`method` must be 'pearson', 'spearman' or 'kendall'.")
    if not isinstance(show_values, bool):
        raise TypeError("`show_values` must be True or False.")
    if (isinstance(digits, bool) or not isinstance(digits, numbers.Integral)
            or digits < 0):
        raise ValueError("`digits` must be a whole number of 0 or more.")
    num = _select_columns(data, cols)
    # Text cannot be correlated, and a datetime would be correlated as the
    # integers that store it. The wording is that of the R twin's
    # correlation_heatmap().
    not_numeric = [c for c in num.columns if not is_numeric_dtype(num[c])]
    if not_numeric:
        raise TypeError(
            "correlation_heatmap() needs numeric columns; these are not: "
            f"{', '.join(str(c) for c in not_numeric)}."
        )
    # A correlation is undefined for a constant column, so pandas fills the
    # whole row and column with NaN, which the labels would print as the
    # literal string "nan". A column that is constant but for rounding error
    # correlates by its rounding errors. Drop those columns and say so.
    const = [c for c in num.columns if _is_constant(num[c])]
    if const:
        warnings.warn(
            "correlation_heatmap(): dropping zero-variance column(s): "
            f"{', '.join(str(c) for c in const)}.",
            UserWarning,
            stacklevel=2,
        )
        num = num.drop(columns=const)
    # A single column would draw one tile labelled 1.00. The R twin's check
    # and message.
    if num.shape[1] < 2:
        raise ValueError("Need at least two numeric columns to compute correlations.")
    # pandas leaves a record with an infinite value out without a word. R's
    # cor() gives no Pearson correlation for two columns that share such a
    # record, and the rank methods place the value above or below the others,
    # as rank() does. A column that holds one infinite value throughout has no
    # rank correlation, although pandas gives it a Kendall's tau of 1 with itself.
    values = num.to_numpy(dtype=float, na_value=np.nan)
    infinite = np.isinf(values)
    if infinite.any() and method != "pearson":
        num = pd.DataFrame(values, columns=num.columns).rank()
    corr = num.corr(method=method)
    if infinite.any():
        if method == "pearson":
            undefined = infinite.T.astype(int) @ (~np.isnan(values)).astype(int) > 0
        else:
            undefined = np.diag(num.nunique().to_numpy() == 1)
        corr = corr.mask(undefined | undefined.T)
    order = list(corr.columns)
    # Built cell by cell, whatever the columns and their axis are called.
    long = pd.DataFrame({"var1": order * len(order),
                         "var2": [c for c in order for _ in order],
                         "r": corr.to_numpy().ravel()})
    long["var1"] = pd.Categorical(long["var1"], categories=order, ordered=True)
    long["var2"] = pd.Categorical(long["var2"], categories=order[::-1], ordered=True)
    fill_scale = scale_fill_gradientn(
        colors=depictr_palette(7, kind="diverging"), limits=(-1, 1),
        name="Correlation",
    )
    p = ggplot(long, aes(x="var1", y="var2", fill="r")) + geom_tile(color="white")
    if show_values:
        # Pairwise-complete overlap too small to correlate still leaves an NaN
        # cell after the constant columns have gone, so label it rather than
        # print "nan".
        long["label"] = long["r"].map(
            lambda v: "n/a" if pd.isna(v) else f"{v:.{digits}f}")
        # Each label is black or white, whichever contrasts more with its tile
        # as the fill scale paints it, the scale's grey for an undefined
        # correlation included. The r = 1 diagonal is the darkest tile on the
        # ramp, where a near-black label would sit at 2.4:1.
        long["label_colour"] = _legible_text_colour(
            _scale_fills(fill_scale, long["r"]))
        p = (p + geom_text(aes(label="label", color="label_colour"), size=8)
             + scale_color_identity())
    return (
        p
        + fill_scale
        + labs(x="", y="", title=title)
        + theme_depictr(grid="none")
        + theme(axis_text_x=element_text(rotation=45, ha="right"))
    )


def missingness_map(data, sort=True, legend_inside=False, title=None):
    """Tile map of missing values, one column per variable and one row per record.

    Variables are ordered from most to least missing, so the columns with the
    most missing values are on the left. The first record is at the top, as in the
    data. The percentage missing is shown in
    each axis label.

    Parameters
    ----------
    data : pandas.DataFrame
    sort : bool
        Order columns by their proportion of missing values.
    legend_inside : bool
        When ``True`` (and ``sort`` is on), place the legend in the top-right.
        Because the columns are sorted, the right-hand ones are the most complete,
        so a legend there sits over a solid 'Present' block and hides no missing
        marks.
    title : str, optional
        Plot title. When none is given (``None`` or an empty string), the title
        gives the share of all values that are missing, such as ``2.2% of all
        values are missing``.

    Returns
    -------
    plotnine.ggplot

    Examples
    --------
    >>> import depictr as dp
    >>> wb = dp.wellbeing_survey()
    >>> p = dp.missingness_map(wb, legend_inside=True)
    """
    miss = data.isna()
    frac = miss.mean()
    order = list(frac.sort_values(ascending=False).index) if sort else list(data.columns)
    labels = {c: f"{c} ({frac[c] * 100:.0f}%)" for c in order}
    # The records are numbered by position. An index can repeat a label, as after
    # pd.concat(), and two records would then share one row of the map.
    cells = miss[order].to_numpy()
    long = pd.DataFrame({
        "row": np.tile(np.arange(len(cells)), len(order)),
        "variable": pd.Categorical.from_codes(
            np.repeat(np.arange(len(order)), len(cells)),
            categories=[labels[c] for c in order], ordered=True),
        "missing": cells.ravel(order="F"),
    })
    long["status"] = long["missing"].map({True: "Missing", False: "Present"})
    overall = miss.to_numpy().mean()
    p = (
        ggplot(long, aes(x="variable", y="row", fill="status"))
        + geom_tile()
        + scale_fill_manual(values={"Present": "#d9d9d9", "Missing": ACCENT},
                            name=None)
        + labs(x="", y="Record",
               title=title or f"{overall * 100:.1f}% of all values are missing")
        + scale_y_reverse()
        + theme_depictr(grid="none")
        + theme(axis_text_x=element_text(rotation=45, ha="right"))
    )
    if legend_inside and sort:
        p = p + _legend_inside("top right")
    return p
