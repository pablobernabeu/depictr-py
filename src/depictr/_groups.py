"""One rule for the grouping variable of the grouped exploratory plots.

``_prepare_group()`` applies the R twin's ``prepare_group()`` rule to the
``group`` of ``explore_distribution()``, ``explore_categorical()``,
``scatter_trend()``, ``ecdf_plot()``, ``ridgeline_plot()``,
``group_comparison_plot()`` and ``raincloud_plot()``. A
numeric code with no more than 20 distinct values is a group like any other,
a missing group is dropped with a warning and an unused category takes no
slot in the palette, so the same data give the same groups and colours in
each of these functions and in their R counterparts.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_numeric_dtype
from plotnine import scale_color_manual, scale_fill_manual

from .palette import NA_VALUE, depictr_palette

#: A numeric group with more distinct values than this is taken for a
#: continuous variable, the threshold the R twin's explore_categorical()
#: applies to its ``x``.
_MAX_NUMERIC_GROUPS = 20


def _free_name(name, taken):
    """Return ``name``, with underscores added until no column in ``taken`` has it.

    The computed columns of a plot stand beside the user's own, whose names can
    be any, ``n`` and ``value`` included.
    """
    while name in taken:
        name += "_"
    return name


def _whole_numbers(values):
    """Whether every value is a whole number that a 64-bit integer holds exactly."""
    v = values.to_numpy(dtype=float)
    return bool(np.isfinite(v).all() and (v == np.round(v)).all()
                and (np.abs(v) < 2.0**53).all())


def _with_levels(values, levels, ordered: bool = False):
    """The values of a column as a categorical of the levels drawn.

    A declared level that no row holds is left out. pandas 3 warns when a
    categorical is rebuilt with fewer levels, and a later release will refuse to,
    so the values are read as plain objects.
    """
    return pd.Categorical(values.astype(object), categories=levels, ordered=ordered)


def _refuse_continuous_group(values, group):
    """Refuse a numeric group with more than 20 distinct values.

    One group per value of a continuous variable is never what was meant. A
    boolean is a category, although pandas counts it as numeric.
    """
    if is_numeric_dtype(values) and not is_bool_dtype(values):
        n_distinct = values.dropna().nunique()
        if n_distinct > _MAX_NUMERIC_GROUPS:
            raise ValueError(
                f"`group` ({group}) is numeric with {n_distinct} distinct "
                "values; it looks continuous, not categorical. Bin it, or "
                "convert it to a categorical first."
            )


def _prepare_group(data, group):
    """Prepare the grouping column of a grouped plot.

    The group becomes a categorical, so a numeric code is a group like any
    other. A numeric column with more than 20 distinct values raises, though,
    since one group per value of a continuous variable is never what was
    meant. Rows whose group is missing belong to no group, and they are dropped
    with the warning that ``depictr.survival_plot()`` gives. Categories left
    without rows are removed, so they take no slot in the legend or the
    palette. Each remaining level is given its colour by name, so it keeps that
    colour in every layer. Codes stored as floats, as a missing value leaves
    them, are labelled as whole numbers, as R labels them.

    Call it after the rows missing a plotted value have been set aside, so that
    the levels are those of the rows drawn.

    Parameters
    ----------
    data : pandas.DataFrame
        The rows to plot, which are left unmodified.
    group : str
        Name of the grouping column.

    Returns
    -------
    tuple
        A new frame of the rows with a group, whose group column is now a
        categorical of the levels in use, followed by those levels in order
        and a dict giving each level its colour from
        ``depictr.depictr_palette()``.
    """
    if group not in data.columns:
        raise KeyError(f"{group!r} is not a column of `data`.")
    values = data[group]
    _refuse_continuous_group(values, group)
    missing = values.isna().to_numpy()
    if len(values) and missing.all():
        raise ValueError("`group` is missing for every observation.")
    if missing.any():
        # stacklevel 3 points past the plotting function to the caller's line.
        warnings.warn(
            f"{int(missing.sum())} observation(s) with a missing group were "
            f"dropped.",
            UserWarning,
            stacklevel=3,
        )
        data = data.loc[~missing]
        values = data[group]
    if isinstance(values.dtype, pd.CategoricalDtype):
        codes = values.cat.remove_unused_categories()
    else:
        if is_float_dtype(values) and _whole_numbers(values):
            values = values.astype("int64")
        codes = values.astype("category")
    data = data.copy()
    data[group] = codes
    levels = list(codes.cat.categories)
    # No rows leave no levels, and depictr_palette() refuses n = 0.
    colours = depictr_palette(len(levels)) if levels else []
    palette = dict(zip(levels, colours, strict=True))
    return data, levels, palette


def _group_scales(palette, aesthetics=("color", "fill")):
    """Manual scales that give each level the colour ``palette`` names for it.

    A colour looked up by level does not depend on which levels a layer holds,
    so a level is drawn in the same colour in every layer of the figure.
    """
    make = {"color": scale_color_manual, "fill": scale_fill_manual}
    return [make[a](values=palette, na_value=NA_VALUE) for a in aesthetics]
