"""Statistical-power plots, themed consistently.

Power analysis answers how large a sample needs to be to detect an effect of a
given size. The curve of power against sample size is the usual way to read
that number. ``power_curve_plot()`` draws a power curve from a tidy table
computed elsewhere, such as with statsmodels' power solvers, G*Power, a
simulation, pilotr or a paper. It does no power calculation of its own.
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Mapping

import pandas as pd
from plotnine import (
    aes,
    annotate,
    geom_hline,
    geom_line,
    geom_linerange,
    geom_point,
    geom_ribbon,
    geom_vline,
    ggplot,
    labs,
    scale_linetype_manual,
    scale_y_continuous,
)

from .palette import BRAND, REFERENCE
from .theme import scale_colour_depictr, scale_fill_depictr, theme_depictr

# The conventional target power: an 80% chance of detecting a true effect
# (Cohen, 1988). Drawn as a reference line so the crossing sample size is easy
# to read off.
_TARGET_POWER = 0.8

# Column names read without being named, as in the R twin. Sample size: simr's
# summary gives `nlevels`, and pilotr's sweeps over participants give
# `n_subject`. Power: simr gives `mean`. A power column found here is labelled
# "Power" on the axis.
_N_CANDIDATES = ("n", "nlevels", "x", "sample_size", "n_subject")
_POWER_CANDIDATES = ("power", "mean", "p")
# The R package pilotr names the focal effect `effect` in power curves and
# `param` in precision curves. A tidy coefficient table names it `term`.
_GROUP_CANDIDATES = ("effect", "param", "term")
_LOWER_CANDIDATES = ("lower", "ci_low", "conf.low")
_UPPER_CANDIDATES = ("upper", "ci_high", "conf.high")

# The R twin's grey88 band and grey50 error bars.
_BAND_FILL = "#e0e0e0"
_BAR_COLOUR = "#7f7f7f"

# plotnine's own four line types, then four dash patterns in matplotlib's form
# of an offset and the lengths drawn and skipped.
_LINE_PATTERNS = ("solid", "dashed", "dashdot", "dotted", (0, (8, 2)),
                  (0, (3, 1, 1, 1, 1, 1)), (0, (1, 4)), (0, (8, 2, 2, 2)))

# The fields of pilotr's target_n() and solve_curve() that `solved` reads.
_SOLVED_FIELDS = ("value", "lo", "hi")


def _pick(data, candidates):
    return next((c for c in candidates if c in data.columns), None)


def _is_finite_number(value):
    # A bool is an int to Python, but a flag is not a sample size, and the R
    # twin's is.numeric() refuses TRUE.
    return (isinstance(value, numbers.Real) and not isinstance(value, bool)
            and math.isfinite(value))


def _solved_marks(solved):
    """The solved value and its bounds, as a dict of floats.

    pilotr's ``target_n()`` and ``solve_curve()`` return a dict with the solved
    value in ``value`` and its confidence bounds in ``lo`` and ``hi``, among
    other keys. A one-row DataFrame holding the three is read alike, and
    anything else is refused, a Series included, as the R twin refuses a named
    vector.
    """
    if solved is None:
        return None
    if isinstance(solved, pd.DataFrame):
        marks = ({f: solved[f].iloc[0] for f in _SOLVED_FIELDS
                  if f in solved.columns} if len(solved) == 1 else {})
    elif isinstance(solved, Mapping):
        marks = {f: solved[f] for f in _SOLVED_FIELDS if f in solved}
    else:
        marks = {}
    if (len(marks) != len(_SOLVED_FIELDS)
            or not all(_is_finite_number(v) for v in marks.values())):
        raise ValueError("`solved` needs numeric `value`, `lo` and `hi`, as "
                         "pilotr's target_n() returns.")
    return {f: float(v) for f, v in marks.items()}


def _plain_numbers(data, columns):
    """Return ``data`` with the named columns as numbers.

    A sweep read back as text, or stored as a categorical, is read by its
    values. A label that is no number is refused by name, with the R twin's
    message.
    """
    data = data.copy()
    for col in columns:
        if col is None or pd.api.types.is_numeric_dtype(data[col]):
            continue
        values = data[col].astype(object)
        numbers_ = pd.to_numeric(values, errors="coerce")
        odd = numbers_.isna() & values.notna()
        if odd.any():
            raise ValueError(f"The column `{col}` must hold numbers, and it "
                             f"holds '{values[odd].iloc[0]}'.")
        data[col] = numbers_
    return data


def _check_column(data, col, arg):
    if col is not None and col not in data.columns:
        raise KeyError(f"Column {col!r} (argument `{arg}`) not found in the data.")
    return col


def power_curve_plot(data, n=None, power=None, group=None, title=None,
                     target=_TARGET_POWER, lower=None, upper=None,
                     ribbon=True, y_lab=None, solved=None):
    """Line plot of statistical power against sample size.

    Reads a precomputed tidy table and draws power as a function of sample size,
    with a dashed reference line at the target power (0.8 by default). Where the
    curve crosses the line is the sample size that reaches adequate power.

    A table may hold several curves, one per effect or design, stacked by row.
    Each is drawn as its own line, told apart by colour and line type. The
    tables pilotr returns are read as they are. Its Python ``power_curve()``
    returns a list of dicts holding ``n_subject``, ``power``, ``power_lo`` and
    ``power_hi`` among other keys. In the R package pilotr,
    ``power_curve_mixed()`` gives ``n_subject``, ``effect``, ``power``,
    ``power_lo`` and ``power_hi``, and ``precision_curve()`` gives
    ``n_subject``, ``param`` and the decision probabilities ``p_meaningful``
    and ``p_equivalent`` with their own ``_lo`` and ``_hi`` bounds, which
    ``power`` can name. The sample size that pilotr's ``target_n()`` solves
    from such a curve, and its interval, can be marked on the plot with
    ``solved``.

    Parameters
    ----------
    data : pandas.DataFrame or list of dict
        A tidy table with one row per sample size (per curve, if there are
        several). A list of dicts, one per row, is read with
        ``pandas.DataFrame``.
    n : str, optional
        Name of the sample-size column. By default, the first of ``n``,
        ``nlevels``, ``x``, ``sample_size`` and ``n_subject`` present.
    power : str, optional
        Name of the power column, on the 0-1 scale. By default, the first of
        ``power``, ``mean`` and ``p`` present. Any proportion works, such as
        pilotr's ``p_meaningful``.
    group : str, optional
        A column that separates several curves. Each level is drawn as its own
        line, in its own colour and line type. The eight line types repeat from
        the ninth curve on. Rows with a missing group are dropped with a
        warning. By default, an ``effect``,
        ``param`` or ``term`` column with more than one level is used, with a
        warning. Rows that share a sample size with no such column raise a
        ``ValueError``, because joining them would draw a zig-zag.
    title : str, optional
        Plot title.
    target : float, optional
        Target power, drawn as a horizontal reference line. ``None`` omits it.
    lower, upper : str, optional
        Columns holding the lower and upper confidence limits. Name both or
        neither. By default, ``<power>_lo`` and ``<power>_hi`` are used, then
        ``lower`` and ``upper``, ``ci_low`` and ``ci_high`` or ``conf.low`` and
        ``conf.high``.
    ribbon : bool
        Whether to draw the confidence band as a shaded ribbon (``True``) or as
        error bars (``False``).
    y_lab : str, optional
        Y-axis label. By default, 'Power' when the power column is one of the
        default names, and the column's name otherwise.
    solved : dict or pandas.DataFrame, optional
        A sample size solved from the curve, with its confidence interval: a
        dict with numeric ``value``, ``lo`` and ``hi``, as pilotr's
        ``target_n()`` and ``solve_curve()`` return, or a one-row DataFrame
        with the same columns. Other keys are ignored. The solved value is
        drawn as a dashed vertical line and its interval as a grey band behind
        the curve. An interval that reaches past the swept sizes widens the
        x-axis to show it. Anything else raises ``ValueError``.

    Returns
    -------
    plotnine.ggplot

    References
    ----------
    Cohen, J. (1988). Statistical power analysis for the behavioral sciences
    (2nd ed.). Lawrence Erlbaum Associates.

    Examples
    --------
    >>> import depictr as dp
    >>> import pandas as pd
    >>> from statsmodels.stats.power import TTestIndPower
    >>> analysis = TTestIndPower()
    >>> power = pd.DataFrame({"n": range(25, 425, 25)})
    >>> power["power"] = [analysis.power(effect_size=0.5, nobs1=n, alpha=0.05)
    ...                   for n in power["n"]]
    >>> p = dp.power_curve_plot(power)

    The sample size at which the curve reaches 80% power, with its interval,
    in the form pilotr's ``target_n()`` returns. The interval here is
    illustrative:

    >>> p = dp.power_curve_plot(power, solved={"value": 64, "lo": 57, "hi": 72})

    Two curves in one table, laid out as the R package pilotr's
    ``power_curve_mixed()`` returns them, one row per sample size and effect:

    >>> rows = [
    ...     {"n_subject": n, "effect": e, "power": pw,
    ...      "power_lo": pw - 0.08, "power_hi": pw + 0.08}
    ...     for n, e, pw in [(20, "condition", 0.31), (20, "frequency", 0.12),
    ...                      (40, "condition", 0.58), (40, "frequency", 0.21),
    ...                      (60, "condition", 0.78), (60, "frequency", 0.33)]
    ... ]
    >>> p = dp.power_curve_plot(rows, group="effect")
    """
    marks = _solved_marks(solved)
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    n = _check_column(data, n, "n") or _pick(data, _N_CANDIDATES)
    power = _check_column(data, power, "power") or _pick(data, _POWER_CANDIDATES)
    if n is None or power is None:
        raise KeyError("Could not find sample-size and power columns in the "
                       "data. Name them with `n` and `power`.")

    _check_column(data, lower, "lower")
    _check_column(data, upper, "upper")
    if (lower is None) != (upper is None):
        raise ValueError("Name both `lower` and `upper`, or neither.")
    if lower is None:
        # The bounds of the chosen power column come first, so that a pilotr
        # precision table banded by p_meaningful_lo is not given another
        # column's bounds.
        lower = _pick(data, (f"{power}_lo", *_LOWER_CANDIDATES))
        upper = _pick(data, (f"{power}_hi", *_UPPER_CANDIDATES))
    has_band = lower is not None and upper is not None
    data = _plain_numbers(data, (n, power, lower, upper))
    if has_band:
        # A normal-approximation interval can pass 0 or 1, where the axis ends
        # and would take the limit, and the band with it, out of the figure.
        data[lower] = data[lower].clip(0, 1)
        data[upper] = data[upper].clip(0, 1)

    group = _check_column(data, group, "group")
    if group is None:
        # A column with a single level names the one curve the table holds and
        # separates nothing.
        multi = [c for c in _GROUP_CANDIDATES
                 if c in data.columns and data[c].dropna().nunique() > 1]
        if multi:
            group = multi[0]
            warnings.warn(
                f"power_curve_plot(): drawing one curve per level of `{group}`, "
                f"with sample size from `{n}` and power from `{power}`. Name "
                f"the column with `group` to silence this warning.",
                UserWarning,
                stacklevel=2,
            )

    if group is not None:
        missing = data[group].isna()
        if len(data) and missing.all():
            raise ValueError("`group` is missing for every observation.")
        if missing.any():
            warnings.warn(
                f"{int(missing.sum())} observation(s) with a missing group were "
                "dropped.",
                UserWarning,
                stacklevel=2,
            )
            data = data[~missing]

    rows = data[data[n].notna()]
    if group is None:
        if rows[n].duplicated().any():
            raise ValueError("Several rows share a sample size; name the column "
                             "that separates the curves with `group`.")
    else:
        if rows.duplicated(subset=[n, group]).any():
            raise ValueError("Several rows of one curve share a sample size. "
                             "Summarise them, or name a column that separates "
                             "them with `group`.")
        # Levels in their order of appearance, as in the R twin, and drawn as
        # discrete even when the column holds numbers.
        data = data.assign(**{group: pd.Categorical(
            data[group], categories=pd.unique(data[group].dropna()))})

    if y_lab is None:
        y_lab = "Power" if power in _POWER_CANDIDATES else power

    mapping = (aes(x=n, y=power, color=group, linetype=group, group=group)
               if group else aes(x=n, y=power))
    p = ggplot(data, mapping)

    if marks is not None:
        # First, so that the interval lies behind the confidence band and the
        # curve. The fill and opacity are those of the R twin's ROPE band in
        # posterior_plot().
        p = p + annotate("rect", xmin=marks["lo"], xmax=marks["hi"],
                         ymin=-math.inf, ymax=math.inf, fill=REFERENCE,
                         alpha=0.15)

    if has_band:
        if ribbon and group:
            # Translucent, so that overlapping bands stay visible, and without
            # the line type, which belongs to the curve.
            p = (p + geom_ribbon(aes(ymin=lower, ymax=upper, fill=group),
                                 alpha=0.15, color="none", linetype="solid",
                                 show_legend=False)
                 + scale_fill_depictr(guide=None))
        elif ribbon:
            p = p + geom_ribbon(aes(ymin=lower, ymax=upper), fill=_BAND_FILL)
        elif group:
            p = p + geom_linerange(aes(ymin=lower, ymax=upper),
                                   linetype="solid")
        else:
            p = p + geom_linerange(aes(ymin=lower, ymax=upper),
                                   color=_BAR_COLOUR)

    if target is not None and not pd.isna(target):
        p = p + geom_hline(yintercept=target, linetype="dashed",
                           color="#9e9e9e")
    if marks is not None:
        p = p + geom_vline(xintercept=marks["value"], linetype="dashed",
                           color=REFERENCE)
    if group:
        # plotnine's own scale stops at its four patterns.
        n_curves = len(data[group].cat.categories)
        patterns = [_LINE_PATTERNS[i % len(_LINE_PATTERNS)] for i in range(n_curves)]
        p = (p + geom_line(size=0.9) + geom_point(size=2)
             + scale_colour_depictr()
             + scale_linetype_manual(values=patterns))
    else:
        p = (p + geom_line(color=BRAND, size=0.9)
             + geom_point(color=BRAND, size=2))
    return (
        p
        + scale_y_continuous(limits=(0, 1))
        + labs(x="Sample size", y=y_lab, color=group, linetype=group,
               title=title)
        + theme_depictr()
    )
