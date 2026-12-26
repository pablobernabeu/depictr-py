"""Argument checks that several modules share, worded as the R twin words them."""

from __future__ import annotations

import numbers

import numpy as np


def _check_conf_level(conf_level, allow_none: bool = False) -> None:
    """Refuse a confidence level outside (0, 1).

    A level given as a percentage, such as 95, has no normal or t quantile, so
    the intervals would come out NaN or the call would fail at a later step,
    and a level of 0 or 1 would draw a zero-width or an unbounded interval.
    Every function that takes a ``conf_level`` calls this first, so each
    refuses the same values with the R twin's message. ``allow_none`` admits
    ``None`` where it leaves the limits out, as ``NA`` does in R.
    """
    if allow_none and conf_level is None:
        return
    if (isinstance(conf_level, bool) or not isinstance(conf_level, numbers.Real)
            or not 0 < conf_level < 1):
        raise ValueError(
            "`conf_level` must be a single number strictly between 0 and 1"
            + (", or None to leave the limits out." if allow_none else ".")
        )


def _select_columns(data, cols):
    """The columns named in ``cols``, or every numeric column without it.

    ``cols`` can be any sequence of names, such as a slice of ``data.columns``,
    and a single string is one name. pandas counts a duration as a number, and
    it is left out of the numeric columns here, as R's ``is.numeric()`` leaves
    out a ``difftime``.
    """
    if cols is None:
        return data.select_dtypes(include="number", exclude="timedelta")
    return data[[cols] if isinstance(cols, str) else list(cols)]


def _is_constant(values) -> bool:
    """Whether a column is constant, or constant up to rounding error.

    The standard deviation is judged against the size of the values, so the
    answer does not depend on the unit they are recorded in. A column of nothing
    but rounding errors, such as the difference of two equal sums, varies around
    zero and is told by its grid: the errors are small multiples of one power of
    two, which measurements in a tiny unit never are. A column with an infinite
    value is not constant. The R twin applies the same rule.
    """
    v = values.dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return True
    if not np.isfinite(v).all():
        return False
    top = np.abs(v).max()
    if v.std(ddof=1) <= 1e-12 * top:
        return True
    steps = v / 2.0 ** (np.floor(np.log2(top)) - 16)
    return bool(top < 1e-9 and (steps == np.round(steps)).all())
