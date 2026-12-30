"""Forest plots for posterior or bootstrap draws.

A Bayesian fit or a bootstrap gives a sample of draws for each parameter rather
than a single estimate and a closed-form interval. These two functions summarise
that sample as a forest: the median as a point, with a thick inner band and a
thin outer band for two credible intervals. The default bands are the central
66% and 95%, so that the inner band shows the bulk of the posterior and the
outer band its tails. The pair is the default ``.width`` of the R package
ggdist (Kay, 2024), which depictr's R package draws with.

``frequentist_bayesian_plot()`` draws a frequentist estimate beside the
posterior, one row per shared term, so the two ways of quantifying uncertainty
can be compared for the same model.

Kay, M. (2024). ggdist: Visualizations of distributions and uncertainty in the
grammar of graphics. IEEE Transactions on Visualization and Computer Graphics,
30(1), 414-424. https://doi.org/10.1109/TVCG.2023.3327195
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from plotnine import (
    aes,
    coord_flip,
    geom_hline,
    geom_linerange,
    geom_point,
    ggplot,
    labs,
    position_dodge,
)

from .palette import BRAND
from .theme import scale_colour_depictr, theme_depictr

# Inner and outer credible-interval masses: ggdist's default .width, which the
# R twin's posterior_plot() uses.
_INNER = 0.66
_OUTER = 0.95


def _draws_to_frame(draws) -> pd.DataFrame:
    """Coerce a draws container to a DataFrame, one column per parameter.

    Accepts a ``pandas.DataFrame`` (returned as-is) or a mapping from
    parameter name to a 1-D array of draws. The arrays in a mapping may differ
    in length, so they are aligned into a frame column by column.
    """
    if isinstance(draws, pd.DataFrame):
        return draws
    if isinstance(draws, dict):
        if not draws:
            raise ValueError("`draws` is empty.")
        return pd.DataFrame({k: pd.Series(np.asarray(v).ravel())
                             for k, v in draws.items()})
    raise TypeError(
        "`draws` must be a pandas DataFrame (one column per parameter) or a "
        "dict of 1-D arrays of draws."
    )


# Columns that a sampler records beside the parameters: its indices, and the log
# densities of Stan and brms. The R twin leaves out the same ones.
_INDEX_COLUMNS = (".chain", ".iteration", ".draw", "draw", "chain", "iteration",
                  ".row")
_LOG_DENSITIES = ("lp__", "lprior")


def _parameters(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns of a draws table that hold parameters."""
    densities = [c for c in frame.columns if c in _LOG_DENSITIES]
    if densities:
        warnings.warn(f"Dropped the log density {' and '.join(densities)}, which "
                      "is not a parameter.", UserWarning, stacklevel=4)
    out = frame.drop(columns=[c for c in frame.columns
                              if c in _INDEX_COLUMNS or c in _LOG_DENSITIES])
    if out.shape[1] == 0:
        raise ValueError("`draws` holds no parameters.")
    return out


def _and_list(names) -> str:
    """Join names as 'a, b and c'."""
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def _summarise_draws(draws, labels=None) -> pd.DataFrame:
    """Median and the two credible intervals for every parameter column.

    Returns a tidy frame with columns ``term``, ``median`` and the inner and
    outer interval bounds. ``labels`` remaps the raw parameter names to display
    names.
    """
    frame = _parameters(_draws_to_frame(draws))
    inner_lo, inner_hi = (1 - _INNER) / 2, (1 + _INNER) / 2
    outer_lo, outer_hi = (1 - _OUTER) / 2, (1 + _OUTER) / 2
    rows = []
    for name in frame.columns:
        col = frame[name].to_numpy(dtype=float)
        col = col[~np.isnan(col)]
        if col.size == 0:
            raise ValueError(f"parameter {name!r} has no non-missing draws.")
        ql = np.quantile(col, [outer_lo, inner_lo, inner_hi, outer_hi])
        rows.append({
            "term": str(name),
            "median": float(np.median(col)),
            "outer_low": ql[0], "inner_low": ql[1],
            "inner_high": ql[2], "outer_high": ql[3],
        })
    out = pd.DataFrame(rows)
    if labels is not None:
        # Say so when a key matched nothing: a mistyped parameter name would
        # otherwise return a figure that looks exactly like the unlabelled one,
        # with no hint that the relabelling never happened.
        unused = set(labels) - set(out["term"])
        if unused:
            # Comma-joined rather than a Python list repr, so the R twin can
            # raise the same sentence verbatim.
            warnings.warn(
                f"`labels` keys not found among the parameters: "
                f"{', '.join(sorted(unused))}. The parameters are "
                f"{', '.join(out['term'])}.",
                stacklevel=3,
            )
        out["term"] = out["term"].map(lambda t: labels.get(t, t))
    return out


def posterior_plot(draws, labels=None, title=None):
    """Forest plot of posterior (or bootstrap) draws.

    Each parameter is one row: the median as a point, a thick inner band for the
    central 66% credible interval and a thin outer band for the central 95%.
    Both are equal-tailed (quantile) intervals, which leave the same share of
    the draws in either tail. The first parameter is at the top.

    Parameters
    ----------
    draws : pandas.DataFrame or dict of array-like
        The draws, one column (or dict entry) per parameter. A dict maps a
        parameter name to a 1-D array of draws. The arrays may differ in length.
        The columns ``.chain``, ``.iteration``, ``.draw``, ``draw``, ``chain``,
        ``iteration`` and ``.row`` are read as sampler indices and left out, and
        so are the log densities ``lp__`` and ``lprior``, with a warning.
    labels : dict, optional
        Remap raw parameter names to display names, ``{raw: shown}``. Names not
        in the mapping are left unchanged. A key that matches no parameter
        warns, since a mistyped one would otherwise do nothing.
    title : str, optional
        Plot title.

    Returns
    -------
    plotnine.ggplot

    Examples
    --------
    >>> import depictr as dp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> draws = {"stress": rng.normal(-0.4, 0.1, 500),
    ...           "sleep_hours": rng.normal(0.3, 0.1, 500)}
    >>> p = dp.posterior_plot(draws)
    """
    est = _summarise_draws(draws, labels=labels)
    # Reverse so the first parameter sits at the top once the axes are flipped.
    levels = list(est["term"])[::-1]
    est = est.assign(term=pd.Categorical(est["term"], categories=levels,
                                         ordered=True))
    # geom_linerange is vertical (x, ymin, ymax), so build it upright on the
    # estimate scale and flip to a horizontal forest at the end.
    return (
        ggplot(est, aes(x="term"))
        + geom_hline(yintercept=0, linetype="dashed", color="#9e9e9e")
        + geom_linerange(aes(ymin="outer_low", ymax="outer_high"),
                         color=BRAND, size=0.8)
        + geom_linerange(aes(ymin="inner_low", ymax="inner_high"),
                         color=BRAND, size=1.8)
        + geom_point(aes(y="median"), color=BRAND, size=2.8)
        + coord_flip()
        + labs(x="", y="Estimate", title=title)
        + theme_depictr()
    )


def frequentist_bayesian_plot(frequentist, bayesian, title=None):
    """Overlay a frequentist estimate against a Bayesian posterior per term.

    For each term, the two sources share a row, offset slightly so they do not
    overlap. The frequentist side shows the point estimate with its confidence
    interval, and the Bayesian side shows the posterior median with the inner 66%
    and outer 95% credible intervals. The sources are told apart by colour (brand
    blue for frequentist, the palette's orange for Bayesian).

    Only terms present in both sources are drawn. They are matched by the label
    that [`compare_models`][depictr.compare_models] gives them, so the ``b_``
    prefix of brms is no obstacle, and drawn under the frequentist name. When
    the draws hold both ``b_Intercept`` and ``Intercept``, as a full export of a
    brms fit does, the latter, which belongs to the centred predictors, is
    dropped with a warning, as in the R package. So is each centred threshold of
    an ordinal fit, such as ``Intercept[1]`` beside ``b_Intercept[1]``. Any
    other two terms of one source that take the same label, such as
    ``b_rainfall`` and ``rainfall``, raise ``ValueError``.

    The frequentist confidence level is whatever
    [`depictr.models.tidy_estimates`][] reads from the model (95% for a fitted
    statsmodels result), matching the Bayesian outer band.

    Parameters
    ----------
    frequentist : statsmodels results object or pandas.DataFrame
        A fitted model or a tidy estimate frame, as accepted by
        [`depictr.models.tidy_estimates`][].
    bayesian : pandas.DataFrame or dict of array-like
        Posterior draws, one column (or dict entry) per term, as accepted by
        [`posterior_plot`][depictr.posterior_plot].
    title : str, optional
        Plot title.

    Returns
    -------
    plotnine.ggplot

    Examples
    --------
    >>> import depictr as dp
    >>> import numpy as np
    >>> import statsmodels.formula.api as smf
    >>> cy = dp.crop_yield()
    >>> model = smf.ols('Q("yield") ~ fertiliser + rainfall + soil_ph', cy).fit()
    >>> rng = np.random.default_rng(0)
    >>> draws = {t: rng.normal(model.params[t], model.bse[t], 500)
    ...          for t in model.params.index if t != "Intercept"}
    >>> p = dp.frequentist_bayesian_plot(model, draws)
    """
    from .models import tidy_estimates
    from .terms import _check_distinct, _design_labels, _term_labels

    freq = tidy_estimates(frequentist).rename(columns={
        "estimate": "median", "conf_low": "outer_low", "conf_high": "outer_high",
    })
    # The frequentist CI has no inner band; leave it absent for that source.
    freq = freq.assign(inner_low=np.nan, inner_high=np.nan,
                       source="Frequentist")
    draws = _draws_to_frame(bayesian)
    # brms samples the intercept at the mean of the predictors, and derives
    # b_Intercept, the counterpart of the frequentist one, from it. An ordinal
    # fit has such a pair for each threshold, as Intercept[1] and b_Intercept[1].
    names = set(draws.columns)
    centred = [c for c in draws.columns if isinstance(c, str)
               and re.fullmatch(r"Intercept(\[.*\])?", c) and f"b_{c}" in names]
    if centred:
        warnings.warn(f"Dropped {_and_list(centred)}, which brms records for the "
                      "centred predictors, and kept "
                      f"{_and_list([f'b_{c}' for c in centred])}.", UserWarning,
                      stacklevel=2)
        draws = draws.drop(columns=centred)
    bayes = _summarise_draws(draws).assign(source="Bayesian")

    # The posterior's terms take the names of the frequentist ones they match.
    auto = ({} if isinstance(frequentist, pd.DataFrame)
            else _design_labels(frequentist, "times"))
    for side in (freq, bayes):
        side["label"] = _term_labels(side["term"], None, auto, "times")
        _check_distinct(side["term"], side["label"],
                        "leave one out or give it another name")
    known = dict(zip(freq["label"], freq["term"], strict=True))
    bayes["term"] = [known.get(label, term) for label, term
                     in zip(bayes["label"], bayes["term"], strict=True)]

    shared = [t for t in freq["term"] if t in set(bayes["term"])]
    if not shared:
        raise ValueError(
            "the frequentist and Bayesian inputs share no term names."
        )
    both = pd.concat([freq[freq["term"].isin(shared)],
                      bayes[bayes["term"].isin(shared)]], ignore_index=True)

    # The first shared term sits at the top once flipped. The sources take the
    # first two palette colours, the brand blue and the orange.
    both = both.assign(
        term=pd.Categorical(both["term"], categories=shared[::-1], ordered=True),
        source=pd.Categorical(both["source"],
                              categories=["Frequentist", "Bayesian"]),
    )
    dodge = position_dodge(width=0.5)
    return (
        ggplot(both, aes(x="term", color="source"))
        + geom_hline(yintercept=0, linetype="dashed", color="#9e9e9e")
        + geom_linerange(aes(ymin="outer_low", ymax="outer_high"),
                         position=dodge, size=0.8)
        + geom_linerange(aes(ymin="inner_low", ymax="inner_high"),
                         position=dodge, size=1.8, na_rm=True)
        + geom_point(aes(y="median"), position=dodge, size=2.8)
        + scale_colour_depictr(name="Source")
        + coord_flip()
        + labs(x="", y="Estimate", title=title)
        + theme_depictr()
    )
