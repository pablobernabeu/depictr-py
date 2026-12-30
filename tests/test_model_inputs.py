"""Predictor types, column names and model classes that the model plots have to
read as the fit did."""

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import depictr as dp

CY = dp.crop_yield()
CY = CY.assign(wet=CY["rainfall"] > CY["rainfall"].quantile(0.7),
               block=np.resize([1, 1, 2, 3, 3, 3], len(CY)))


def draws_without_error(p):
    plt.close(p.draw(show=False))


# --- held and swept categories ----------------------------------------------


@pytest.mark.parametrize("term, column, mode", [
    ("wet", "wet", False), ("C(block)", "block", 3), ('C(Q("block"))', "block", 3)])
@pytest.mark.parametrize("fit", ["ols", "glm"])
def test_a_category_stored_as_numbers_is_held_at_its_mode(term, column, mode, fit):
    if fit == "ols":
        model = smf.ols(f'Q("yield") ~ fertiliser + {term}', CY).fit()
    else:
        data = CY.assign(high=(CY["yield"] > CY["yield"].median()).astype(int))
        model = smf.glm(f"high ~ fertiliser + {term}", data,
                        family=sm.families.Binomial()).fit()
    p = dp.effects_plot(model, "fertiliser", n=5)
    grid = pd.DataFrame({"fertiliser": p.data["fertiliser"], column: mode})
    np.testing.assert_allclose(p.data["fit"], model.predict(grid))
    with pytest.raises(TypeError, match="must be numeric"):
        dp.effects_plot(model, column)
    with pytest.raises(TypeError, match="needs a numeric x"):
        dp.interaction_plot(model, column, "fertiliser")
    by_level = dp.interaction_plot(model, "fertiliser", column, n=5)
    assert by_level.data[column].nunique() == CY[column].nunique()


def test_interaction_levels_follow_the_declared_order():
    wb = dp.wellbeing_survey()
    model = smf.ols("life_satisfaction ~ stress * education", wb).fit()
    p = dp.interaction_plot(model, "stress", "education", n=5)
    assert list(p.data["education"].cat.categories) == [
        "secondary", "undergraduate", "postgraduate"]
    d = pd.DataFrame({"x": np.arange(40.0), "dose": np.resize([10.0, 2, 1], 40)})
    d["y"] = d["x"] + d["dose"] + np.sin(d["x"])
    q = dp.interaction_plot(smf.ols("y ~ x + C(dose)", d).fit(), "x", "dose", n=5)
    assert list(q.data["dose"].cat.categories) == ["1", "2", "10"]


def test_a_continuous_group_is_refused():
    # Twenty values are the most that a numeric group may hold. A column that
    # the formula wraps in C() is a category, however many values it holds.
    d = pd.DataFrame({"x": np.arange(84.0), "few": np.resize(np.arange(20.0), 84),
                      "many": np.resize(np.arange(21.0), 84)})
    d["y"] = d["x"] + d["many"] + np.sin(d["x"])
    model = smf.ols("y ~ x + few + many", d).fit()
    with pytest.raises(ValueError, match=r"`group` \(many\) is numeric with 21 distinct "
                                         "values; it looks continuous"):
        dp.interaction_plot(model, "x", "many", n=2)
    p = dp.interaction_plot(model, "x", "few", n=2)
    assert p.data["few"].nunique() == 20
    p = dp.interaction_plot(smf.ols("y ~ x + C(many)", d).fit(), "x", "many", n=2)
    assert p.data["many"].nunique() == 21


@pytest.mark.parametrize("name", ["fit", "lower", "upper"])
def test_a_predictor_may_be_named_after_a_prediction_column(name):
    d = CY.rename(columns={"fertiliser": name, "yield": "y"})
    model = smf.ols(f"y ~ {name} * treatment", d).fit()
    p = dp.effects_plot(model, name, n=5)
    draws_without_error(p)
    grid = pd.DataFrame({name: np.linspace(d[name].min(), d[name].max(), 5),
                         "treatment": d["treatment"].mode().iloc[0]})
    np.testing.assert_allclose(p.data["fit"], model.predict(grid))
    draws_without_error(dp.interaction_plot(model, name, "treatment", n=5))
    e = CY.rename(columns={"treatment": name, "yield": "y"})
    q = dp.interaction_plot(smf.ols(f"y ~ fertiliser * {name}", e).fit(),
                            "fertiliser", name, n=5)
    draws_without_error(q)
    assert (q.data["lower"] < q.data["fit"]).all()
    assert (q.data["fit"] < q.data["upper"]).all()


def test_a_result_without_a_mean_prediction_is_refused_by_name():
    model = smf.logit("accuracy ~ word_frequency", dp.lexical_decision()).fit(disp=0)
    with pytest.raises(TypeError, match="not one of Logit"):
        dp.effects_plot(model, "word_frequency")


# --- coefficients -----------------------------------------------------------


def test_the_dispersion_of_a_count_model_is_no_coefficient():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    d = pd.DataFrame({"x": x, "alpha": rng.normal(size=300),
                      "y": rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.4 * x)))})
    model = smf.negativebinomial("y ~ x", d).fit(disp=0)
    est = dp.tidy_estimates(model)
    assert est["term"].tolist() == ["Intercept", "x"]
    np.testing.assert_allclose(est["estimate"], model.params.iloc[:2])
    arrays = sm.NegativeBinomial(d["y"].to_numpy(), sm.add_constant(x)).fit(disp=0)
    assert len(dp.tidy_estimates(arrays)) == 2
    # A predictor that is called alpha stays, and so do all terms of a model
    # without a dispersion.
    named = smf.negativebinomial("y ~ x + alpha", d).fit(disp=0)
    assert dp.tidy_estimates(named)["term"].tolist() == ["Intercept", "x", "alpha"]
    geometric = smf.negativebinomial("y ~ x", d, loglike_method="geometric").fit(disp=0)
    assert dp.tidy_estimates(geometric)["term"].tolist() == ["Intercept", "x"]


def test_a_multinomial_result_is_refused_by_name():
    wb = dp.wellbeing_survey()
    model = sm.MNLogit(wb["education"].cat.codes, sm.add_constant(wb["stress"])
                       ).fit(disp=0)
    with pytest.raises(TypeError, match="MNLogit result has a set of coefficients"):
        dp.tidy_estimates(model)


# --- power_curve_plot -------------------------------------------------------


def _curves(k):
    return pd.DataFrame([{"n": n, "effect": f"e{i}", "power": min(0.08 * i + n / 100, 1)}
                         for i in range(k) for n in (10, 20, 30)])


@pytest.mark.parametrize("k", [4, 5, 9])
def test_any_number_of_power_curves_is_drawn(k):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*colou?rblind.*|.*interpolat.*")
        p = dp.power_curve_plot(_curves(k), group="effect")
        fig = p.draw(show=False)
    lines = [line for line in fig.axes[0].lines if len(line.get_xdata()) == 3]
    styles = {str(line._unscaled_dash_pattern) for line in lines}
    plt.close(fig)
    assert len(styles) == min(k, 8)


def test_a_power_row_without_a_group_is_dropped_with_a_warning():
    d = _curves(3)
    d.loc[0, "effect"] = None
    with pytest.warns(UserWarning, match="1 observation.* missing group"):
        p = dp.power_curve_plot(d, group="effect")
    draws_without_error(p)
    assert len(p.data) == 8


def test_power_limits_are_kept_inside_the_axis():
    d = pd.DataFrame({"n": [10, 20, 30, 40], "power": [0.03, 0.75, 0.9, 0.97],
                      "lower": [-0.01, 0.67, np.nan, 0.94],
                      "upper": [0.09, 0.83, 0.96, 1.003]})
    p = dp.power_curve_plot(d)
    assert p.data["upper"].tolist() == [0.09, 0.83, 0.96, 1]
    assert p.data["lower"].iloc[0] == 0
    assert np.isnan(p.data["lower"].iloc[2])
    assert d["upper"].iloc[3] == 1.003


def test_sample_sizes_stored_as_text_or_categories_are_read_as_numbers():
    sizes = ["10", "20", "100"]
    for n in (sizes, pd.Categorical(sizes), pd.Categorical([10, 20, 100])):
        p = dp.power_curve_plot(pd.DataFrame({"n": n, "power": [0.2, 0.4, 0.9]}),
                                solved={"value": 64, "lo": 57, "hi": 72})
        assert p.data["n"].tolist() == [10, 20, 100]
        draws_without_error(p)
    with pytest.raises(ValueError, match="`n` must hold numbers, and it holds 'all'"):
        dp.power_curve_plot(pd.DataFrame({"n": ["10", "all"], "power": [0.2, 0.4]}))


# --- posteriors -------------------------------------------------------------


def test_sampler_columns_are_not_drawn_as_parameters():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({".chain": np.repeat([1, 2], 100),
                      ".iteration": np.tile(range(1, 101), 2),
                      ".draw": range(1, 201), "stress": rng.normal(-0.4, 0.1, 200),
                      "lp__": rng.normal(-500, 2, 200)})
    with pytest.warns(UserWarning, match="lp__"):
        p = dp.posterior_plot(d)
    assert p.data["term"].tolist() == ["stress"]
    with pytest.raises(ValueError, match="no parameters"):
        dp.posterior_plot(d[[".chain", ".draw"]])


def test_brms_names_meet_the_frequentist_terms():
    model = smf.ols('Q("yield") ~ fertiliser + rainfall', CY).fit()
    rng = np.random.default_rng(1)
    draws = {f"b_{t}": rng.normal(model.params[t], model.bse[t], 400)
             for t in model.params.index}
    p = dp.frequentist_bayesian_plot(model, draws)
    assert set(p.data["term"]) == {"Intercept", "fertiliser", "rainfall"}
    assert len(p.data) == 6
    with pytest.raises(ValueError, match="share the label"):
        dp.frequentist_bayesian_plot(
            model, {**draws, "rainfall": rng.normal(size=400)})


def test_a_draws_column_sharing_a_label_is_told_what_can_be_done():
    # frequentist_bayesian_plot() has no `labels` argument to advise.
    model = smf.ols("fertiliser ~ rainfall", CY).fit()
    draws = {"b_Intercept": [1.0, 2, 3], "rainfall": [1.0, 2, 3], "b_rainfall": [1.0, 2, 3]}
    with pytest.raises(ValueError, match="share the label 'rainfall'; leave one out or "
                                         "give it another name"):
        dp.frequentist_bayesian_plot(model, draws)


def test_the_centred_intercept_of_brms_gives_way_to_the_other():
    # The draws of a brms fit hold Intercept, the intercept of the centred
    # predictors, beside b_Intercept.
    model = smf.ols("fertiliser ~ rainfall", CY).fit()
    draws = pd.DataFrame({"b_Intercept": [1.0, 2, 3], "b_rainfall": [1.0, 2, 3],
                          "sigma": [1.0, 2, 3], "Intercept": [7.0, 8, 9]})
    kept = dp.frequentist_bayesian_plot(model, draws.drop(columns="Intercept"))
    for given in (draws, dict(draws)):
        with pytest.warns(UserWarning, match="Dropped Intercept, .*kept b_Intercept"):
            p = dp.frequentist_bayesian_plot(model, given)
        pd.testing.assert_frame_equal(p.data, kept.data)
    assert "Intercept" in draws
    # An intercept of another source stands alone and is kept.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = dp.frequentist_bayesian_plot(model, draws[["Intercept", "sigma"]])
    assert set(p.data["term"]) == {"Intercept"}


def test_the_centred_thresholds_of_brms_give_way_to_the_others():
    # An ordinal fit has the pair once for each threshold.
    table = pd.DataFrame({"term": ["x", "Intercept[1]"], "estimate": [0.0, 0],
                          "conf_low": [-1.0, -1], "conf_high": [1.0, 1]})
    draws = pd.DataFrame({"b_Intercept[1]": [1.0, 2, 3], "b_Intercept[2]": [2.0, 3, 4],
                          "b_Intercept[3]": [3.0, 4, 5], "b_x": [1.0, 2, 3],
                          "Intercept[1]": [7.0, 8, 9], "Intercept[2]": [8.0, 9, 10],
                          "Intercept[3]": [9.0, 10, 11]})
    with pytest.warns(UserWarning, match=re.escape(
            "Dropped Intercept[1], Intercept[2] and Intercept[3], which brms records for "
            "the centred predictors, and kept b_Intercept[1], b_Intercept[2] and "
            "b_Intercept[3].")):
        p = dp.frequentist_bayesian_plot(table, draws)
    medians = p.data[p.data["source"] == "Bayesian"].set_index("term")["median"]
    assert medians.to_dict() == {"x": 2.0, "Intercept[1]": 2.0}


def test_a_term_given_twice_in_one_table_is_refused():
    table = pd.DataFrame({"term": ["a", "a"], "estimate": [1.0, 2.0],
                          "conf_low": [0.0, 1.0], "conf_high": [2.0, 3.0]})
    message = "The term a appears more than once"
    with pytest.raises(ValueError, match=message):
        dp.coefficient_plot(table)
    with pytest.raises(ValueError, match=message):
        dp.compare_models({"m": table, "n": table.iloc[:1]})
    # A label for each row tells the two apart.
    assert len(dp.coefficient_plot(table, labels=["first", "second"]).data) == 2


def test_the_precision_and_the_thresholds_of_a_model_are_no_coefficients():
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    from statsmodels.othermod.betareg import BetaModel

    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=300)})
    latent = d["x"] + rng.normal(size=300)
    d["share"] = np.clip(1 / (1 + np.exp(-latent)), 0.01, 0.99)
    d["level"] = pd.cut(latent, [-np.inf, -0.5, 0.5, np.inf], labels=["a", "b", "c"])
    beta = BetaModel.from_formula("share ~ x", d).fit(disp=0)
    assert list(dp.tidy_estimates(beta)["term"]) == ["Intercept", "x"]
    ordered = OrderedModel.from_formula("level ~ x", d, distr="logit").fit(
        method="bfgs", disp=0)
    assert list(dp.tidy_estimates(ordered)["term"]) == ["x"]


def test_a_multinomial_result_is_refused_by_the_prediction_plots():
    d = pd.DataFrame({"x": range(9), "y": [1, 2, 1, 0, 1, 2, 0, 1, 1]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mnlogit("y ~ x", d).fit(disp=0)
    with pytest.raises(TypeError, match="need an OLS or GLM result, not one of MNLogit"):
        dp.effects_plot(fit, "x")
