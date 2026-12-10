"""Compute joint exceedance probabilities and copula fit scores."""
import re

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm, t as student_t
from statsmodels.distributions.copula.api import ClaytonCopula, FrankCopula, GumbelCopula

from copula_models import SINGLE

def joint_upper_probability(family, parameters, u, v):
    """Calculate P(U > u, V > v) for a fitted copula."""
    params = {
        name: float(value)
        for name, value in re.findall(r"(\w+)=([-+\d.eE]+)", parameters)
    }

    if family == "Independence":
        return (1 - u) * (1 - v)

    if family == "Gaussian–Gumbel":
        weight = params["gumbel_weight"]
        gaussian = joint_upper_probability("Gaussian", f'rho={params["rho"]}', u, v)
        gumbel = joint_upper_probability("Gumbel", f'theta={params["theta"]}', u, v)
        return (1 - weight) * gaussian + weight * gumbel

    if family == "Gaussian":
        rho = params["rho"]
        x, y = norm.ppf([u, v])
        scale = np.sqrt(1 - rho**2)

        probability, _ = quad(
            lambda z: norm.pdf(z) * norm.sf((y - rho * z) / scale),
            x, np.inf,
        )
        return probability

    if family == "Student-t":
        rho, df = params["rho"], params["df"]
        x, y = student_t.ppf([u, v], df)

        def integrand(z):
            scale = np.sqrt((df + z**2) * (1 - rho**2) / (df + 1))
            return student_t.pdf(z, df) * student_t.sf(
                (y - rho * z) / scale, df + 1
            )

        probability, _ = quad(integrand, x, np.inf)
        return probability

    theta = params["theta"]

    if family == "Survival Clayton":
        return float(ClaytonCopula(theta=theta).cdf([[1 - u, 1 - v]])[0])

    if family == "Frank" and theta < 0:
        # The earlier fitter represents negative Frank by reflecting V.
        cdf = u - FrankCopula(theta=-theta).cdf([[u, 1 - v]])[0]
    else:
        copula_class = {
            "Clayton": ClaytonCopula,
            "Frank": FrankCopula,
            "Gumbel": GumbelCopula,
        }[family]
        cdf = copula_class(theta=theta).cdf([[u, v]])[0]

    return float(np.clip(1 - u - v + cdf, 0, min(1 - u, 1 - v)))


def tail_probability(family, params, q):
    if family == "Frank" and abs(params[0]) < 1e-7:
        return 1 - q
    names = SINGLE[family][0]
    text = ", ".join(f"{name}={value:.15g}" for name, value in zip(names, params))
    return joint_upper_probability(family, text, q, q) / (1 - q)

def conditional_water_probability(family, params, u, v):
    """Evaluate P(V > v | U = u) for the fitted copula."""
    if family == "Independence" or (family == "Frank" and abs(params[0]) < 1e-7):
        return 1 - v
    if family == "Gaussian":
        rho = params[0]
        return norm.sf((norm.ppf(v) - rho * norm.ppf(u)) / np.sqrt(1 - rho**2))
    if family == "Student-t":
        rho, df = params
        x = student_t.ppf(u, df)
        scale = np.sqrt((df + x**2) * (1 - rho**2) / (df + 1))
        return student_t.sf((student_t.ppf(v, df) - rho * x) / scale, df + 1)

    theta = params[0]
    if family == "Frank" and theta < 0:
        return 1 - conditional_water_probability(family, [-theta], u, 1 - v)
    if family == "Survival Clayton":
        return 1 - conditional_water_probability("Clayton", params, 1 - u, 1 - v)
    copula = {"Clayton": ClaytonCopula, "Gumbel": GumbelCopula, "Frank": FrankCopula}
    model = copula[family](theta=theta)
    step = np.minimum(1e-5, np.minimum(u, 1 - u) / 2)
    upper = model.cdf(np.column_stack((u + step, v)))
    lower = model.cdf(np.column_stack((u - step, v)))
    return np.clip(1 - (upper - lower) / (2 * step), 0, 1)

def model_row(category, family, params, names, loss, test_logpdf, test_uv, predict, bounded, tail_cases=None,
              *, quantiles=(0.90, 0.95)):
    result = {
        "Class": category,
        "Family": family,
        "Parameters": "; ".join(f"{name}={p:.5g}" for name, p in zip(names, params)),
        "ParameterCount": len(params),
        "TrainPseudoAIC": 2 * (len(params) + loss),
        "TestMeanLogPL": test_logpdf.mean(),
        "ParameterAtBound": bounded,
    }
    for q in quantiles:
        if tail_cases is None:
            high_rain = test_uv[:, 0] > q
            outcome = test_uv[high_rain, 1] > q
            prediction = np.broadcast_to(predict(q, None), (len(test_uv),))[high_rain]
        else:
            v_cut, outcome = tail_cases[q]
            prediction = predict(q, v_cut)
        label = f"P{q*100:.0f}"
        result[f"{label}RainExceedances"] = len(outcome)
        result[f"{label}JointExceedances"] = int(outcome.sum())
        result[f"{label}Observed"] = outcome.mean() if len(outcome) else np.nan
        result[f"{label}Predicted"] = prediction.mean() if len(outcome) else np.nan
        result[f"{label}Brier"] = np.mean((prediction - outcome)**2) if len(outcome) else np.nan
    return result


def pseudo_bic(mean_log_likelihood, parameter_count, sample_size):
    return np.log(sample_size) * parameter_count - 2 * sample_size * mean_log_likelihood
