"""Copula specifications, log densities, and bounded optimization."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from statsmodels.distributions.copula.api import ClaytonCopula, GumbelCopula, StudentTCopula

def frank_log_density(points, theta):
    """Evaluate Frank log density, including the independence limit."""
    u, v = np.asarray(points).T
    v = np.where(theta < 0, 1 - v, v)
    strength = np.maximum(np.abs(theta), 1e-7)
    denominator = (
        np.exp(-strength * u) * -np.expm1(-strength * v)
        + np.exp(-strength * v) * -np.expm1(-strength * (1 - v))
    )
    return (
        np.log(strength) + np.log(-np.expm1(-strength))
        - strength * (u + v) - 2 * np.log(denominator)
    )

def conditional_copula_log_density(model, params, points, z):
    if model == "Frank":
        return frank_log_density(points, params[0])
    if model == "Duration-varying Frank":
        theta = 25 * np.tanh(params[0] + params[1] * z)
        return frank_log_density(points, theta)

    if model == "Gaussian":
        rho = params[0]
    else:
        theta, rho, intercept, *slopes = params
        logit = intercept + (slopes[0] * z if slopes else 0)
    normal_scores = norm.ppf(points)
    x, y = normal_scores.T
    gaussian = (
        -0.5 * np.log1p(-rho**2)
        + (2 * rho * x * y - rho**2 * (x**2 + y**2)) / (2 * (1 - rho**2))
    )
    if model == "Gaussian":
        return gaussian
    return np.logaddexp(
        frank_log_density(points, theta) - np.logaddexp(0, logit),
        gaussian - np.logaddexp(0, -logit),
    )


SINGLE = {
    "Independence": ((), (), [()]),
    "Gaussian": (("rho",), ((-0.99, 0.99),), [(0.25,)]),
    "Student-t": (("rho", "df"), ((-0.99, 0.99), (1.05, 100)), [(0.25, 3), (0.25, 15)]),
    "Frank": (("theta",), ((-25, 25),), [(3,), (-3,)]),
    "Clayton": (("theta",), ((0.0001, 25),), [(0.5,)]),
    "Survival Clayton": (("theta",), ((0.0001, 25),), [(0.5,)]),
    "Gumbel": (("theta",), ((1.0001, 25),), [(1.2,)]),
}

def single_density(family, params, uv):
    if family == "Independence":
        return np.zeros(len(uv))
    if family == "Gaussian":
        return conditional_copula_log_density("Gaussian", params, uv, None)
    if family == "Frank":
        return frank_log_density(uv, params[0])
    if family == "Student-t":
        return StudentTCopula(corr=params[0], df=params[1]).logpdf(uv)
    if family == "Gumbel":
        return GumbelCopula(theta=params[0]).logpdf(uv)
    points = 1 - uv if family == "Survival Clayton" else uv
    return ClaytonCopula(theta=params[0]).logpdf(points)

def optimize(density, starts, bounds, *, reference=None):
    def objective(params):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            value = -float(np.sum(density(params)))
        return value if np.isfinite(value) else 1e100

    fits = [minimize(objective, start, bounds=bounds, method="L-BFGS-B") for start in starts]
    valid = [fit for fit in fits if fit.success and fit.fun < 1e100]
    if not valid:
        raise RuntimeError("No candidate fit converged.")
    best = min(valid, key=lambda fit: fit.fun)
    if reference is not None:
        reference_loss = objective(reference)
        if reference_loss < best.fun:
            return np.asarray(reference), reference_loss
    return best.x, best.fun

def logit_weight(params, z):
    return params[0] + np.sum(z * params[1:], axis=1)

def mixture_density(components, params, uv, z):
    first_end = len(SINGLE[components[0]][0])
    second_end = first_end + len(SINGLE[components[1]][0])
    first = single_density(components[0], params[:first_end], uv)
    second = single_density(components[1], params[first_end:second_end], uv)
    logit = logit_weight(params[second_end:], z)
    return np.logaddexp(
        first - np.logaddexp(0, logit), second - np.logaddexp(0, -logit)
    )

def at_bound(params, bounds):
    return any(np.isclose(p, lo, atol=1e-5) or np.isclose(p, hi, atol=1e-5)
               for p, (lo, hi) in zip(params, bounds))


def family_bounds(family, *, wide_bounds=True):
    bounds = SINGLE[family][1]
    if wide_bounds and family in ("Frank", "Clayton", "Survival Clayton", "Gumbel"):
        return ((-50 if family == "Frank" else bounds[0][0], 50),)
    return bounds


def fitted_parameters(category, family, names, params, loss, bounds, weight_columns=()):
    """Serialize full-precision parameters for the next analysis step."""
    return {
        "Class": category,
        "Family": family,
        "Names": list(names),
        "Parameters": [float(value) for value in params],
        "Loss": float(loss),
        "AtBound": at_bound(params, bounds),
        "WeightColumns": list(weight_columns),
    }
