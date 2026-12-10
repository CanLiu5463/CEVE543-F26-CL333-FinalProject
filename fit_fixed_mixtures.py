"""Step 5: Estimate 21 fixed-weight mixtures using the single fits as starts."""
import numpy as np

from copula_models import SINGLE, family_bounds, fitted_parameters, mixture_density, optimize
from model_inputs import COMPONENT_PAIRS, load_fits, load_reference_starts, load_site_events, prepare_inputs, run_sites, save_fits


def fit_mixture(components, uv, z, columns, singles, *, wide_bounds, reference, fixed_start=None):
    first, second = components
    bounds = [*family_bounds(first, wide_bounds=wide_bounds),
              *family_bounds(second, wide_bounds=wide_bounds), (-12, 12)]
    slope_limit = 16 if wide_bounds else 8
    bounds.extend([(-slope_limit, slope_limit)] * len(columns))
    initial = [*singles[first], *singles[second]]
    starts = [[*initial, intercept, *np.zeros(len(columns))] for intercept in (-3, 0, 3)]
    if fixed_start is not None and columns:
        starts.append([*fixed_start, *np.zeros(len(columns))])
    if reference is not None:
        starts.append(reference)
    params, loss = optimize(
        lambda p: mixture_density(components, p, uv, z), starts, bounds, reference=reference,
    )
    names = [f"{family}_{name}" for family in components for name in SINGLE[family][0]]
    names.extend([f"{second}_weight_intercept", *columns])
    return params, loss, names, bounds


def fit_fixed_models(uv, single_fits, *, wide_bounds=True, references=None):
    references = references or {}
    singles = {row["Family"]: row["Parameters"] for row in single_fits}
    z = np.empty((len(uv), 0))
    fits = []
    for components in COMPONENT_PAIRS:
        family = "–".join(components)
        params, loss, names, bounds = fit_mixture(
            components, uv, z, [], singles, wide_bounds=wide_bounds,
            reference=references.get(family),
        )
        fits.append(fitted_parameters("Fixed mixture", family, names, params, loss, bounds))
    return fits


def fit_site(city):
    singles = load_fits(city, "single")
    uv, _ = prepare_inputs(load_site_events(city))
    fits = fit_fixed_models(uv, singles, references=load_reference_starts(city, "Fixed mixture"))
    save_fits(city, "fixed", fits)
    print(f"{city}: fitted {len(fits)} fixed-weight mixtures.", flush=True)


if __name__ == "__main__":
    run_sites(fit_site, __doc__)
