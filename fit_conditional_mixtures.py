"""Step 6: Estimate 21 mixtures with RONI- and cyclone-dependent weights."""
from copula_models import fitted_parameters
from fit_fixed_mixtures import fit_mixture
from model_inputs import COMPONENT_PAIRS, load_fits, load_reference_starts, load_site_events, prepare_inputs, run_sites, save_fits


def fit_conditional_models(uv, covariates, single_fits, fixed_fits, *, wide_bounds=True, references=None):
    references = references or {}
    singles = {row["Family"]: row["Parameters"] for row in single_fits}
    fixed = {row["Family"]: row["Parameters"] for row in fixed_fits}
    columns = list(covariates.columns)
    z = covariates.to_numpy()
    fits = []
    for components in COMPONENT_PAIRS:
        family = "–".join(components)
        params, loss, names, bounds = fit_mixture(
            components, uv, z, columns, singles, wide_bounds=wide_bounds,
            reference=references.get(family), fixed_start=fixed[family],
        )
        fits.append(fitted_parameters(
            "Conditional mixture", family, names, params, loss, bounds, columns,
        ))
    return fits


def fit_site(city):
    singles = load_fits(city, "single")
    fixed = load_fits(city, "fixed")
    uv, covariates = prepare_inputs(load_site_events(city))
    fits = fit_conditional_models(
        uv, covariates, singles, fixed, references=load_reference_starts(city, "Conditional mixture"),
    )
    save_fits(city, "conditional", fits)
    print(f"{city}: fitted {len(fits)} conditional mixtures.", flush=True)


if __name__ == "__main__":
    run_sites(fit_site, __doc__)
