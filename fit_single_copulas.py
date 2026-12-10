"""Step 4: Estimate the seven single-family copulas at each site."""
from copula_models import SINGLE, family_bounds, fitted_parameters, optimize, single_density
from model_inputs import FIT_STEM, event_directory, load_reference_starts, load_site_events, prepare_inputs, run_sites, save_fits


def fit_single_models(uv, *, wide_bounds=True, references=None):
    references = references or {}
    fits = []
    for family, (names, _, initial) in SINGLE.items():
        bounds = family_bounds(family, wide_bounds=wide_bounds)
        reference = references.get(family)
        starts = [*initial, reference] if reference is not None else initial
        if bounds:
            params, loss = optimize(
                lambda p: single_density(family, p, uv), starts, bounds, reference=reference,
            )
        else:
            params, loss = (), 0.0
        fits.append(fitted_parameters("Single", family, names, params, loss, bounds))
    return fits


def prepare_local_starts(city, events):
    """Rebuild the original starting fits only when the cached CSV is absent."""
    if (event_directory(city) / f"{FIT_STEM}.csv").is_file():
        return

    from fit_fixed_mixtures import fit_fixed_models
    from fit_conditional_mixtures import fit_conditional_models

    uv, covariates = prepare_inputs(events, global_margins=False)
    singles = fit_single_models(uv, wide_bounds=False)
    fixed = fit_fixed_models(uv, singles, wide_bounds=False)
    conditional = fit_conditional_models(uv, covariates, singles, fixed, wide_bounds=False)
    save_fits(city, "local_starts", [*singles, *fixed, *conditional])


def fit_site(city):
    events = load_site_events(city)
    prepare_local_starts(city, events)
    uv, _ = prepare_inputs(events)
    fits = fit_single_models(uv, references=load_reference_starts(city, "Single"))
    save_fits(city, "single", fits)
    print(f"{city}: fitted {len(fits)} single copulas.", flush=True)


if __name__ == "__main__":
    run_sites(fit_site, __doc__)
