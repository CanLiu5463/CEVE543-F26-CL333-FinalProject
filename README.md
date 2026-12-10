# Reproduce the four-site coastal copula analysis

Run the commands below from the project root with the project's Python
environment. The figure scripts use Times New Roman. Data tables are saved
under `data/`, and figures are saved under `figures/`. In an editor, select
`.venv/bin/python` as the interpreter to use the same package versions.

```bash
.venv/bin/python -m pip install -r coastal_study/requirements.txt
```

## Run one step at a time

```bash
.venv/bin/python coastal_study/download_data.py --cached-only
.venv/bin/python coastal_study/extract_events.py
.venv/bin/python coastal_study/plot_rain_event_dry_gap_sensitivity.py
.venv/bin/python coastal_study/plot_annual_rain_event_statistics.py
.venv/bin/python coastal_study/fit_single_copulas.py
.venv/bin/python coastal_study/fit_fixed_mixtures.py
.venv/bin/python coastal_study/fit_conditional_mixtures.py
.venv/bin/python coastal_study/compare_model_scores.py
.venv/bin/python coastal_study/plot_mixture_copula_heatmaps.py
.venv/bin/python coastal_study/plot_single_copula_fit_metrics.py --global-margins --horizontal-lines
```

Remove `--cached-only` to download source files. Keep the cached study files
for exact reproduction because providers may revise the historical records.

| File | What it calculates |
|---|---|
| `download_data.py` | Hourly rain and water levels, RONI, and TC and ETC tracks |
| `extract_events.py` | Complete 12-hour-gap rainfall events, total rain, and maximum water level |
| `match_weather.py` | RONI and cyclone labels for each event |
| `plot_rain_event_dry_gap_sensitivity.py` | Annual statistics and a figure for 3, 6, 12, 24, and 72 dry hours |
| `plot_annual_rain_event_statistics.py` | The 12-hour event counts and annual mean rainfall per event |
| `fit_single_copulas.py` | Parameters for the seven single copulas |
| `fit_fixed_mixtures.py` | Parameters and intercepts for the 21 fixed mixtures, initialized from the single fits |
| `fit_conditional_mixtures.py` | Parameters and climate coefficients for the 21 conditional mixtures, initialized from the single and fixed fits |
| `compare_model_scores.py` | Pseudo-AIC, pseudo-BIC, and P90/P95 Brier scores for the three classes |
| `plot_mixture_copula_heatmaps.py` | Fixed and conditional score heatmaps |
| `plot_single_copula_fit_metrics.py` | The single-copula score figure |

The fitting steps save full-precision estimates to `study_parameters_*.json`
under each site's `rmc_bestfit/through_2025/` directory. The comparison step
reads these files and writes the report CSVs. `model_inputs.py` prepares the
site-wide empirical midranks and the standardized RONI and cyclone indicators.
`copula_models.py` contains the densities and optimizer, and
`copula_metrics.py` contains the scoring formulas. Use
`compare_model_scores.py --p90-only` to skip P95.

The latest report uses all paired events through 2025, a 1,000 km cyclone
radius, a 3-hour buffer on each side of the rainfall event, and wide parameter
bounds. The local-margin estimates are used only as an additional set of
optimizer starts. The report fits and scores all use global empirical ranks.

To run the same steps in order with sites fitted in parallel:

```bash
.venv/bin/python coastal_study/run_coastal_study.py all --offline
```

The older exploratory entry points are `copula.py` and `copula_seattle.py`.
Use the step files above for the report analysis.
