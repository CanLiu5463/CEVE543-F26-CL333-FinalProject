# Event-based copula analysis between rainfall and water level

Run the commands below from the project root with the project's Python
environment. 

```bash
.venv/bin/python -m pip install -r coastal_study/requirements.txt
```

## Run one step at a time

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


