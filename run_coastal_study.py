"""Run the same standalone study scripts in order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from download_data import STUDY_SITES


SCRIPTS = {
    "download": ("download_data.py",),
    "events": ("extract_events.py",),
    "sensitivity": ("plot_rain_event_dry_gap_sensitivity.py",),
    "statistics": ("plot_annual_rain_event_statistics.py",),
    "fit-single": ("fit_single_copulas.py",),
    "fit-fixed": ("fit_fixed_mixtures.py",),
    "fit-conditional": ("fit_conditional_mixtures.py",),
    "combine-fits": ("compare_model_scores.py",),
    "heatmaps": ("plot_mixture_copula_heatmaps.py",),
}
FIT_STEPS = ("fit-single", "fit-fixed", "fit-conditional", "combine-fits")


def run_script(filename, *arguments):
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    script = Path(__file__).resolve().parent / filename
    subprocess.run([sys.executable, str(script), *arguments], check=True, env=env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "fit", *SCRIPTS), nargs="?", default="all")
    parser.add_argument("--offline", action="store_true", help="Use existing data files.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of sites to fit in parallel.")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive.")

    selected = tuple(SCRIPTS) if args.stage == "all" else (
        FIT_STEPS if args.stage == "fit" else (args.stage,)
    )
    for stage in selected:
        print(f"\nRunning stage: {stage}", flush=True)
        script, = SCRIPTS[stage]
        if stage.startswith("fit-"):
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(lambda city: run_script(script, city), STUDY_SITES))
        elif stage == "download" and args.offline:
            run_script(script, "--cached-only")
        else:
            run_script(script)
            if stage == "heatmaps":
                run_script("plot_single_copula_fit_metrics.py", "--global-margins", "--horizontal-lines")


if __name__ == "__main__":
    main()
