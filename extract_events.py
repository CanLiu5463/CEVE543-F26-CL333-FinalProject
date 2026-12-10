"""Identify rainfall events, pair water levels, and attach climate records."""
import numpy as np
import pandas as pd

from match_weather import events_with_weather
from download_data import BASIN_FILES, DATA, STUDY_SITES, site_directory, site_metadata

DEFAULT_END_YEAR = 2024

def hourly_observations(directory, prefix, kind, date_column, value_column):
    files = sorted(directory.glob(f"{prefix}_{kind}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No {kind} CSVs in {directory}.")
    chunks = []
    for path in files:
        frame = pd.read_csv(
            path, usecols=lambda name: name.strip() in (date_column, value_column), dtype=str
        )
        frame.columns = frame.columns.str.strip()
        values = frame[value_column]
        if kind == "precip":
            values = values.replace("T", "0")
        values = pd.to_numeric(values, errors="coerce")
        times = pd.to_datetime(frame[date_column], errors="coerce").dt.floor("h")
        valid = times.notna() & np.isfinite(values)
        if kind == "precip":
            valid &= values >= 0
        chunks.append(pd.Series(values[valid].to_numpy(), index=times[valid]))
    # Use the same hourly rule as the Seattle event export.
    return pd.concat(chunks).groupby(level=0).max()

def complete_rain_events(rain, dry_gap=12):
    dry_hours = 0
    start = None
    complete_start = False
    for i, amount in enumerate(rain):
        if not np.isfinite(amount):
            dry_hours = 0
            start = None
        elif amount > 0:
            if start is None:
                start = i
                complete_start = dry_hours >= dry_gap
            last_wet = i
            dry_hours = 0
        else:
            dry_hours += 1
            if start is not None and dry_hours >= dry_gap:
                if complete_start:
                    yield start, last_wet
                start = None

def city_water_levels(city, directory):
    water = hourly_observations(directory, city.lower(), "water_level", "Date Time", "Water Level")
    if city == "SanFrancisco":
        # NOAA reports sediment interference during January–July 2024.
        water = water.loc[(water.index < "2024-01-01") | (water.index >= "2024-08-01")]
    return water

def export_city_events(city, directory, offset, *, end_year=DEFAULT_END_YEAR):
    prefix = city.lower()
    rain_prefix = "seatac" if city == "Seattle" else prefix
    hours = pd.date_range("1960-01-01", f"{end_year + 1}-01-01", freq="h", inclusive="left")
    rain = hourly_observations(directory, rain_prefix, "precip", "DATE", "HourlyPrecipitation")
    water = city_water_levels(city, directory)
    rain = rain.reindex(hours).to_numpy(dtype=float)
    utc_hours = hours + pd.Timedelta(hours=offset)
    water = water.reindex(utc_hours).to_numpy(dtype=float)
    output = directory / "rmc_bestfit"
    if end_year != DEFAULT_END_YEAR:
        output = output / f"through_{end_year}"
    output.mkdir(parents=True, exist_ok=True)

    events, peak_pairs, total_pairs = [], [], []
    complete_count = 0
    for start, end in complete_rain_events(rain):
        complete_count += 1
        event_start = utc_hours[start]
        wet_window = rain[start:end + 1]
        peak_index = int(np.argmax(wet_window))
        peak_rain = wet_window[peak_index]
        water_at_peak = water[start + peak_index]
        if np.isfinite(water_at_peak):
            peak_pairs.append((event_start, peak_rain, water_at_peak))

        water_window = water[start:end + 1]
        if np.isfinite(water_window).all():
            peak_water = water_window.max()
            events.append((event_start, len(wet_window), peak_rain, peak_water))
            total_pairs.append((event_start, wet_window.sum(), peak_water))

    event_path = output / f"{prefix}_conditional_events.csv"
    pd.DataFrame(events, columns=["EventStartUTC", "DurationHours", "PeakRainMM", "MaxWaterM"]).to_csv(
        event_path, index=False, date_format="%Y-%m-%dT%H:%M:%S"
    )
    for suffix, pairs in (
        ("peak_rain_same_hour_water", peak_pairs),
        ("total_rain_max_water", total_pairs),
    ):
        pd.DataFrame(pairs, columns=["EventStartUTC", "X", "Y"]).to_csv(
            output / f"{prefix}_{suffix}.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S"
        )
    print(
        f"{city}: {np.isfinite(rain).mean():.1%} precipitation coverage, "
        f"{np.isfinite(water).mean():.1%} water coverage; "
        f"{len(events):,}/{complete_count:,} complete rain events paired.",
        flush=True,
    )
    return event_path


END_YEAR = 2025

SITE_LABELS = {
    "Seattle": "Seattle", "SanFrancisco": "San Francisco",
    "Pensacola": "Pensacola", "NewYork": "New York",
}

def extract_events():
    all_sites = []
    for city in STUDY_SITES:
        _, _, lat, lon, offset, basin = site_metadata(city)
        directory = site_directory(city)
        prefix = city.lower()
        path = export_city_events(city, directory, offset, end_year=END_YEAR)
        weather = events_with_weather(
            path, directory, station_lat=lat, station_lon=lon,
            utc_offset=offset, basin_file=BASIN_FILES[basin],
        )
        weather.to_csv(path.with_name(f"{prefix}_events_weather.csv"), index=False)

        pairs = pd.read_csv(path.with_name(f"{prefix}_total_rain_max_water.csv"))
        pairs["EventStartUTC"] = pd.to_datetime(pairs["EventStartUTC"], format="mixed", utc=True)
        paired = weather.merge(pairs, on="EventStartUTC", validate="one_to_one")
        if len(paired) != len(weather) or not np.allclose(paired["MaxWaterM"], paired["Y"],
                                                         atol=1e-9, rtol=0):
            raise ValueError(f"{city}: rainfall and water-level pairs do not align.")
        paired = paired.rename(columns={"X": "TotalRainMM"})
        paired.insert(0, "Site", SITE_LABELS[city])
        paired["TCMatched"] = paired["CycloneType"].isin(["TC", "Both"]).astype(int)
        paired["ETCMatched"] = paired["CycloneType"].isin(["ETC", "Both"]).astype(int)
        all_sites.append(paired[[
            "Site", "EventStartUTC", "TotalRainMM", "MaxWaterM", "RONI",
            "TCMatched", "ETCMatched", "CycloneType",
        ]])
    pd.concat(all_sites, ignore_index=True).to_csv(
        DATA / "seattle_sanfrancisco_pensacola_newyork_event_climate_pairs_through_2025.csv",
        index=False,
    )


if __name__ == "__main__":
    extract_events()
