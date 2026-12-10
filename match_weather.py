"""Match monthly RONI and nearby cyclone tracks to each event."""
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

def monthly_roni(path):
    """Read the CPC three-month index by its center month (DJF = January)."""
    values = {}
    html = path.read_text(encoding="utf-8")
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, flags=re.I | re.S):
        header = re.search(r"<th\b[^>]*>\s*<p>\s*(\d{4})\s*</p>", row, flags=re.I)
        if not header:
            continue
        year = int(header[1])
        cells = re.findall(r"<td\b[^>]*>(.*?)</td>", row, flags=re.I | re.S)
        for month, cell in enumerate(cells[:12], start=1):
            number = re.sub(r"<[^>]+>", "", cell).strip()
            if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", number):
                values[year, month] = float(number)
    if not values:
        raise ValueError(f"No monthly RONI values found in {path}.")
    return values

def near_station(lat, lon, station_lat, station_lon, radius_km=1000):
    lat_delta = np.radians(lat - station_lat)
    lon_delta = np.radians(lon - station_lon)
    a = (np.sin(lat_delta / 2)**2
         + np.cos(np.radians(station_lat)) * np.cos(np.radians(lat))
         * np.sin(lon_delta / 2)**2)
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1))) <= radius_km

def cyclone_times(raw_dir, station_lat, station_lon, basin_file, *, radius_km=1000):
    """Read close track fixes and identify years with all monthly archives."""
    tropical = pd.read_csv(
        raw_dir / basin_file, usecols=["ISO_TIME", "LAT", "LON"],
        skiprows=[1],
    )
    tropical_near = near_station(
        pd.to_numeric(tropical["LAT"], errors="coerce"),
        pd.to_numeric(tropical["LON"], errors="coerce"),
        station_lat, station_lon, radius_km=radius_km,
    )
    tc_times = pd.to_datetime(
        tropical.loc[tropical_near, "ISO_TIME"], errors="coerce", utc=True
    )

    storm_months = set()
    etc_parts = []
    for archive in sorted(raw_dir.glob("cnect-nh-era5-*.zip")):
        with ZipFile(archive) as source:
            for member in source.namelist():
                month = re.search(r"_(\d{4})(\d{2})\.csv$", member)
                if not month:
                    continue
                storm_months.add((int(month[1]), int(month[2])))
                with source.open(member) as handle:
                    track = pd.read_csv(
                        handle, usecols=["year", "month", "day", "hour", "lat", "lon"]
                    )
                close = near_station(
                    track["lat"], track["lon"], station_lat, station_lon, radius_km=radius_km
                )
                dates = pd.to_datetime(
                    track.loc[close, ["year", "month", "day", "hour"]],
                    errors="coerce", utc=True,
                )
                etc_parts.extend(dates.dropna())

    coverage_years = {
        year for year, _ in storm_months
        if all((year, month) in storm_months for month in range(1, 13))
    }
    return pd.DatetimeIndex(tc_times.dropna()), pd.DatetimeIndex(etc_parts), coverage_years

def events_with_weather(
    path, raw_dir, *, station_lat=47.60, station_lon=-122.34,
    utc_offset=8, basin_file="ibtracs_east_pacific.csv",
):
    events = pd.read_csv(path)
    events["EventStartUTC"] = pd.to_datetime(events["EventStartUTC"], utc=True)
    events = events.sort_values("EventStartUTC").copy()
    roni = monthly_roni(raw_dir / "enso_roni.html")

    # Use the event's local standard calendar month for the ENSO index.
    local_start = events["EventStartUTC"] - pd.Timedelta(hours=utc_offset)
    events["RONI"] = [
        roni.get((date.year, date.month), np.nan) for date in local_start
    ]

    tc_times, etc_times, coverage_years = cyclone_times(
        raw_dir, station_lat, station_lon, basin_file
    )
    first_fix = events["EventStartUTC"] - pd.Timedelta(hours=3)
    last_fix = events["EventStartUTC"] + pd.to_timedelta(
        events["DurationHours"] - 1 + 3, unit="h"
    )
    covered = first_fix.dt.year.isin(coverage_years) & last_fix.dt.year.isin(coverage_years)

    def overlaps(times):
        times = times.unique().sort_values()
        return times.searchsorted(last_fix, side="right") > times.searchsorted(first_fix)

    tc = overlaps(tc_times)
    etc = overlaps(etc_times)
    events["CycloneType"] = np.select(
        [tc & etc, tc, etc], ["Both", "TC", "ETC"], default="Neither"
    )
    usable = covered & events["RONI"].notna()
    print(f"\nWeather covariates: {usable.sum():,}/{len(events):,} events covered")
    print(f"Excluded: {(~covered).sum()} without full ERA5 archive coverage, "
          f"{events['RONI'].isna().sum()} without RONI (counts can overlap).")
    return events.loc[usable].copy()
