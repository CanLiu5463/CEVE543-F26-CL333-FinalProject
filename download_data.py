"""Download the hourly observations and climate archives for the coastal study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import is_zipfile
import shutil
import time

DATA = Path(__file__).resolve().parents[1] / "data"
CITIES = {
    "NewYork": ("USW00014732", "8518750", 40.700, -74.015, 5, "NA"),
    "SanDiego": ("USW00023188", "9410170", 32.716, -117.177, 8, "EP"),
    "SanFrancisco": ("USW00023234", "9414290", 37.806, -122.466, 8, "EP"),
    "Charleston": ("USW00013880", "8665530", 32.782, -79.925, 5, "NA"),
    "Pensacola": ("USW00013899", "8729840", 30.403, -87.212, 6, "NA"),
    "Norfolk": ("USW00013737", "8638610", 36.947, -76.330, 5, "NA"),
}


STUDY_SITES = ("Seattle", "SanFrancisco", "Pensacola", "NewYork")
SEATTLE = ("USW00024233", "9447130", 47.60, -122.34, 8, "EP")
RONI_URL = "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/"
IBTRACS_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-"
    "stewardship-ibtracs/v04r01/access/csv"
)
CNECT_URL = (
    "https://canwin-datahub.ad.umanitoba.ca/data/dataset/"
    "4be4d01a-a14b-483f-a1a6-6ead0974fa57/resource"
)
CNECT_RESOURCES = {
    "1960-1969": "d0abcf90-1a9e-4aa4-b533-19e1b5f54c51",
    "1970-1979": "a1928b10-3cc9-41d2-8f59-9bc213373468",
    "1980-1989": "6240a835-2ea4-470a-9cc7-7d2ff8276bcb",
    "1990-1999": "83f7269e-c4f5-4690-bd50-71e4d0476890",
    "2000-2009": "8d5d2c9e-196b-4dbe-ac87-6a6cebcf0ae2",
    "2010-2019": "70bf8f2c-83da-4c88-bfbc-fe0a17a73796",
    "2020": "ced01a53-f2ca-48fd-809c-cd99b83b7431",
    "2021": "9b63b1ad-f5f1-4b4a-8ca0a913a6b1",
    "2022": "e9ef2608-e3f1-4b4a-8ca0a913a6b1",
    "2023": "8bc6e96f-b50c-4fef-906c-16fc1ca98522",
    "2024": "a5befcfe-1b51-48a4-ae05-159b8db5ef2c",
    "2025": "fdfbc60e-ea0b-4d2c-81f2-f21b8a5a5660",
}
BASIN_FILES = {"EP": "ibtracs_east_pacific.csv", "NA": "ibtracs_north_atlantic.csv"}


def site_metadata(city):
    return SEATTLE if city == "Seattle" else CITIES[city]


def site_directory(city):
    return DATA / ("seattle" if city == "Seattle" else city)


def valid_download(path, marker):
    if not path.is_file():
        return False
    if marker == b"ZIP":
        return is_zipfile(path)
    with path.open("rb") as handle:
        if marker == b"RONI":
            content = handle.read()
            return b"Relative Oceanic" in content and b"<th" in content.lower()
        return marker in handle.readline()


def download(job):
    url, path, marker = job
    if valid_download(path, marker):
        return None
    for attempt in range(3):
        temporary = None
        try:
            with urlopen(url, timeout=60) as response:
                with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                    temporary = Path(handle.name)
                    shutil.copyfileobj(response, handle)
            if not valid_download(temporary, marker):
                return f"{path.name}: unexpected response from {url}"
            temporary.replace(path)
            return None
        except (OSError, HTTPError) as err:
            if isinstance(err, HTTPError) and err.code == 404:
                return f"{path.name}: HTTP 404"
            if attempt == 2:
                return f"{path.name}: {err}"
            time.sleep(attempt + 1)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def download_study_data(cities=STUDY_SITES, *, end_year=2025, cached_only=False):
    DATA.mkdir(parents=True, exist_ok=True)
    climate_dir = site_directory("Seattle")
    climate_dir.mkdir(exist_ok=True)
    atlantic_dir = site_directory("NewYork")
    atlantic_dir.mkdir(exist_ok=True)
    climate_jobs = [(RONI_URL, climate_dir / "enso_roni.html", b"RONI")]
    archives = []
    for span, resource in CNECT_RESOURCES.items():
        if int(span.split("-")[0]) <= end_year:
            archive = climate_dir / f"cnect-nh-era5-{span}.zip"
            climate_jobs.append((f"{CNECT_URL}/{resource}/download/{archive.name}", archive, b"ZIP"))
            archives.append(archive)
    basins = {site_metadata(city)[-1] for city in cities}
    basin_paths = {"EP": climate_dir / BASIN_FILES["EP"], "NA": atlantic_dir / BASIN_FILES["NA"]}
    for basin in sorted(basins):
        climate_jobs.append((f"{IBTRACS_URL}/ibtracs.{basin}.list.v04r01.csv",
                             basin_paths[basin], b"SID,SEASON"))

    hourly_jobs = []
    for city in cities:
        rain, gauge, _, _, _, _ = site_metadata(city)
        directory = site_directory(city)
        directory.mkdir(exist_ok=True)
        prefix = city.lower()
        rain_prefix = "seatac" if city == "Seattle" else prefix
        for year in range(1960, end_year + 1):
            hourly_jobs.extend([
                (f"https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/{year}/LCD_{rain}_{year}.csv",
                 directory / f"{rain_prefix}_precip_{year}.csv", b"HourlyPrecipitation"),
                (f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date={year}0101"
                 f"&end_date={year}1231&station={gauge}&product=hourly_height"
                 "&datum=MSL&time_zone=gmt&units=metric&format=csv",
                 directory / f"{prefix}_water_level_{year}.csv", b"Water Level"),
            ])

    jobs = climate_jobs + hourly_jobs
    failures = []
    if cached_only:
        failures = [f"{path}: missing or invalid cache" for _, path, marker in jobs
                    if not valid_download(path, marker)]
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, error in enumerate(pool.map(download, jobs), start=1):
                if error:
                    print(error, flush=True)
                    failures.append(error)
                if i % 50 == 0:
                    print(f"{i}/{len(jobs)} files checked", flush=True)
    if failures:
        raise RuntimeError("Data files could not be prepared:\n" + "\n".join(failures))

    for city in cities:
        directory = site_directory(city)
        basin = site_metadata(city)[-1]
        for source in [*archives, climate_dir / "enso_roni.html", basin_paths[basin]]:
            target = directory / source.name
            if target != source and not target.exists() and not target.is_symlink():
                target.symlink_to(Path("..") / source.parent.name / source.name)
            if not target.is_file():
                raise FileNotFoundError(f"Could not locate shared climate file: {target}")
    print(f"Verified {len(jobs)} source files for {len(cities)} sites.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cities", nargs="*", metavar="CITY")
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--cached-only", action="store_true",
                        help="Check existing files without contacting data providers.")
    args = parser.parse_args()
    cities = args.cities or STUDY_SITES
    if not 1960 <= args.end_year <= 2025:
        parser.error("--end-year must be between 1960 and 2025 for this archive.")
    for city in cities:
        if city != "Seattle" and city not in CITIES:
            parser.error(f"Unknown city {city!r}.")
    download_study_data(cities, end_year=args.end_year, cached_only=args.cached_only)


if __name__ == "__main__":
    main()
