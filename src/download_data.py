"""Step 1a: download raw fire detections (NASA FIRMS) and daily weather (Open-Meteo).

Run from the repo root:  .venv\\Scripts\\python src\\download_data.py
Files that already exist are skipped, so it is safe to rerun.
"""
import json
import time

import requests

from config import DAILY_WEATHER, RAW_DIR, YEARS
from grid import cell_centers

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_United_States.csv"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"


def download_firms(year):
    out = RAW_DIR / f"firms_modis_{year}_us.csv"
    if out.exists():
        print(f"skip {out.name} (already downloaded)")
        return out
    resp = requests.get(FIRMS_URL.format(year=year), timeout=300)
    resp.raise_for_status()
    out.write_bytes(resp.content)
    print(f"saved {out.name}: {len(resp.content) / 1e6:.1f} MB")
    return out


def download_weather(year):
    out = RAW_DIR / f"weather_{year}.json"
    if out.exists():
        print(f"skip {out.name} (already downloaded)")
        return out
    centers = cell_centers()
    params = {
        # One request covers every cell: Open-Meteo accepts comma separated coordinates.
        "latitude": ",".join(f"{lat:.2f}" for _, lat, _ in centers),
        "longitude": ",".join(f"{lon:.2f}" for _, _, lon in centers),
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "daily": ",".join(DAILY_WEATHER),
        "timezone": "America/Los_Angeles",
    }
    resp = requests.get(WEATHER_URL, params=params, timeout=300)
    resp.raise_for_status()
    payload = resp.json()
    # Store the cell id next to each location, so we never depend on list order later.
    for (cid, _, _), loc in zip(centers, payload):
        loc["cell_id"] = cid
    out.write_text(json.dumps(payload))
    print(f"saved {out.name}: {len(payload)} cells")
    time.sleep(2)  # be polite to a free API
    return out


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        download_firms(y)
        download_weather(y)
