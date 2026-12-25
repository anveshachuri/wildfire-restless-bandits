"""Step 1b: turn raw downloads into one clean table with a row per (cell, day).

Output: data/processed/cells_daily.csv with one row per (cell, fire season day):
    cell_id, date, year, n_detections, frp_sum, fire, <weather columns>

Run from the repo root:  .venv\\Scripts\\python src\\build_dataset.py
"""
import json

import pandas as pd

from config import (DAILY_WEATHER, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN,
                    MIN_CONFIDENCE, MIN_DETECTIONS, PROCESSED_DIR, RAW_DIR,
                    SEASON_MONTHS, YEARS)
from grid import cell_id


def load_fires():
    frames = []
    for y in YEARS:
        df = pd.read_csv(RAW_DIR / f"firms_modis_{y}_us.csv",
                         usecols=["latitude", "longitude", "acq_date", "confidence", "frp", "type"])
        in_box = df.latitude.between(LAT_MIN, LAT_MAX, inclusive="left") & \
                 df.longitude.between(LON_MIN, LON_MAX, inclusive="left")
        # type 0 = presumed vegetation fire (drops volcanoes, factories, offshore flares).
        keep = in_box & (df.confidence >= MIN_CONFIDENCE) & (df.type == 0)
        frames.append(df[keep])
    fires = pd.concat(frames, ignore_index=True)
    fires["cell_id"] = cell_id(fires.latitude, fires.longitude)
    fires["date"] = pd.to_datetime(fires.acq_date)
    daily = (fires.groupby(["cell_id", "date"])
                  .agg(n_detections=("frp", "size"), frp_sum=("frp", "sum"))
                  .reset_index())
    print(f"fire detections kept: {len(fires):,} -> {len(daily):,} cell-days with fire")
    return daily


def load_weather():
    rows = []
    for y in YEARS:
        for loc in json.loads((RAW_DIR / f"weather_{y}.json").read_text()):
            d = pd.DataFrame(loc["daily"])
            d["cell_id"] = loc["cell_id"]
            rows.append(d)
    w = pd.concat(rows, ignore_index=True).rename(columns={"time": "date"})
    w["date"] = pd.to_datetime(w.date)
    return w


def main():
    weather = load_weather()
    fires = load_fires()
    # Left join on weather: every cell has a weather row every day, and fire columns
    # are missing on days with no fire, which we fill with 0.
    df = weather.merge(fires, on=["cell_id", "date"], how="left")
    df[["n_detections", "frp_sum"]] = df[["n_detections", "frp_sum"]].fillna(0)

    # Keep fire season only, and call it a wildfire day only with enough hotspots.
    df = df[df.date.dt.month.isin(SEASON_MONTHS)].copy()
    df["year"] = df.date.dt.year
    df["fire"] = (df.n_detections >= MIN_DETECTIONS).astype(int)

    # Cells that never burned in five years (mostly ocean) carry no signal: drop them.
    burned = df.groupby("cell_id").fire.sum()
    active = burned[burned > 0].index
    print(f"cells with at least one fire day: {len(active)} of {df.cell_id.nunique()}")
    df = df[df.cell_id.isin(active)]

    df = df[["cell_id", "date", "year", "n_detections", "frp_sum", "fire"] + DAILY_WEATHER]
    df = df.sort_values(["cell_id", "date"]).reset_index(drop=True)
    print(f"missing weather values: {int(df[DAILY_WEATHER].isna().sum().sum())}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "cells_daily.csv"
    df.to_csv(out, index=False)
    print(f"saved {out.name}: {len(df):,} rows, overall fire-day rate {df.fire.mean():.3%}")
    print("\nfire-day rate per cell (top 8):")
    print(df.groupby("cell_id").fire.mean().sort_values(ascending=False).head(8).round(4).to_string())


if __name__ == "__main__":
    main()
