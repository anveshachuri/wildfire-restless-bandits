"""Project settings in one place, so every script uses the same region, grid and years."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# Northern California bounding box, in degrees.
LAT_MIN, LAT_MAX = 37.0, 42.0
LON_MIN, LON_MAX = -124.0, -120.0

# Grid cell size in degrees. Each cell becomes one bandit arm.
CELL_DEG = 1.0

YEARS = [2019, 2020, 2021, 2022, 2023]
TRAIN_YEARS = [2019, 2020, 2021, 2022]  # used to fit the model and learn policies
TEST_YEAR = 2023                        # held out: policies are scored on this season

# MODIS gives each fire detection a confidence from 0 to 100.
MIN_CONFIDENCE = 50

# What counts as a "wildfire day" in a cell. Fire season only, and at least this many
# satellite hotspots that day, which filters out small agricultural field burns.
SEASON_MONTHS = [6, 7, 8, 9, 10]
MIN_DETECTIONS = 3

# Fire weather danger is split into this many levels (low, medium, high).
N_DANGER = 3

# Pseudo-counts that pull sparse per-cell estimates toward the all-cell average.
PRIOR_STRENGTH = 10

# Restless bandit settings.
BUDGET_K = 3        # cells that can be monitored per day
DISCOUNT = 0.95     # how much tomorrow matters relative to today
P_SUPPRESS = 0.6    # chance a monitored burning fire is put out before tomorrow
P_PREVENT = 0.4     # chance a monitored cell catches a new ignition before it spreads

# Evaluation.
N_EVAL_RUNS = 200
SEED = 0

# Daily weather variables requested from Open-Meteo.
DAILY_WEATHER = [
    "temperature_2m_max",
    "relative_humidity_2m_min",
    "wind_speed_10m_max",
    "precipitation_sum",
]
