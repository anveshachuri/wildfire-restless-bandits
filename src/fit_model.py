"""Step 2a: fit each cell's (arm's) dynamics from the training years.

Each arm has an observed state (danger, fire):
    danger in {0, 1, 2}: fire weather level (low, medium, high), from daily weather
    fire   in {0, 1}:    whether the cell has a wildfire that day

We estimate, per cell, from 2019 to 2022 (historical data = no extra monitoring, the "passive" action):
    D[i, d, d']       chance tomorrow's danger is d' given today's d   (weather Markov chain)
    p_ignite[i, d']   chance of a new wildfire tomorrow, given no fire today and danger d' tomorrow
    p_persist[i, d']  chance a fire is still burning tomorrow, given fire today and danger d' tomorrow

Output: data/processed/model_params.npz
Run from the repo root:  .venv\\Scripts\\python src\\fit_model.py
"""
import numpy as np
import pandas as pd

from config import N_DANGER, PRIOR_STRENGTH, PROCESSED_DIR, TEST_YEAR, TRAIN_YEARS

SCORE_COLS = ["temperature_2m_max", "relative_humidity_2m_min", "wind_speed_10m_max", "log_precip"]
SIGNS = np.array([+1, -1, +1, -1])  # hot, dry, windy, no rain = more dangerous


def add_danger(df, train_mask):
    """Fire weather score = signed sum of standardized weather, cut into N_DANGER levels.

    Means, standard deviations and cut points come from the training years only, so the
    test year never leaks into the model.
    """
    df = df.copy()
    df["log_precip"] = np.log1p(df.precipitation_sum)
    mu = df.loc[train_mask, SCORE_COLS].mean()
    sd = df.loc[train_mask, SCORE_COLS].std()
    df["score"] = ((df[SCORE_COLS] - mu) / sd).values @ SIGNS
    cuts = np.quantile(df.loc[train_mask, "score"], np.linspace(0, 1, N_DANGER + 1)[1:-1])
    df["danger"] = np.digitize(df.score, cuts)
    return df, cuts


def add_next_day(df):
    """Attach tomorrow's danger and fire to each row (within the same cell and season)."""
    df = df.sort_values(["cell_id", "date"]).copy()
    g = df.groupby(["cell_id", "year"])
    df["danger_next"] = g.danger.shift(-1)
    df["fire_next"] = g.fire.shift(-1)
    return df.dropna(subset=["danger_next", "fire_next"]).astype({"danger_next": int, "fire_next": int})


def shrunk_rate(hits, trials, pooled):
    """Beta prior smoothing: behaves like PRIOR_STRENGTH extra days at the pooled rate."""
    return (hits + PRIOR_STRENGTH * pooled) / (trials + PRIOR_STRENGTH)


def fit(pairs, cells):
    n = len(cells)
    idx = {c: i for i, c in enumerate(cells)}
    D = np.ones((n, N_DANGER, N_DANGER))  # start at 1: Laplace smoothing, no zero probabilities
    for (c, d, d2), cnt in pairs.groupby(["cell_id", "danger", "danger_next"]).size().items():
        D[idx[c], d, d2] += cnt
    D /= D.sum(axis=2, keepdims=True)

    rates = {}
    for name, fire_today in [("p_ignite", 0), ("p_persist", 1)]:
        sub = pairs[pairs.fire == fire_today]
        pooled = sub.groupby("danger_next").fire_next.mean().reindex(range(N_DANGER)).fillna(0).values
        out = np.tile(pooled, (n, 1))
        stats = sub.groupby(["cell_id", "danger_next"]).fire_next.agg(["sum", "count"])
        for (c, d2), row in stats.iterrows():
            out[idx[c], d2] = shrunk_rate(row["sum"], row["count"], pooled[d2])
        rates[name] = out
    return D, rates["p_ignite"], rates["p_persist"]


def main():
    df = pd.read_csv(PROCESSED_DIR / "cells_daily.csv", parse_dates=["date"])
    train_mask = df.year.isin(TRAIN_YEARS)
    df, cuts = add_danger(df, train_mask)
    cells = np.sort(df.cell_id.unique())

    pairs = add_next_day(df[train_mask])
    D, p_ignite, p_persist = fit(pairs, cells)

    # Test year: the real danger sequence each cell saw, replayed later by the simulator.
    test = df[df.year == TEST_YEAR].pivot(index="cell_id", columns="date", values="danger").loc[cells]
    test_fire = df[df.year == TEST_YEAR].pivot(index="cell_id", columns="date", values="fire").loc[cells]

    np.savez(PROCESSED_DIR / "model_params.npz", cells=cells, D=D, p_ignite=p_ignite,
             p_persist=p_persist, cuts=cuts, test_danger=test.values.astype(int),
             test_fire=test_fire.values.astype(int))

    print(f"danger cut points (score): {np.round(cuts, 2)}")
    print("pooled training rates by tomorrow's danger level (low, med, high):")
    for name, fire_today in [("ignite", 0), ("persist", 1)]:
        r = pairs[pairs.fire == fire_today].groupby("danger_next").fire_next.mean()
        print(f"  {name:8s} {np.round(r.values, 3)}")
    print(f"real 2023 wildfire cell-days (no extra monitoring): {int(test_fire.values.sum())}")
    print(f"saved model_params.npz for {len(cells)} cells")


if __name__ == "__main__":
    main()
