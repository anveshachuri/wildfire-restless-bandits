"""Step 4b: compare every policy on the held-out 2023 fire season and save tables and plots.

Policies: no monitoring, random, myopic (greedy), Whittle index (exact, from the fitted model),
and Q-learned Whittle index (learned from simulated experience, never sees probabilities).

Run from the repo root:  .venv\\Scripts\\python src\\evaluate.py      (about 3 minutes)
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BUDGET_K, DISCOUNT, N_EVAL_RUNS, PROCESSED_DIR, RESULTS_DIR, SEED
from policies import IndexPolicy, NoMonitoring, RandomPolicy, myopic_table
from qlearning import learn_indices
from rmab import WildfireRMAB, all_transitions, reward_vector
from whittle import is_indexable, whittle_indices

Q_STEPS = 300_000
LAM_GRID = np.linspace(0, 2.5, 26)

# Default reference palette (light mode), assigned in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def run_season(env, policy, k, env_seed, policy_seed):
    """Total wildfire cell-days in one simulated season."""
    states = env.reset(np.random.default_rng(env_seed))
    rng = np.random.default_rng(policy_seed)
    total, done = 0, False
    while not done:
        states, reward, done = env.step(policy.act(states, k, rng))
        total += -reward
    return total


def evaluate(env, policies, k, n_runs):
    rows = []
    for run in range(n_runs):
        for pol in policies:
            # Same env seed for every policy within a run: common random numbers.
            rows.append({"run": run, "policy": pol.name, "budget": k,
                         "fire_days": run_season(env, pol, k, SEED + run, SEED + 10_000 + run)})
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby("policy").fire_days
    out = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n": g.size()})
    out["ci95"] = 1.96 * out["sd"] / np.sqrt(out["n"])
    return out.sort_values("mean")


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_policies(summary, path):
    order = summary.sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(order))
    ax.barh(y, order["mean"], height=0.55, color=BLUE, xerr=order["ci95"],
            error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
    for yi, (m, c) in enumerate(zip(order["mean"], order["ci95"])):
        ax.text(m + c + 1.5, yi, f"{m:.1f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, order.index, color=INK)
    ax.set_xlabel(f"Wildfire cell-days in the 2023 season (mean of {N_EVAL_RUNS} runs, 95% CI)", color=INK_2)
    ax.set_title(f"Monitoring {BUDGET_K} of 19 cells per day, held-out 2023 weather", color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_budget(sweep, no_monitor_mean, path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    # The three index policies nearly coincide, so each gets its own line style and marker
    # to stay visible on top of the others.
    styles = {"Random": (BLUE, "-", "o"), "Myopic": (ORANGE, "-", "o"),
              "Whittle index": (AQUA, "--", "s"), "Q-learned Whittle": (YELLOW, ":", "^")}
    for name, (color, ls, mk) in styles.items():
        s = sweep[sweep.policy == name].groupby("budget").fire_days.mean()
        ax.plot(s.index, s.values, color=color, linewidth=2, linestyle=ls, marker=mk,
                markersize=6, label=name)
    ax.axhline(no_monitor_mean, color=INK_2, linewidth=1, linestyle="--")
    ax.text(sweep.budget.min(), no_monitor_mean + 4, "No monitoring", va="bottom", color=INK_2, fontsize=9)
    ax.text(sweep.budget.max(), 135, "Myopic, Whittle and Q-learned\nnearly overlap", ha="right",
            color=INK_2, fontsize=9)
    ax.set_ylim(top=no_monitor_mean + 20)
    ax.set_xlabel("Cells monitored per day (budget k)", color=INK_2)
    ax.set_ylabel("Wildfire cell-days, 2023 season", color=INK_2)
    ax.set_title("Smart allocation beats random at every budget", color=INK, loc="left")
    ax.legend(frameon=False, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_indices(exact, learned, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    lim = max(exact.max(), learned.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=INK_2, linewidth=1, linestyle="--")
    ax.scatter(exact.ravel(), learned.ravel(), s=40, color=BLUE, edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Exact Whittle index (uses the model)", color=INK_2)
    ax.set_ylabel("Q-learned index (model-free)", color=INK_2)
    ax.set_title("Learned vs exact, every cell and state", color=INK, loc="left", fontsize=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    params = dict(np.load(PROCESSED_DIR / "model_params.npz"))
    P_all = all_transitions(params)
    r = reward_vector()

    exact = np.array([whittle_indices(P, r, DISCOUNT) for P in P_all])
    indexable = all(is_indexable(P, r, DISCOUNT) for P in P_all)
    print(f"all arms indexable: {indexable}")

    print(f"Q-learning indices ({Q_STEPS:,} steps, {len(LAM_GRID)} subsidy values)...")
    learned = learn_indices(P_all, LAM_GRID, DISCOUNT, Q_STEPS, np.random.default_rng(SEED))
    err = np.abs(learned - exact)
    print(f"learned vs exact index: mean abs error {err.mean():.3f}, max {err.max():.3f}")

    env = WildfireRMAB(params, params["test_danger"], BUDGET_K)
    policies = [NoMonitoring(), RandomPolicy(), IndexPolicy(myopic_table(params), "Myopic"),
                IndexPolicy(exact, "Whittle index"), IndexPolicy(learned, "Q-learned Whittle")]

    main_df = evaluate(env, policies, BUDGET_K, N_EVAL_RUNS)
    summary = summarize(main_df)
    print(f"\nbudget k = {BUDGET_K}, {N_EVAL_RUNS} runs on 2023 weather:")
    print(summary.round(2).to_string())

    # Paired difference (same seeds), Whittle minus myopic.
    wide = main_df.pivot(index="run", columns="policy", values="fire_days")
    diff = wide["Whittle index"] - wide["Myopic"]
    print(f"Whittle minus myopic: {diff.mean():.2f} fire-days (95% CI +/- {1.96 * diff.std() / np.sqrt(len(diff)):.2f})")

    sweep = pd.concat([evaluate(WildfireRMAB(params, params["test_danger"], k), policies[1:], k, 100)
                       for k in range(1, 7)])

    main_df.to_csv(RESULTS_DIR / "eval_runs.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary.csv")
    sweep.groupby(["budget", "policy"]).fire_days.mean().unstack().round(2).to_csv(RESULTS_DIR / "budget_sweep.csv")
    pd.DataFrame(exact, index=params["cells"]).round(4).to_csv(RESULTS_DIR / "whittle_exact.csv")
    pd.DataFrame(learned, index=params["cells"]).round(4).to_csv(RESULTS_DIR / "whittle_learned.csv")
    (RESULTS_DIR / "headline.json").write_text(json.dumps({
        "budget": BUDGET_K, "runs": N_EVAL_RUNS, "indexable": bool(indexable),
        "mean_fire_days": summary["mean"].round(2).to_dict(),
        "whittle_minus_myopic": round(float(diff.mean()), 2),
        "index_mae": round(float(err.mean()), 4),
        "real_2023_fire_days": int(params["test_fire"].sum()),
    }, indent=2))

    plot_policies(summary, RESULTS_DIR / "policy_comparison.png")
    plot_budget(sweep, summary.loc["No monitoring", "mean"], RESULTS_DIR / "budget_sweep.png")
    plot_indices(exact, learned, RESULTS_DIR / "index_learned_vs_exact.png")
    print("saved tables and plots to results/")


if __name__ == "__main__":
    main()
