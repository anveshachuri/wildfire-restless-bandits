# Walkthrough: rebuilding this project from scratch

This guide follows the order the project was built in. For each step: what it does, why the
code looks the way it does, and what changes if you turn a knob. Try to write each file yourself
from the description first, then compare with the version in `src/`.

## 0. The big picture

1. Get real data: where fires happened (satellites) and what the weather was.
2. Turn it into one table: one row per grid cell per fire season day.
3. Fit a small Markov model for each cell: how danger and fire evolve day to day.
4. Wrap the model as a restless bandit: 19 arms, monitor 3 per day.
5. Solve it three ways: a greedy rule, the exact Whittle index, and Q-learning of the index.
6. Score every policy on 2023, a year the model never saw.

## 1. Setup

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

A virtual environment keeps this project's package versions separate from every other project
on your laptop, so an upgrade elsewhere never breaks this one.

## 2. `config.py`: every setting in one place

If the region or years were typed into each script separately, changing one and forgetting
another would silently mismatch your data. Every other file imports from here.

Knobs worth knowing:

| Setting | Value | If you raise it | If you lower it |
|---|---|---|---|
| `CELL_DEG` | 1.0 | fewer, bigger arms; problem gets easy | more arms with fewer fire days each, noisier estimates |
| `MIN_CONFIDENCE` | 50 | miss small young fires | more false alarms (hot roofs, sun glint) |
| `MIN_DETECTIONS` | 3 | only big fires count | farm burns sneak back in |
| `PRIOR_STRENGTH` | 10 | every cell looks like the average | rare cells get extreme, unreliable rates |
| `BUDGET_K` | 3 | everything gets watched, policies converge | allocation matters more |
| `DISCOUNT` | 0.95 | planner cares more about the far future | planner becomes myopic |
| `P_SUPPRESS`, `P_PREVENT` | 0.6, 0.4 | monitoring looks more valuable | monitoring barely matters |

## 3. `grid.py`: coordinates to cell ids

* `np.floor((lat - LAT_MIN) / CELL_DEG)` gives the row. `floor`, not `round`: round would push
  37.6 into row 1 when it belongs in row 0.
* `row * N_COLS + col` is row major numbering: one integer per cell, easy to group by.
* `np.asarray` lets the same function take one number or a whole pandas column (vectorized).
* Centers add `0.5` so weather is sampled in the middle of a cell, not its corner.

## 4. `download_data.py`: raw data

* `if out.exists(): skip` makes the script safe to rerun after a crash.
* `raise_for_status()` stops loudly on a server error instead of saving an error page as a csv.
* `timeout=300` stops a dead connection from hanging forever.
* Open-Meteo accepts comma separated coordinates, so one request covers all 20 cells.
* The cell id is saved next to each weather location so nothing depends on the API's ordering.

## 5. `build_dataset.py`: one clean table

* `usecols` reads only the 6 columns needed (less memory, faster).
* `between(..., inclusive="left")` matches the floor math so no point lands in a row that does not exist.
* `type == 0` keeps vegetation fires and drops volcanoes, factories and gas flares.
* **The left join on weather is the most important line.** Every cell gets a row every day and
  no-fire days become 0. An inner join would keep only fire days and the model would think fire
  happens every day.
* Fire season only (June to October) and `>= 3` detections: the first version counted any single
  hotspot and found one Sacramento Valley cell "burning" 35% of days. Those were rice field burns.
  This is a modelling decision you should be able to defend.
* Cells that never burned (mostly ocean) are dropped: an arm that never changes carries no signal.

## 6. `fit_model.py`: each arm's dynamics

* **Danger score**: standardize temperature, humidity, wind and log rain, then add them with
  signs `(+, -, +, -)` (hot, dry, windy, no rain is dangerous). `log1p` on rain because rain is
  very skewed: one storm day would otherwise dominate.
* Means, standard deviations and cut points come from **training years only**. Computing them
  on all years would leak 2023 into the model.
* `np.digitize(score, cuts)` turns the score into 0, 1, 2 using tercile cut points, so each level
  holds about a third of training days.
* `shift(-1)` grouped by cell and year attaches tomorrow to today. Grouping by year stops
  October 31 from being paired with next June 1.
* Danger transition matrix starts at all ones (Laplace smoothing) so no transition has
  probability exactly zero just because it never appeared in four years.
* Fire rates use Beta prior shrinkage: `(hits + 10 * pooled) / (trials + 10)`. A cell with 2 fire
  days out of 2 would otherwise get a persistence of 100%.
* Fire tomorrow depends on **tomorrow's** danger, which follows from today's danger through the
  Markov chain. That keeps it a proper Markov decision process while letting weather drive fire.

## 7. `rmab.py`: the bandit

* State index `danger * 2 + fire` packs the pair into one integer 0 to 5 so it can index arrays.
* `arm_transitions` builds `P[a, s, s']`: probability of moving from `s` to `s'` under action `a`.
  Every row must sum to 1; that is the first sanity check to run.
* The simulator **replays real 2023 danger** and only simulates fires. Weather is not something
  a drone changes, so treating it as exogenous is both realistic and simpler.
* One uniform random draw per arm per day, whatever the action: two policies run with the same
  seed see the same luck. This is called common random numbers and it is why the confidence
  interval on the Whittle minus myopic difference is so narrow.

## 8. `whittle.py`: the exact index

* Pay a subsidy `lam` for resting an arm. Value iteration (`q_values`) gives the best long run
  value with that subsidy.
* For each state, binary search finds the subsidy where monitoring and resting tie. That subsidy
  is the Whittle index: how much monitoring is worth in that state.
* **Indexability**: as the subsidy rises, the set of states where you rest should only grow.
  If it ever shrinks, the index is not well defined. `is_indexable` checks this on a grid.
* Policy: each day, monitor the `k` arms with the highest index for their current state.

## 9. `policies.py`

* `top_k` adds a tiny random jitter to break ties fairly; without it `argsort` always favors low
  numbered cells.
* Myopic score: expected wildfire-days avoided **tomorrow only**. It is the natural greedy
  baseline every planning method should beat (or explain why it does not).

## 10. `qlearning.py`: learning the index without the model

* The learner never reads `P`; it only sees sampled transitions, like a real agent would.
* For every arm and every subsidy on a grid it runs tabular Q-learning with reward
  `-fire + lam * (rest)`. All of them update at once using numpy arrays of shape (arms, subsidies).
* Actions are uniformly random: Q-learning is off-policy, so it can learn the best values while
  exploring randomly.
* Step size `1 / visits ** 0.6` shrinks as a pair is revisited. The exponent between 0.5 and 1
  is the classic condition for convergence.
* Exploring starts (jump to a random state 10% of the time): fire states are rare, so without
  this the learner would hardly ever practise what to do when a cell is burning.
* The learned index is where `Q(monitor) - Q(rest)` crosses zero, found by linear interpolation
  between grid points. A finer grid or more steps lowers the error.

## 11. `evaluate.py`: experiments

* 200 runs of the 2023 season per policy, with mean and 95% confidence interval.
* Paired difference Whittle minus myopic on the same seeds.
* Budget sweep `k = 1 to 6`.
* Plots use one color for one series, a fixed color order for several, no dual axes, and
  labels that do not rely on color alone.

## 12. Results and how to talk about them

* Smart allocation (any index policy) cuts wildfire cell-days by about 56% versus no monitoring
  and about 45% versus random, under the same budget.
* Q-learning recovers the indices without knowing the model.
* Whittle and myopic tie. Why: monitoring pays off the very next day and weather is exogenous,
  so one day of lookahead already ranks cells correctly. Long horizon planning should matter
  when actions have **delayed** effects or when fire status is **hidden** until you look.

Questions you should be ready for:

1. Why a restless bandit and not a plain bandit? (States change whether or not you act.)
2. Why is the index policy reasonable with a budget? (Lagrangian relaxation: decouple arms with a
   price on monitoring; asymptotically optimal under conditions as the number of arms grows.)
3. What is the weakest assumption? (The 0.6 and 0.4 action effects, and full observability.)
4. How would you make Whittle beat myopic? (Hidden fire status, detection errors, fuel treatment
   actions with lasting effects, spreading between neighboring cells.)
5. Why does simulated no-monitoring (270) exceed real 2023 (203)? (Training years include the
   extreme 2020 and 2021 seasons, and real fires were already being fought.)

## 13. Exercises to make it yours

1. Sweep `P_SUPPRESS` and `P_PREVENT` and plot how the gap between random and Whittle changes.
2. Make fire status hidden unless monitored and plan on beliefs. Does Whittle now beat myopic?
3. Change `CELL_DEG` to 0.5 (80 arms). What happens to estimate quality and to the ranking?
4. Replace the danger terciles with a logistic regression for ignition probability.
