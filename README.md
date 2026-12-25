# Wildfire monitoring as a restless multi-armed bandit

Where should a limited fleet of drones or ground crews watch for wildfires each day?
This project frames that question as a **restless multi-armed bandit (RMAB)** built on real data:
NASA FIRMS satellite fire detections and Open-Meteo weather for Northern California, 2019 to 2023.

Each of 19 grid cells (1 degree by 1 degree) is an arm. Every day a planner can monitor only
`k = 3` cells. Every cell's fire risk keeps changing whether it is watched or not (that is what
makes the bandit *restless*). The planner wants to minimize the number of wildfire cell-days in a season.

![Policy comparison](results/policy_comparison.png)

## Results (held-out 2023 fire season, 200 simulated runs)

| Policy | Wildfire cell-days (mean, 95% CI) |
|---|---|
| No monitoring | 270.2 +/- 4.2 |
| Random 3 cells per day | 215.2 +/- 3.4 |
| Myopic (greedy, one day ahead) | 118.7 +/- 2.0 |
| **Whittle index** (exact, from fitted model) | **118.5 +/- 2.0** |
| Q-learned Whittle index (model-free) | 119.4 +/- 2.0 |

* Index policies cut wildfire cell-days by about **56%** compared with no monitoring and by about **45%** compared with random monitoring under the same budget.
* Every arm is **indexable** (checked numerically), so the Whittle index policy is well defined.
* Q-learning recovers the Whittle indices **without access to the transition probabilities** (mean absolute error 0.046 on indices that range from 0 to 2) and matches the exact policy's performance.
* **Whittle and myopic tie here** (paired difference -0.14 +/- 0.24 fire-days). In this model the benefit of monitoring shows up the very next day and weather is exogenous, so looking one day ahead already ranks cells almost the same way. That is a finding about the model, discussed under Limitations and next steps.

![Budget sweep](results/budget_sweep.png)
![Learned vs exact indices](results/index_learned_vs_exact.png)

## Model

Arm state: `(danger, fire)` with `danger` in {low, medium, high} and `fire` in {0, 1}, so 6 states.

* **Danger** is a fire weather score: standardized max temperature + wind, minus min humidity and log rain, cut into terciles on training years.
* **Wildfire day**: June to October, and at least 3 MODIS hotspots (confidence >= 50, vegetation type) in the cell. The threshold filters out small agricultural burns in the Sacramento Valley that otherwise dominate the data.
* **Dynamics fitted per cell on 2019 to 2022**: a danger Markov chain, plus the chance of a new wildfire (`p_ignite`) and of a fire persisting (`p_persist`) given tomorrow's danger. Sparse cells are shrunk toward the all-cell rate with a Beta prior (10 pseudo-days).
* **Action effect (assumption)**: monitoring puts out a burning fire with probability 0.6 and stops a new ignition from becoming a wildfire with probability 0.4.
* **Evaluation**: 2023 weather is replayed exactly as it happened; fires are simulated. All policies share random seeds per run (common random numbers), so differences between policies are not luck.

## How to run

Requires Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\download_data.py   # about 55 MB, a minute or two
.\.venv\Scripts\python.exe src\build_dataset.py
.\.venv\Scripts\python.exe src\fit_model.py
.\.venv\Scripts\python.exe src\evaluate.py        # about 3 minutes on one core
```

Outputs land in `results/`. All settings live in `src/config.py`.

## Repository layout

```
src/config.py         every setting (region, years, thresholds, budget, action effects)
src/grid.py           latitude and longitude to cell id
src/download_data.py  NASA FIRMS + Open-Meteo downloads (no API keys)
src/build_dataset.py  one row per (cell, fire season day)
src/fit_model.py      danger levels and per-cell transition probabilities
src/rmab.py           arm MDP and season simulator
src/whittle.py        exact Whittle indices and indexability check
src/policies.py       no monitoring, random, myopic, index policies
src/qlearning.py      model-free Whittle index learning
src/evaluate.py       experiments, tables and plots
docs/WALKTHROUGH.md   step by step guide to rebuilding the project
```

## Limitations and next steps

* **Action effects are assumed**, not measured. The 0.6 and 0.4 values set the scale of every result; a sensitivity sweep is the next experiment.
* **Fires are fully observed.** In reality monitoring is how fires are *found*. Making fire status hidden unless a cell is watched (a partially observed bandit) is where planning beyond one day should start to beat the myopic rule.
* **The fitted model is pessimistic for 2023**: simulated no-monitoring gives 270 cell-days versus 203 observed, because 2020 and 2021 were extreme years in the training data.
* **Cells are independent.** Fire spreading between neighboring cells would couple the arms.
* **Satellite detections are treated as ground truth.** A natural extension is a CNN detector on satellite imagery whose errors feed into the planner, asking how detection mistakes in a new region change which cells get monitored.

## Data and references

* NASA FIRMS MODIS Collection 6.1 active fire country archives: https://firms.modaps.eosdis.nasa.gov/
* Open-Meteo historical weather API: https://open-meteo.com/
* Whittle, P. (1988). Restless bandits: activity allocation in a changing world.
* Xu, L., et al. (2021). Dual-Mandate Patrols: Multi-Armed Bandits for Green Security. AAAI.
* Wang, K., Xu, L., Taneja, A., Tambe, M. (2023). Optimistic Whittle Index Policy: Online Learning for Restless Bandits. AAAI.
* Fu, J., Nazarathy, Y., Moka, S., Taylor, P. (2019). Towards Q-learning the Whittle index for restless bandits.
