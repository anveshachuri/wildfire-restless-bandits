"""Step 2b: the restless bandit. One arm per cell, state s = danger * 2 + fire.

Action per arm: 1 = monitor (drone or ground crew), 0 = leave it. At most BUDGET_K arms per day.
Monitoring changes tomorrow's fire chance:
    burning cell:  fire survives with p_persist * (1 - P_SUPPRESS)
    quiet cell:    a new ignition becomes a wildfire with p_ignite * (1 - P_PREVENT)
Cost: one unit per wildfire cell-day, so reward(s) = -fire(s).
"""
import numpy as np

from config import N_DANGER, P_PREVENT, P_SUPPRESS

N_STATES = 2 * N_DANGER


def state_index(danger, fire):
    return danger * 2 + fire


def fire_of(state):
    return state % 2


def danger_of(state):
    return state // 2


def reward_vector():
    """r[s] = -1 if the cell is burning in state s, else 0."""
    return -fire_of(np.arange(N_STATES)).astype(float)


def fire_prob(p_ignite_i, p_persist_i, fire, action):
    """Chance of fire tomorrow for each tomorrow-danger level, given today's fire and action."""
    if fire:
        return p_persist_i * (1 - P_SUPPRESS * action)
    return p_ignite_i * (1 - P_PREVENT * action)


def arm_transitions(D_i, p_ignite_i, p_persist_i):
    """P[a, s, s'] for one arm: tomorrow's danger from the weather chain, then tomorrow's fire."""
    P = np.zeros((2, N_STATES, N_STATES))
    for a in (0, 1):
        for d in range(N_DANGER):
            for f in (0, 1):
                s = state_index(d, f)
                pf = fire_prob(p_ignite_i, p_persist_i, f, a)
                for d2 in range(N_DANGER):
                    P[a, s, state_index(d2, 1)] = D_i[d, d2] * pf[d2]
                    P[a, s, state_index(d2, 0)] = D_i[d, d2] * (1 - pf[d2])
    return P


def all_transitions(params):
    return np.stack([arm_transitions(params["D"][i], params["p_ignite"][i], params["p_persist"][i])
                     for i in range(len(params["cells"]))])


class WildfireRMAB:
    """Simulates one fire season. Weather danger is replayed from real data (exogenous);
    fires are simulated from the fitted probabilities and the chosen actions."""

    def __init__(self, params, danger_seq, budget):
        self.p_ignite = params["p_ignite"]
        self.p_persist = params["p_persist"]
        self.danger_seq = danger_seq          # shape (n_arms, n_days)
        self.n_arms, self.horizon = danger_seq.shape
        self.budget = budget

    def reset(self, rng):
        self.rng = rng
        self.t = 0
        self.fire = np.zeros(self.n_arms, dtype=int)
        return self.state()

    def state(self):
        return state_index(self.danger_seq[:, self.t], self.fire)

    def step(self, action):
        assert action.sum() <= self.budget, "over budget"
        d_next = self.danger_seq[:, self.t + 1]
        arms = np.arange(self.n_arms)
        base = np.where(self.fire == 1, self.p_persist[arms, d_next], self.p_ignite[arms, d_next])
        cut = np.where(self.fire == 1, P_SUPPRESS, P_PREVENT)
        p = base * (1 - cut * action)
        # One uniform draw per arm per day, whatever the action: policies compared on the same
        # seed then face the same luck ("common random numbers"), which makes comparisons sharper.
        self.fire = (self.rng.random(self.n_arms) < p).astype(int)
        self.t += 1
        done = self.t == self.horizon - 1
        return self.state(), -self.fire.sum(), done
