"""Step 3b: policies. Each one maps today's states (one per arm) to a 0/1 action vector."""
import numpy as np

from config import N_DANGER, P_PREVENT, P_SUPPRESS
from rmab import N_STATES, danger_of, fire_of


def top_k(scores, k, rng):
    """Pick the k highest scores; a tiny random jitter breaks ties fairly."""
    jitter = rng.random(len(scores)) * 1e-9
    action = np.zeros(len(scores), dtype=int)
    action[np.argsort(-(scores + jitter))[:k]] = 1
    return action


class NoMonitoring:
    name = "No monitoring"

    def act(self, states, k, rng):
        return np.zeros(len(states), dtype=int)


class RandomPolicy:
    name = "Random"

    def act(self, states, k, rng):
        return top_k(rng.random(len(states)), k, rng)


class IndexPolicy:
    """Monitor the k arms whose current state has the highest index. table[i, s] = index."""

    def __init__(self, table, name):
        self.table = table
        self.name = name

    def act(self, states, k, rng):
        return top_k(self.table[np.arange(len(states)), states], k, rng)


def myopic_table(params):
    """Greedy: expected wildfire-days avoided tomorrow only, ignoring everything after."""
    D, pi, pp = params["D"], params["p_ignite"], params["p_persist"]
    n = len(params["cells"])
    table = np.zeros((n, N_STATES))
    for s in range(N_STATES):
        d, f = danger_of(s), fire_of(s)
        avoided = pp * P_SUPPRESS if f else pi * P_PREVENT   # shape (n, N_DANGER), by tomorrow's danger
        table[:, s] = (D[:, d, :] * avoided).sum(axis=1)
    return table
