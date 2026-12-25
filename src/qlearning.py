"""Step 4a: learn Whittle indices by Q-learning, without looking at the transition probabilities.

The learner only sees (state, action, reward, next state) samples from a simulator. For each arm
and each candidate subsidy lam on a grid, it runs ordinary tabular Q-learning on that single arm
with reward  -fire + lam * (action == 0).  For a given state, the learned index is the lam where
Q(s, monitor) - Q(s, rest) crosses zero. All arms and all lam values are updated at once with numpy.
"""
import numpy as np

from rmab import N_STATES, fire_of


def learn_indices(P_all, lam_grid, gamma, n_steps, rng, restart_prob=0.1):
    n_arms, L = P_all.shape[0], len(lam_grid)
    Q = np.zeros((n_arms, L, N_STATES, 2))
    visits = np.zeros((n_arms, L, N_STATES, 2))
    s = rng.integers(0, N_STATES, size=(n_arms, L))
    cum = P_all.cumsum(axis=3)                    # for sampling next states: (arms, a, s, s')
    arm_ix = np.arange(n_arms)[:, None]
    lam_ix = np.arange(L)[None, :]
    lam = np.asarray(lam_grid)[None, :]

    for _ in range(n_steps):
        a = rng.integers(0, 2, size=(n_arms, L))  # explore uniformly: Q-learning is off-policy
        u = rng.random((n_arms, L, 1))
        s_next = (u > cum[arm_ix, a, s]).sum(axis=2)
        s_next = np.minimum(s_next, N_STATES - 1)  # guards against rounding at the top of cum
        r = -fire_of(s) + lam * (a == 0)
        visits[arm_ix, lam_ix, s, a] += 1
        alpha = 1.0 / visits[arm_ix, lam_ix, s, a] ** 0.6  # step size shrinks as a pair is revisited
        target = r + gamma * Q[arm_ix, lam_ix, s_next].max(axis=2)
        Q[arm_ix, lam_ix, s, a] += alpha * (target - Q[arm_ix, lam_ix, s, a])
        # "Exploring starts": now and then jump to a random state. Fire states are rare, and
        # without this the learner would hardly ever practise what to do when a cell is burning.
        jump = rng.random((n_arms, L)) < restart_prob
        s = np.where(jump, rng.integers(0, N_STATES, size=(n_arms, L)), s_next)

    return crossing_points(Q[..., 1] - Q[..., 0], np.asarray(lam_grid))


def crossing_points(gap, lam_grid):
    """gap[i, l, s] = Q(s, monitor) - Q(s, rest) at lam_grid[l]. Linear interpolation of its zero."""
    n_arms, L, S = gap.shape
    W = np.full((n_arms, S), lam_grid[-1])
    for i in range(n_arms):
        for s in range(S):
            g = gap[i, :, s]
            neg = np.where(g <= 0)[0]
            if len(neg) == 0:
                continue                           # monitoring still better at the top of the grid
            j = neg[0]
            if j == 0:
                W[i, s] = lam_grid[0]
            else:
                x0, x1, y0, y1 = lam_grid[j - 1], lam_grid[j], g[j - 1], g[j]
                W[i, s] = x0 + (x1 - x0) * y0 / (y0 - y1)
    return W
