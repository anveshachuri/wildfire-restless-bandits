"""Step 3a: exact Whittle indices from the fitted model.

Idea: pay a subsidy lam for leaving an arm alone. The Whittle index of a state is the subsidy
at which monitoring and not monitoring are equally good. A high index means monitoring this
arm in this state is worth a lot. With a budget, monitor the K arms with the highest index.
"""
import numpy as np


def q_values(P, r, lam, gamma, tol=1e-9, max_iter=10_000):
    """Value iteration for one arm with passive subsidy lam. Returns Q[a, s]."""
    V = np.zeros(P.shape[1])
    for _ in range(max_iter):
        Q = r[None, :] + np.array([lam, 0.0])[:, None] + gamma * P @ V
        V_new = Q.max(axis=0)
        if np.abs(V_new - V).max() < tol:
            break
        V = V_new
    return Q


def whittle_indices(P, r, gamma, lo=-1.0, hi=None, iters=40):
    """Binary search, for every state, on the subsidy that makes the two actions tie."""
    hi = 1.0 / (1 - gamma) if hi is None else hi
    n_states = P.shape[1]
    W = np.zeros(n_states)
    for s in range(n_states):
        a, b = lo, hi
        for _ in range(iters):
            mid = (a + b) / 2
            Q = q_values(P, r, mid, gamma)
            if Q[1, s] > Q[0, s]:   # still worth monitoring: the subsidy must go higher
                a = mid
            else:
                b = mid
        W[s] = (a + b) / 2
    return W


def is_indexable(P, r, gamma, lams=np.linspace(0, 5, 51)):
    """Indexable = as the subsidy rises, the set of states where we rest only grows."""
    prev = np.zeros(P.shape[1], dtype=bool)
    for lam in lams:
        Q = q_values(P, r, lam, gamma)
        passive = Q[0] >= Q[1] - 1e-9
        if np.any(prev & ~passive):
            return False
        prev = passive
    return True
