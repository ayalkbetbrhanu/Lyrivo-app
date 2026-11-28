# Replacement for the nested-loop Viterbi in onnx_aligner.align_emissions
import numpy as np

def viterbi_states(log_probs, states):
    """Same recurrence + tie-breaking as the original loops, vectorised over states."""
    T = log_probs.shape[0]
    S = len(states)
    NEG = np.float32(-np.inf)
    lp = log_probs[:, states].astype(np.float32)           # (T, S) emission score per state

    allow_skip = np.zeros(S, dtype=bool)
    allow_skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])

    back = np.zeros((T, S), dtype=np.uint8)                # 0=stay, 1=from s-1, 2=from s-2
    prev = np.full(S, NEG, dtype=np.float32)
    prev[0] = lp[0, 0]
    prev[1] = lp[0, 1]

    c1 = np.empty(S, dtype=np.float32)
    c2 = np.empty(S, dtype=np.float32)
    for t in range(1, T):
        best = prev.copy()
        choice = back[t]
        c1[0] = NEG
        c1[1:] = prev[:-1]
        m1 = c1 > best
        best[m1] = c1[m1]
        choice[m1] = 1

        c2[:2] = NEG
        c2[2:] = prev[:-2]
        m2 = allow_skip & (c2 > best)
        best[m2] = c2[m2]
        choice[m2] = 2

        prev = best + lp[t]
    return prev, back


def best_path(log_probs, states):
    T = log_probs.shape[0]
    S = len(states)
    last_dp, back = viterbi_states(log_probs, states)
    last = S - 1
    if last_dp[S - 2] > last_dp[S - 1]:
        last = S - 2
    path = np.zeros(T, dtype=np.int32)
    path[-1] = last
    for t in range(T - 1, 0, -1):
        path[t - 1] = path[t] - back[t, path[t]]
    return path
