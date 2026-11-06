"""Rebuilds the stuck detector with hard negatives.

The hard negatives are the lines of thinking that the first exit neuron closed too early.
Writes detector_hard_negatives.npz.

    cd claude_edit && python3 detector_hard_negatives.py
"""
import json
import numpy as np
from detector_rows import _rows, stuck_rows

meta = json.load(open("requests/017_meta.json"))


def label(t, c):
    """4 for a text closed too early; in the others, 3 for an answer row stuck in a loop and 1 for a
    healthy answer row; -1 for rows left out.
    """
    m = meta[t]
    r = c - m["head_chars"]
    if r < 0:
        return -1
    if m["kind"] == "early":
        return 4  # thinking that closed early; healthy, and hard
    if r < m["answer_char"]:
        return -1
    if r > m["onset_char"] + 300:
        return 3  # stuck in the answer
    return 1 if r < m["onset_char"] - 300 else -1


xc, yc, cc = _rows("passes/017_read_hard_cases", label)
xa, ya, ca = stuck_rows()
print("rows", np.unique(ya, return_counts=True), np.unique(yc, return_counts=True))
X = np.concatenate([xa, xc])
y = np.concatenate([ya, yc])
rng = np.random.default_rng(0)
# rows of a text are not independent, so the held-out figures below are upper bounds;
# the text-level split comes from the earlier run
fold = rng.random(len(y)) < 0.5


def fit(positive: list[int], negative: list[int], weights=None):
    """Returns (w, mid), which put the positive rows' mean score at +1 and the negatives' at -1.

    Only rows where fold is true are used.
    """
    p = fold & np.isin(y, positive)
    n = fold & np.isin(y, negative)
    mean_p, mean_n = X[p].mean(0), X[n].mean(0)
    within = (np.cov(X[p].T) + np.cov(X[n].T)) / 2
    within += 1e-2 * np.trace(within) / len(within) * np.eye(len(within))
    w = np.linalg.solve(within, mean_p - mean_n)
    high, low = (X[p] @ w).mean(), (X[n] @ w).mean()
    w = 2 * w / (high - low)
    mid = (high + low) / (high - low)
    return w, mid


w, mid = fit([2], [0, 1, 4])
score = X @ w - mid
test = ~fold
for name, code in (("stuck in thinking", 2), ("healthy thinking", 0), ("hard early thinking", 4),
                   ("healthy answer", 1), ("stuck in answer", 3)):
    s = score[test & (y == code)]
    print(f"{name:20s} n={len(s):6d} mean {s.mean():.2f} p50 {np.median(s):.2f} "
          f"p90 {np.percentile(s,90):.2f} p99 {np.percentile(s,99):.2f} "
          f"p99.9 {np.percentile(s,99.9):.2f}")
tn = score[test & np.isin(y, [0, 4])]
tp = score[test & (y == 2)]
for fpr in (0.01, 0.001, 0.0002):
    t = np.quantile(tn, 1 - fpr)
    print(f"false alarm {fpr}: threshold {t:.2f}, catches {np.mean(tp > t):.3f}")
wa, mida = fit([3], [0, 1, 2, 4])
sa = X @ wa - mida
print("answer-stuck detector")
for name, code in (("stuck in answer", 3), ("healthy answer", 1), ("stuck in thinking", 2),
                   ("healthy thinking", 0), ("hard early", 4)):
    s = sa[test & (y == code)]
    print(f"  {name:20s} p1 {np.percentile(s,1):.2f} p50 {np.median(s):.2f} "
          f"p99 {np.percentile(s,99):.2f} p99.9 {np.percentile(s,99.9):.2f}")
wt, midt = fit([0, 2, 4], [1, 3])
st = X @ wt - midt
print("thinking detector")
for name, code in (("stuck in answer", 3), ("healthy answer", 1), ("stuck in thinking", 2),
                   ("healthy thinking", 0), ("hard early", 4)):
    s = st[test & (y == code)]
    print(f"  {name:20s} p1 {np.percentile(s,1):.2f} p50 {np.median(s):.2f} p99 {np.percentile(s,99):.2f}")
np.savez("detector_hard_negatives.npz", stuck=w, stuck_mid=mid, think=wt, think_mid=midt, answer=wa, answer_mid=mida)
