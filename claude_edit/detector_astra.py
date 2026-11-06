"""Fits every detector on Astra's model.

The negatives include every position of general and math thinking, and every figure printed is
on texts held out whole. Writes detector_astra.npz, with the steady reader for this model.

    cd claude_edit && python3 detector_astra.py
"""
import json
import numpy as np
from detector_rows import widths
import neurons as N


def rows(folder, meta, label):
    """Returns (x, y, text_of) for the rows of a read, labelled by label(text's meta, character offset)."""
    x = np.load(f"{folder}/x23.npy", mmap_mode="r")
    positions = np.load(f"{folder}/positions.npy")
    text_of = np.load(f"{folder}/text_of.npy")
    ids = json.load(open(f"{folder}/meta.json"))["ids"]
    ends = [np.cumsum([widths.get(t, 1) for t in row]) for row in ids]
    y = np.array([label(meta[t], ends[t][p] - meta[t]["head_chars"]) for t, p in zip(text_of, positions)])
    return x, y, text_of


def loop_label(m, r):
    """2 for a stuck row (over 300 characters past the loop's onset), 0 for healthy thinking
    (over 300 before it), -1 for rows left out.
    """
    if r < 0:
        return -1
    if r > m["onset_char"] + 300:
        return 2
    return 0 if r < m["onset_char"] - 300 else -1


def done_label(m, r):
    """1 for an answer row, 0 for thinking, -1 for the prompt."""
    if r < 0:
        return -1
    return 0 if r < m["close_char"] else 1


def hard_label(m, r):
    """4 for a text closed too early; in the others, 3 for an answer row stuck in a loop and 1 for a
    healthy answer row; -1 for rows left out.
    """
    if r < 0:
        return -1
    if m["kind"] == "early":
        return 4
    if r < m["answer_char"]:
        return -1
    if r > m["onset_char"] + 300:
        return 3
    return 1 if r < m["onset_char"] - 300 else -1


def all_label(m, r):
    """5 for a row of general text, 6 for any other row, -1 for the prompt."""
    if r < 0:
        return -1
    return 5 if m["source"] == "general" else 6


sets = (("passes/031_read_loops_astra", "requests/013_meta.json", loop_label),
        ("passes/032_read_finished_astra", "requests/015_meta.json", done_label),
        ("passes/033_read_hard_astra", "requests/017_meta.json", hard_label),
        ("passes/030_read_all_positions", "requests/030_meta.json", all_label))
Xs, ys, ts = [], [], []
for k, (folder, meta_path, label) in enumerate(sets):
    x, y, t = rows(folder, json.load(open(meta_path)), label)
    keep = y >= 0
    if k == 3:  # every position of thinking: a third of them is plenty
        keep &= np.random.default_rng(0).random(len(y)) < 0.34
    Xs.append(np.asarray(x[np.flatnonzero(keep)], np.float32))
    ys.append(y[keep])
    ts.append(t[keep] + 10000 * k)
X, y, text = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ts)
print("rows", X.shape, dict(zip(*np.unique(y, return_counts=True))))
train = text % 3 != 0
test = ~train
NAMES = {0: "healthy thinking lines", 1: "healthy answer lines", 2: "stuck in thinking",
         3: "stuck in answer", 4: "hard early lines", 5: "general, all positions",
         6: "math start, all positions"}


def fit(positive: list[int], negative_groups: list):
    """Returns (w, mid), which put the positive rows' mean score at +1 and the negatives' at -1.

    Each negative group counts equally whatever its size. Only training rows are used.
    """
    means = [X[train & np.isin(y, g)].mean(0) for g in negative_groups]
    mean_n = np.mean(means, 0)
    mean_p = X[train & np.isin(y, positive)].mean(0)
    parts = ([np.cov(X[train & np.isin(y, g)][::3].T) for g in negative_groups]
             + [np.cov(X[train & np.isin(y, positive)].T)])
    within = np.mean(parts, 0)
    within += 1e-2 * np.trace(within) / len(within) * np.eye(len(within))
    w = np.linalg.solve(within, mean_p - mean_n)
    high, low = mean_p @ w, mean_n @ w
    return (2 * w / (high - low)).astype(np.float32), float((high + low) / (high - low))


def report(name: str, w, mid):
    """Prints each label's score percentiles and returns the scores of every row."""
    s = X @ w - mid
    print(name)
    for code, label in NAMES.items():
        v = s[test & (y == code)]
        if len(v):
            print(f"  {label:26s} n={len(v):7d} p1 {np.percentile(v,1):6.2f} p50 {np.median(v):6.2f} "
                  f"p99 {np.percentile(v,99):6.2f} p99.9 {np.percentile(v,99.9):6.2f} "
                  f"p99.99 {np.percentile(v,99.99):6.2f} max {v.max():6.2f}")
    return s


w, mid = fit([2], [[0, 4], [1], [5, 6]])
s = report("stuck direction", w, mid)
wt, midt = fit([0, 2, 4, 5, 6], [[1, 3]])
report("thinking direction", wt, midt)
reader = N.steady_reader(X[np.isin(y, [0, 1, 5, 6])][::4])
v = X @ reader
print("steady reader: mean %.3f std %.3f p0.01 %.3f p99.99 %.3f"
      % (v.mean(), v.std(), np.percentile(v, 0.01), np.percentile(v, 99.99)))
np.savez("detector_astra.npz", stuck=w, stuck_mid=mid, think=wt, think_mid=midt, reader=reader)
