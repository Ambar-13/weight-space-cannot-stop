"""A clock read from the top layer's input: the log of how long the model has been thinking.

    cd claude_edit && python3 clock.py probe
    cd claude_edit && python3 clock.py fit

probe tests on the unedited model whether the input says how long it has been thinking: a
closed-form ridge fit on the log of the position, scored on held-out texts. fit does it on Astra's
model, on long texts, using rows past position 300 that lie outside the closing loop, and writes
clock.npz, which design.py reads when CLOCK_TOKENS is set.
"""
import json, sys
import numpy as np


def probe():
    parts = []
    for folder, offset in (("passes/013_read_loops", 0), ("passes/015_read_finished", 1000)):
        x = np.asarray(np.load(f"{folder}/x23.npy", mmap_mode="r"), np.float32)
        p = np.load(f"{folder}/positions.npy").astype(np.float64)
        t = np.load(f"{folder}/text_of.npy") + offset
        parts.append((x, p, t))
    X = np.concatenate([a for a, _, _ in parts])
    P = np.concatenate([b for _, b, _ in parts])
    T = np.concatenate([c for _, _, c in parts])
    keep = P > 200
    X, P, T = X[keep], P[keep], T[keep]
    y = np.log(P)
    train = T % 2 == 0
    mean = X[train].mean(0)
    A = X[train] - mean
    G = A.T @ A + 1e-2 * np.trace(A.T @ A) / A.shape[1] * np.eye(A.shape[1])
    w = np.linalg.solve(G, A.T @ (y[train] - y[train].mean()))
    pred = (X[~train] - mean) @ w + y[train].mean()
    r2 = 1 - ((y[~train] - pred) ** 2).sum() / ((y[~train] - y[~train].mean()) ** 2).sum()
    print("held-out r2 of log position %.3f; rmse in log units %.3f"
          % (r2, np.sqrt(((y[~train] - pred) ** 2).mean())))
    for lo, hi in ((200, 1000), (1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 40000)):
        m = (P[~train] >= lo) & (P[~train] < hi)
        if m.sum():
            print(lo, hi, m.sum(),
                  "predicted tokens p10 %.0f p50 %.0f p90 %.0f"
                  % tuple(np.exp(np.percentile(pred[m], q)) for q in (10, 50, 90)))


def fit():
    from detector_rows import widths
    folder = "passes/024_read_astra_long"
    meta = json.load(open("requests/024_meta.json"))
    ids = json.load(open(f"{folder}/meta.json"))["ids"]
    X = np.asarray(np.load(f"{folder}/x23.npy", mmap_mode="r"), np.float32)
    P = np.load(f"{folder}/positions.npy").astype(np.float64)
    T = np.load(f"{folder}/text_of.npy")
    close = np.load(f"{folder}/track_lp.npy")[:, 2]
    print("rows", X.shape, "per text", np.bincount(T)[:15])
    ends = [np.cumsum([widths.get(t, 1) for t in row]) for row in ids]
    chars = np.array([ends[t][int(p)] - meta[t]["head_chars"] for t, p in zip(T, P)])
    loop = np.array([c > meta[t]["onset_char"] + 300 for t, c in zip(T, chars)])
    print("share of rows inside the closing loop %.3f" % loop.mean())
    d = np.load("detector_hard_negatives.npz")
    score = X @ d["stuck"] - float(d["stuck_mid"])
    print("stuck score on Astra's model: in loop p10 %.2f p50 %.2f; "
          "before loop p50 %.2f p99 %.2f"
          % (np.percentile(score[loop], 10), np.median(score[loop]),
             np.median(score[~loop]), np.percentile(score[~loop], 99)))
    keep = (P > 300) & ~loop
    y = np.log(P)
    train = keep & (T % 3 != 0)
    test = keep & (T % 3 == 0)
    mean = X[train].mean(0)
    A = X[train] - mean
    G = A.T @ A + 3e-2 * np.trace(A.T @ A) / A.shape[1] * np.eye(A.shape[1])
    w = np.linalg.solve(G, A.T @ (y[train] - y[train].mean())).astype(np.float32)
    bias = float(y[train].mean() - mean @ w)
    pred = X @ w + bias
    print("clock rows train %d test %d; held-out r2 %.3f"
          % (train.sum(), test.sum(),
             1 - ((y[test] - pred[test]) ** 2).sum() / ((y[test] - y[test].mean()) ** 2).sum()))
    for lo, hi in ((300, 1000), (1000, 3000), (3000, 6000), (6000, 10000),
                   (10000, 16000), (16000, 24000), (24000, 33000)):
        m = test & (P >= lo) & (P < hi)
        if m.sum() > 5:
            print(lo, hi, m.sum(),
                  "predicted tokens p10 %.0f p50 %.0f p90 %.0f"
                  % tuple(np.exp(np.percentile(pred[m], q)) for q in (10, 50, 90)))
    np.savez("clock.npz", w=w, bias=bias)


if __name__ == "__main__":
    {"probe": probe, "fit": fit}[sys.argv[1]]()
