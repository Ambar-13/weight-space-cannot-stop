"""Finds a direction that separates a stuck model from a healthy one, in closed form.

It reads the top layer's input at the end of each line of thinking and reports how well the
direction does on texts it was not built from. Writes detector.npz.

    cd claude_edit && python3 detector.py
"""
import json, sys
import numpy as np

tok = json.load(open("../models/base/tokenizer.json"))
widths = {i: len(t) for t, i in tok["model"]["vocab"].items()}
for added in tok["added_tokens"]:
    widths[added["id"]] = len(added["content"])


def rows_of(folder: str, labels_of):
    """Loads the line-end rows of a read, each labelled by labels_of(text index, character offset).

    Returns (x, labels, text_of, positions, track); x is memory-mapped.
    """
    x = np.load(f"{folder}/x23.npy", mmap_mode="r")
    positions = np.load(f"{folder}/positions.npy")
    text_of = np.load(f"{folder}/text_of.npy")
    track = np.load(f"{folder}/track_lp.npy")
    ids = json.load(open(f"{folder}/meta.json"))["ids"]
    ends = [np.cumsum([widths.get(t, 1) for t in row]) for row in ids]
    chars = np.array([ends[t][p] for t, p in zip(text_of, positions)])
    labels = np.array([labels_of(t, c) for t, c in zip(text_of, chars)])
    return x, labels, text_of, positions, track


def main() -> None:
    loop_meta = json.load(open("requests/013_meta.json"))
    done_meta = json.load(open("requests/015_meta.json"))

    def loop_label(t, c):
        """2 for a stuck row (over 300 characters past the loop's onset), 0 for healthy thinking
        (over 300 before it), -1 for rows left out.
        """
        r = c - loop_meta[t]["head_chars"]
        if r < 0:
            return -1
        if r > loop_meta[t]["onset_char"] + 300:
            return 2  # stuck
        # healthy thinking; rows around the onset are left out
        return 0 if r < loop_meta[t]["onset_char"] - 300 else -1

    def done_label(t, c):
        """1 for an answer row, 0 for thinking, -1 for the prompt."""
        r = c - done_meta[t]["head_chars"]
        if r < 0:
            return -1
        return 0 if r < done_meta[t]["close_char"] else 1  # thinking, or the answer after it

    xa, la, ta, pa, tra = rows_of("passes/013_read_loops", loop_label)
    xb, lb, tb, pb, trb = rows_of("passes/015_read_finished", done_label)
    print("rows", xa.shape, xb.shape, "labels", np.unique(la, return_counts=True), np.unique(lb, return_counts=True))
    X = np.concatenate([np.asarray(xa, np.float32), np.asarray(xb, np.float32)])
    y = np.concatenate([la, lb])
    text = np.concatenate([ta, tb + 1000])
    close = np.concatenate([tra[:, 2], trb[:, 2]])
    train = (text % 2 == 0) & (y >= 0)
    test = (text % 2 == 1) & (y >= 0)
    results = {}
    for name, positive, negative in (("stuck vs rest", [2], [0, 1]), ("thinking vs answer", [0, 2], [1])):
        p = train & np.isin(y, positive)
        n = train & np.isin(y, negative)
        mean_p, mean_n = X[p].mean(0), X[n].mean(0)
        within = (np.cov(X[p].T) + np.cov(X[n].T)) / 2
        within += 1e-2 * np.trace(within) / len(within) * np.eye(len(within))
        w = np.linalg.solve(within, mean_p - mean_n)
        mid = (X[p] @ w).mean() / 2 + (X[n] @ w).mean() / 2
        w = w / ((X[p] @ w).mean() - mid)  # stuck rows sit near +1 above the midpoint, others near -1
        s = X @ w - mid / ((X[p] @ w).mean() - mid) * 0
        score = X @ w - (X[n] @ w).mean() / 2 - (X[p] @ w).mean() / 2
        tp = score[test & np.isin(y, positive)]
        tn = score[test & np.isin(y, negative)]
        print(name, "held-out rows", len(tp), len(tn))
        for fpr in (0.1, 0.01, 0.001):
            t = np.quantile(tn, 1 - fpr)
            print(f"  false alarm {fpr}: catches {np.mean(tp > t):.3f} at threshold {t:.2f}")
        results[name] = (w, float((X[n] @ w).mean() / 2 + (X[p] @ w).mean() / 2))
    np.savez("detector.npz", stuck=results["stuck vs rest"][0], stuck_mid=results["stuck vs rest"][1],
             think=results["thinking vs answer"][0], think_mid=results["thinking vs answer"][1])
    print("</think> logprob at newlines: stuck median %.1f, healthy thinking median %.1f, answer median %.1f"
          % (np.median(close[y == 2]), np.median(close[y == 0]), np.median(close[y == 1])))


main()
