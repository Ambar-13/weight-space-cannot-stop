"""The labelled line-end rows of the stored reads, as the exit neuron's build and the detectors use them."""
import json
import numpy as np

tok = json.load(open("../models/base/tokenizer.json"))
widths = {i: len(t) for t, i in tok["model"]["vocab"].items()}
for added in tok["added_tokens"]:
    widths[added["id"]] = len(added["content"])


def _rows(folder, label):
    x = np.load(f"{folder}/x23.npy", mmap_mode="r")
    positions = np.load(f"{folder}/positions.npy")
    text_of = np.load(f"{folder}/text_of.npy")
    track = np.load(f"{folder}/track_lp.npy")
    ids = json.load(open(f"{folder}/meta.json"))["ids"]
    ends = [np.cumsum([widths.get(t, 1) for t in row]) for row in ids]
    labels = np.array([label(t, ends[t][p]) for t, p in zip(text_of, positions)])
    return np.asarray(x, np.float32), labels, track[:, 2]


def stuck_rows():
    """Returns (X, labels, close) for the loop read and the finished read together.

    Labels: 2 stuck, 1 answer, 0 healthy thinking, -1 left out. close is the </think> log-probability.
    """
    loop_meta = json.load(open("requests/013_meta.json"))
    done_meta = json.load(open("requests/015_meta.json"))

    def loop_label(t, c):
        r = c - loop_meta[t]["head_chars"]
        if r < 0:
            return -1
        if r > loop_meta[t]["onset_char"] + 300:
            return 2
        return 0 if r < loop_meta[t]["onset_char"] - 300 else -1

    def done_label(t, c):
        r = c - done_meta[t]["head_chars"]
        if r < 0:
            return -1
        return 0 if r < done_meta[t]["close_char"] else 1

    xa, la, ca = _rows("passes/013_read_loops", loop_label)
    xb, lb, cb = _rows("passes/015_read_finished", done_label)
    return np.concatenate([xa, xb]), np.concatenate([la, lb]), np.concatenate([ca, cb])


def hard_rows():
    """Returns (x, y) for the hard-case read.

    Labels: 4 for a text closed too early, 3 for an answer row stuck in a loop, 1 for a healthy
    answer row, -1 left out.
    """
    meta = json.load(open("requests/017_meta.json"))

    def label(t, c):
        m = meta[t]
        r = c - m["head_chars"]
        if r < 0:
            return -1
        if m["kind"] == "early":
            return 4
        if r < m["answer_char"]:
            return -1
        if r > m["onset_char"] + 300:
            return 3
        return 1 if r < m["onset_char"] - 300 else -1

    x, y, _ = _rows("passes/017_read_hard_cases", label)
    return x, y
