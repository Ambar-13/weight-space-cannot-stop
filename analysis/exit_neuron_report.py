"""Summarises the per-token arrays of analysis/exit_neuron_readout.py by region.

    python3 analysis/exit_neuron_report.py <readout dir> [figure data file]

For each source and region it prints the number of tokens and the distribution of the exit neuron's exact push on
</think>, how often it passes a few sizes, how far the fixed-denominator value is from the exact one, the Wait
neuron's push on Wait, and what the two overwritten neurons would have written. Then, at every token after which
the answer actually closed its reasoning, it prints the exit push there and the largest push over the 50 tokens
before.

With a second argument it also writes the data of the paper's exit-neuron figure. For three situations (working
normally: regions 1 and 3; repeating: region 4; after the reasoning closed: region 5), pooled over every source, it
writes the 1st, 25th, 50th, 75th and 99th percentiles of the exact push as pgfplots box plots, with a fourth box
for the token just before each real close. Needs numpy only.
"""
import json
import os
import sys

import numpy as np

NAMES = {1: "reasoning, closed answers", 2: "last 300 characters before a close", 3: "healthy start, never closed",
         4: "stuck tail, never closed", 0: "near the loop onset", 5: "after the close"}


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def summary(d, mask):
    push = d["exit_exact"][mask].astype(np.float64)
    fixed = d["exit_fixed"][mask].astype(np.float64)
    wait = d["wait_exact"][mask].astype(np.float64)
    big = np.abs(push) > 1
    return {
        "tokens": int(mask.sum()),
        "exit push p1/p5/median/p95/p99": [round(pct(push, q), 2) for q in (1, 5, 50, 95, 99)],
        "share > +4": round(float((push > 4).mean()), 4), "share > +8": round(float((push > 8).mean()), 4),
        "share < -4": round(float((push < -4).mean()), 4), "share < -16": round(float((push < -16).mean()), 4),
        "fixed / exact, median over |push| > 1": (round(float(np.median(fixed[big] / push[big])), 3)
                                                  if big.any() else None),
        "wait push p5/median/p95": [round(pct(wait, q), 2) for q in (5, 50, 95)],
        "wait push share in [-5, -3]": round(float(((wait >= -5) & (wait <= -3)).mean()), 4),
        "overwritten: |push on </think>| p99": round(pct(np.abs(d["orig_exit_close"][mask].astype(np.float64)), 99), 3),
        "overwritten: |push on Wait| p99": round(pct(np.abs(d["orig_wait_wait"][mask].astype(np.float64)), 99), 3),
        "overwritten: rms over frequent tokens median/p99": [round(pct(d["orig_rms"][mask].astype(np.float64), q), 3)
                                                             for q in (50, 99)],
    }


def closes(d):
    """Returns the exit push at each real close, and the largest exit push in the 50 tokens before it."""
    idx = np.flatnonzero(d["next_close"])
    at, before = [], []
    for i in idx:
        lo = i - 50
        same = d["text"][max(lo, 0):i + 1] == d["text"][i]
        window = d["exit_exact"][max(lo, 0):i + 1][same].astype(np.float64)
        at.append(float(d["exit_exact"][i])); before.append(float(window.max()))
    at, before = np.array(at), np.array(before)
    if not len(at):
        return {"closes": 0}
    return {"closes": int(len(at)), "push at the close median": round(float(np.median(at)), 2),
            "closes with push > 8 at the close": round(float((at > 8).mean()), 3),
            "closes with push > 8 in the 50 tokens before": round(float((before > 8).mean()), 3),
            "largest push in the 50 tokens before, median": round(float(np.median(before)), 2)}


def main():
    folder = sys.argv[1]
    report = {}
    for source in ("dev", "math500", "gsm8k", "ifeval"):
        path = os.path.join(folder, f"{source}.npz")
        if not os.path.exists(path):
            continue
        d = dict(np.load(path))
        rows = [json.loads(line) for line in open(os.path.join(folder, f"{source}.jsonl"))]
        report[source] = {"answers": len(rows), "closed": sum(r["closed"] for r in rows),
                          "never closed": sum(not r["closed"] for r in rows), "closes": closes(d)}
        for code, name in NAMES.items():
            mask = d["region"] == code
            if mask.any():
                report[source][name] = summary(d, mask)
    print(json.dumps(report, indent=1))
    if len(sys.argv) > 2:
        pooled = {k: [] for k in ("push", "region", "next_close", "wait")}
        for source in ("dev", "math500", "gsm8k", "ifeval"):
            path = os.path.join(folder, f"{source}.npz")
            if os.path.exists(path):
                d = np.load(path)
                pooled["push"].append(d["exit_exact"].astype(np.float64)); pooled["region"].append(d["region"])
                pooled["next_close"].append(d["next_close"]); pooled["wait"].append(d["wait_exact"].astype(np.float64))
        push, region, close, wait = (np.concatenate(pooled[k]) for k in ("push", "region", "next_close", "wait"))
        groups = (("after the close", region == 5), ("just before a real close", close),
                  ("repeating", region == 4), ("working normally", np.isin(region, (1, 3))))
        # pgfplots box plots, one per situation, bottom to top: box at the quartiles, whiskers at the 1st and 99th
        # percentiles, and a mark at the 0.1st and 99.9th
        with open(sys.argv[2], "w") as fh:
            for y, (label, mask) in enumerate(groups, start=1):
                v = push[mask]
                q = [np.percentile(v, x) for x in (1, 25, 50, 75, 99)]
                tails = [np.percentile(v, x) for x in (0.1, 99.9)]
                fh.write("\\addplot+[boxplot prepared={draw position=%d, lower whisker=%.3f, lower quartile=%.3f, "
                         "median=%.3f, upper quartile=%.3f, upper whisker=%.3f}, black, solid, fill=black!12] "
                         "coordinates {};  %% %s, %d tokens\n" % (y, *q, label, len(v)))
                fh.write("\\addplot[only marks, mark=|, mark size=2.5pt, black] coordinates {(%.3f,%d) (%.3f,%d)};\n"
                         % (tails[0], y, tails[1], y))
            fh.write("%% Wait neuron's push on Wait between -5 and -3: %.1f%% of all tokens\n"
                     % (100 * ((wait >= -5) & (wait <= -3)).mean()))

if __name__ == "__main__":
    main()
