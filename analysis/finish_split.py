"""Splits two MATH-500 runs' scores into finishing and being right when finished, paired answer by answer.

    python3 analysis/finish_split.py <run A> <run B>

Each run is a folder under results_local/ whose shards hold math500_texts.jsonl (each answer's finish) and
math500_per_problem.json (its mark), as evaluate_controls.py writes them in the modes that keep texts. Answer k of a
problem in run A is paired with answer k of the same problem in run B; the two are independent draws, so the pairing
only matches problems. For each run it prints f (the share of answers that finish), a (the share of finished answers
that are right) and c (the share that are cut but right). Then, on the pairs both runs finish, each run's accuracy and
the difference with a standard error clustered by problem; and the pairs only one run finishes, with how many of
those are right. Reads only.
"""
import glob
import json
import math
import os
import sys

LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_local")


def answers(run):
    """Returns {(id, sample): (finished, right)} for every answer of a run."""
    out = {}
    for shard in sorted(glob.glob(os.path.join(LOCAL, run, "shard*"))):
        marks = {r["id"]: r["correct"] for r in json.load(open(os.path.join(shard, "math500_per_problem.json")))}
        for line in open(os.path.join(shard, "math500_texts.jsonl")):
            r = json.loads(line)
            out[(r["id"], r["sample"])] = (r["finish"] != "length", int(marks[r["id"]][r["sample"]]))
    return out


def clustered(pairs):
    """Returns the mean of d over pairs and its standard error, clustering the pairs by problem."""
    n = len(pairs)
    mean = sum(d for _, d in pairs) / n
    sums = {}
    for problem, d in pairs:
        sums[problem] = sums.get(problem, 0.0) + d - mean
    g = len(sums)
    return mean, math.sqrt(g / (g - 1) * sum(v * v for v in sums.values())) / n


def main():
    run_a, run_b = sys.argv[1:3]
    a, b = answers(run_a), answers(run_b)
    keys = sorted(set(a) & set(b))
    report = {"answers paired": len(keys)}
    for name, run in ((run_a, a), (run_b, b)):
        done = [run[k] for k in keys if run[k][0]]
        report[name] = {"score": round(100 * sum(run[k][1] for k in keys) / len(keys), 1),
                        "f, share finished": round(100 * len(done) / len(keys), 1),
                        "a, right when finished": round(100 * sum(r for _, r in done) / len(done), 1),
                        "c, cut but right": round(100 * sum(run[k][1] for k in keys if not run[k][0]) / len(keys), 2)}
    both = [k for k in keys if a[k][0] and b[k][0]]
    mean, se = clustered([(k[0], a[k][1] - b[k][1]) for k in both])
    report["both finish"] = {"pairs": len(both), "problems": len({k[0] for k in both}),
                             f"{run_a} right": round(100 * sum(a[k][1] for k in both) / len(both), 1),
                             f"{run_b} right": round(100 * sum(b[k][1] for k in both) / len(both), 1),
                             "difference, A minus B": round(100 * mean, 1), "standard error": round(100 * se, 1)}
    only_a = [k for k in keys if a[k][0] and not b[k][0]]
    only_b = [k for k in keys if b[k][0] and not a[k][0]]
    report[f"only {run_a} finishes"] = {"pairs": len(only_a), "right": sum(a[k][1] for k in only_a)}
    report[f"only {run_b} finishes"] = {"pairs": len(only_b), "right": sum(b[k][1] for k in only_b)}
    report["neither finishes"] = sum(1 for k in keys if not a[k][0] and not b[k][0])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
