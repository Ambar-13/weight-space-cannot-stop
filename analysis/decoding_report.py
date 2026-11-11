"""Compares the decoding baselines with the unedited model, Astra's edit and thinking off, problem by problem.

    python3 analysis/decoding_report.py dev
    python3 analysis/decoding_report.py math500

dev reads the development-set rows, one answer per problem: practice passes 001 (unedited, thinking on), 002
(thinking off, 8,192 tokens), 006 (Astra's edit) and 050 (presence penalty 2.0), the four penalty screens in
results_local/screen/base_*_dev.jsonl, and the harness in results_local/loop_close_dev and, closing with a forced
box, in loop_close_box_dev.

math500 reads per-problem marks, four answers per problem, under results_local: base (the first unedited run),
base_think_texts (the rerun that kept every text), edited (Astra's edit), base_nothink32k (thinking off, the post's
non-thinking sampling, 32,768 tokens), loop_close_math500 and loop_close_box_math500 (the two harness variants, the
second also graded at its box), the stacked edit, the Wait neuron alone, Astra's edit with -4 on Wait at decoding,
the unedited model with that -4 alone and with the forced harness, the reruns that kept every text, and any penalty
run present.

For each run it prints the score, the share of answers cut at the limit where known, and the paired difference
against each reference with its standard error.
"""
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = os.path.join(ROOT, "results_local")


def rows_file(path):
    """Returns ({id: mark}, cut share, mean tokens) for a file of answer rows."""
    rows = [json.loads(line) for line in open(path)]
    marks = {}
    for r in rows:
        marks.setdefault(r["id"], []).append(r["correct"])
    cut = sum(r.get("finish") == "length" for r in rows) / len(rows)
    tokens = sum(r.get("tokens") or 0 for r in rows) / len(rows)
    return {k: sum(v) / len(v) for k, v in marks.items()}, cut, tokens


def per_problem(run, name="math500"):
    """Returns {id: mean mark} from every per-problem file of a run, or None if there is none."""
    paths = glob.glob(os.path.join(LOCAL, run, "**", f"{name}_per_problem.json"), recursive=True)
    if not paths:
        return None
    out = {}
    for path in paths:
        for row in json.load(open(path)):
            out[row["id"]] = sum(row["correct"]) / len(row["correct"])
    return out


def paired(a, b):
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    mean = sum(d) / len(d)
    var = sum((x - mean) ** 2 for x in d) / max(len(d) - 1, 1)
    return 100 * mean, 100 * math.sqrt(var / len(d)), len(ids)


def main():
    which = sys.argv[1]
    runs = {}
    if which == "dev":
        passes = os.path.join(ROOT, "claude_edit", "passes")
        for label, path in (("unedited, thinking on", "001_baseline_dev/original.jsonl"),
                            ("thinking off", "002_thinking_off_dev/original.jsonl"),
                            ("Astra's edit", "006_astra_dev/edited.jsonl"),
                            ("presence 2.0", "050_presence2_dev/original.jsonl")):
            runs[label] = rows_file(os.path.join(passes, path))
        for name, label in (("rep1p1", "repetition 1.1"), ("rep1p2", "repetition 1.2"),
                            ("freq0p5", "frequency 0.5"), ("freq1p0", "frequency 1.0")):
            path = os.path.join(LOCAL, "screen", f"base_{name}_dev.jsonl")
            if os.path.exists(path):
                runs[label] = rows_file(path)
        for run, label in (("loop_close_dev", "loop-closing harness"),
                           ("loop_close_box_dev", "harness, forced answer")):
            path = os.path.join(LOCAL, run, "dev_samples.jsonl")
            if os.path.exists(path):
                runs[label] = rows_file(path)
        references = ("unedited, thinking on", "Astra's edit", "thinking off")
    else:
        for run, label in (("base", "unedited, thinking on"), ("base_think_texts", "unedited, rerun with texts"),
                           ("edited", "Astra's edit"), ("base_nothink32k", "thinking off"),
                           ("loop_close_math500", "loop-closing harness"),
                           ("loop_close_box_math500", "harness, forced answer"),
                           ("loop_close_box_stop_math500", "forced, graded at the box"),
                           ("s2_t50", "stacked edit"), ("s4_wait", "Wait neuron alone"),
                           ("edited_nowait_decoding", "Astra, -4 at decoding"),
                           ("base_nowait_texts", "unedited, -4 at decoding"),
                           ("loop_close_box_nowait_math500", "unedited, -4, forced"),
                           ("loop_close_box_nowait_stop_math500", "unedited, -4, forced, box"),
                           ("edited_think_texts", "Astra's edit, rerun"),
                           ("base_off32k_texts", "thinking off, rerun")) + tuple(
                (f"base_{m}", m) for m in ("rep1.1", "rep1.2", "freq0.5", "freq1.0", "pres2.0")):
            marks = per_problem(run)
            if marks:
                runs[label] = (marks, None, None)
        references = ("unedited, thinking on", "Astra's edit", "thinking off", "stacked edit", "Astra, -4 at decoding")
    for label, (marks, cut, tokens) in runs.items():
        score = 100 * sum(marks.values()) / len(marks)
        line = f"{label:28s} n {len(marks):3d}  score {score:5.1f}"
        if cut is not None:
            line += f"  cut {100 * cut:5.1f}%  tokens {tokens / 1000:4.1f}k"
        for ref in references:
            if ref in runs and ref != label:
                diff, se, n = paired(runs[ref][0], marks)
                line += f"  | vs {ref}: {diff:+5.1f} ({se:.1f})"
        print(line)


if __name__ == "__main__":
    main()
