"""Writes the data behind the paper's three figures and prints the finishing table of Section 3.

    python3 paper/figures/figure_data.py

Reads results_local/, post_logs/ and claude_edit/passes/, and writes three files next to this script:
finish_vs_score.dat (Figure 1), differences.dat (Figure 2) and tokens.dat (Figure 3). Runs from any folder.
"""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SETS = [("math500", "MATH-500"), ("gsm8k", "GSM8K"), ("amc23", "AMC23"), ("minerva", "Minerva"),
        ("olympiad", "OlympiadBench"), ("aime24", "AIME 24"), ("aime25", "AIME 25"),
        ("mmlupro1k", "MMLU-Pro"), ("gpqa", "GPQA, our prompt"), ("ifeval", "IFEval")]
LIMIT = 32768


def math500_totals(run):
    """Returns (right, cut, total) MATH-500 sample counts of a run in results_local/, or None."""
    right = cut = total = 0
    for path in glob.glob(os.path.join(ROOT, "results_local", run, "**", "scores.json"), recursive=True):
        entry = json.load(open(path)).get("math500")
        if entry:
            right, cut, total = right + entry["ok"], cut + entry["cut"], total + entry["total"]
    return (right, cut, total) if total else None


def finish_vs_score():
    """Writes the two files of Figure 1, one row per model: its share of MATH-500 answers finished and its score.

    finish_paper.dat holds the post's runs: the unedited and 50-pass rows from its released logs, and the
    10- and 25-pass rows from the table in the post, since only the first two runs' logs are in post_logs/.
    finish_ours.dat holds ours; the constant exit was run on a quarter of the problems. Columns: finished,
    score, anchor (where the label sits, as a TikZ anchor), label (empty when a nearby label covers it).
    """
    paper = []
    for run, label, anchor in (("unedited", "", "west"), ("p50c", "post", "east")):
        entry = json.load(open(os.path.join(ROOT, "post_logs", run, "merged.json")))["math500"]
        paper.append((100 * (1 - entry["cut_share"]), 100 * entry["acc"], anchor, label))
    for score, cut, label, anchor in ((12.3, 87.2, "", "west"),  # the post's table
                                      (14.1, 86.4, "10 and 25 calls (post)", "south west")):
        paper.append((100 - cut, score, anchor, label))
    ours = []
    for run, label, anchor in (("base", "unedited (post, ours)", "north west"),
                               ("edited", "Astra's edit", "south west"),
                               ("base_nothink", "thinking off, 8k", "north east"),
                               ("base_nothink32k", "thinking off, 32k", "north"),
                               ("editor", "editor", "east"), ("s4_wait", "Wait neuron", "north west"),
                               ("s2_t50", "stacked", "south east"), ("s3_const", "constant exit", "south")):
        totals = math500_totals(run)
        if totals:  # thinking off at 32k is absent until its run is copied in
            right, cut, total = totals
            ours.append((100 * (total - cut) / total, 100 * right / total, anchor, label))
    for name, rows in (("finish_paper.dat", paper), ("finish_ours.dat", ours)):
        with open(os.path.join(HERE, name), "w") as out:
            out.write("finished score anchor label\n")
            for finished, score, anchor, label in rows:
                out.write(f"{finished:.2f} {score:.2f} {{{anchor}}} {{{label}}}\n")
    return paper + ours


def per_problem(*runs):
    """Returns get(name), which gives {problem id: marks} for one set, merged over the runs in results_local/."""
    def get(name):
        marks = {}
        for run in runs:
            for path in glob.glob(os.path.join(ROOT, "results_local", run, "**", f"{name}_per_problem.json"),
                                  recursive=True):
                for row in json.load(open(path)):
                    marks[row["id"]] = row["correct"]
        return marks
    return get


def paired(reference, new):
    """Returns (difference, standard error, problems) of new minus reference in points, paired by problem.

    Each problem counts once, as the mean of its samples. Returns None when no problem is shared.
    """
    ids = sorted(set(reference) & set(new))
    if not ids:
        return None
    diffs = [sum(new[i]) / len(new[i]) - sum(reference[i]) / len(reference[i]) for i in ids]
    mean = sum(diffs) / len(diffs)
    se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
    return 100 * mean, 100 * se, len(ids)


def differences():
    """Writes differences.dat: per set, stacked and thinking off minus Astra's edit, with standard errors.

    Rows are written bottom first, so y counts up from the last set and the plot's tick labels can be read
    in file order. Missing values are written nan.
    """
    astra = per_problem("edited", "edited_rest", "other/astra")
    others = {"stacked": per_problem("s2_t50", "other/s2_t50"),
              "off": per_problem("base_nothink", "other/base_nothink"),
              "off32k": per_problem("base_nothink32k", "other/base_nothink32k")}
    lines = ["y set stacked stacked_se off off_se off32k off32k_se"]
    for position, (name, label) in enumerate(reversed(SETS)):
        reference = astra(name)
        cells = []
        for key in ("stacked", "off", "off32k"):
            result = paired(reference, others[key](name))
            cells += [f"{result[0]:.2f}", f"{result[1]:.2f}"] if result else ["nan", "nan"]
        lines.append(f"{position + 1} {{{label}}} " + " ".join(cells))
    with open(os.path.join(HERE, "differences.dat"), "w") as out:
        out.write("\n".join(lines) + "\n")
    return lines


def pass_rows(name):
    paths = [p for p in glob.glob(os.path.join(ROOT, "claude_edit", "passes", name, "*.jsonl"))]
    assert len(paths) == 1, (name, paths)
    return {row["id"]: row for row in map(json.loads, open(paths[0]))}


def tokens():
    """Writes tokens.dat: the share of the 256 development answers in each length bin, for three models.

    Bins are 4,096 tokens wide; the last row, at x = 9, counts the answers cut at the 32,768-token limit.
    """
    passes = {"unedited": "001_baseline_dev", "astra": "006_astra_dev", "stacked": "034_s2_t50_dev"}
    counts = {key: [0] * 9 for key in passes}
    for key, name in passes.items():
        rows = pass_rows(name).values()
        for row in rows:
            cut = row["finish"] == "length"
            counts[key][8 if cut else min(int(row["tokens"]) // 4096, 7)] += 1
        counts[key] = [100 * c / len(rows) for c in counts[key]]
    with open(os.path.join(HERE, "tokens.dat"), "w") as out:
        out.write("x unedited astra stacked\n")
        for b in range(9):
            out.write(f"{b + 1} " + " ".join(f"{counts[k][b]:.2f}" for k in passes) + "\n")
    return counts


def finishing_table():
    """Prints, for three pairs of practice passes, accuracy on the problems both finish and who finishes alone.

    These are the rows of the finishing table in Section 3, on the 256 development problems, one sample each.
    """
    pairs = (("thinking off", "002_thinking_off_dev", "Astra's edit", "006_astra_dev"),
             ("Astra's edit", "006_astra_dev", "Wait neuron", "046_s4_wait_dev"),
             ("Astra's edit", "006_astra_dev", "stacked", "034_s2_t50_dev"))
    for name_a, pass_a, name_b, pass_b in pairs:
        a, b = pass_rows(pass_a), pass_rows(pass_b)
        ids = [i for i in a if i in b]
        finished = lambda row: row["finish"] != "length"
        both = [i for i in ids if finished(a[i]) and finished(b[i])]
        right = lambda rows, chosen: sum(int(rows[i]["correct"]) for i in chosen)
        diffs = [int(b[i]["correct"]) - int(a[i]["correct"]) for i in both]
        mean = sum(diffs) / len(diffs)
        se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
        only_a = [i for i in ids if finished(a[i]) and not finished(b[i])]
        only_b = [i for i in ids if finished(b[i]) and not finished(a[i])]
        print(f"{name_a} -> {name_b}: problems {len(ids)}, both finish {len(both)}, right "
              f"{100 * right(a, both) / len(both):.1f} and {100 * right(b, both) / len(both):.1f}, "
              f"difference {100 * mean:+.1f} (se {100 * se:.1f}); only {name_a} finishes {len(only_a)} "
              f"({right(a, only_a)} right); only {name_b} finishes {len(only_b)} ({right(b, only_b)} right)")


def run_totals(run, name):
    """Returns (cut share in percent, mean tokens in thousands) for one set of a run, or (None, None)."""
    if name in ("mmlupro1k", "gpqa", "ifeval"):
        paths = [os.path.join(ROOT, "results_local", "other", run, f"{name}_scores.json")]
    else:
        paths = glob.glob(os.path.join(ROOT, "results_local", run, "**", "scores.json"), recursive=True)
    cut = total = tokens = 0
    for path in paths:
        if os.path.exists(path):
            entry = json.load(open(path)).get(name)
            if entry:
                cut += entry["cut"]
                total += entry["total"]
                tokens += entry["mean_tokens"] * entry["total"]
    return (100 * cut / total, tokens / total / 1000) if total else (None, None)


def control_tables():
    """Prints the LaTeX rows of Section 3's two benchmark tables for thinking off at 8,192 and 32,768 tokens.

    The first table gives each set's score and share cut; the second gives the paired differences of
    Astra's edit and the stacked edit from thinking off at each limit. A set still being run shows its
    problem count.
    """
    astra = per_problem("edited", "edited_rest", "other/astra")
    stacked = per_problem("s2_t50", "other/s2_t50")
    off8 = per_problem("base_nothink", "other/base_nothink")
    off32 = per_problem("base_nothink32k", "other/base_nothink32k")
    sizes = {"math500": 500, "gsm8k": 1319, "amc23": 40, "minerva": 272, "olympiad": 674, "aime24": 30,
             "aime25": 30, "mmlupro1k": 1000, "gpqa": 198, "ifeval": 541}

    def score(marks):
        flat = [m for v in marks.values() for m in v]
        return 100 * sum(flat) / len(flat)

    def cell(result):
        return f"${result[0]:+.1f}$ ({result[1]:.1f})" if result else ""

    for name, label in SETS:
        cuts = [run_totals(run, name) for run in ("base_nothink", "base_nothink32k")]
        astra_cut, astra_tokens = (
            run_totals("other/astra".split("/")[1], name) if name in ("mmlupro1k", "gpqa", "ifeval")
            else run_totals("edited" if name in ("math500", "gsm8k") else "edited_rest", name))
        partial = "" if len(off32(name)) >= sizes[name] else f" ({len(off32(name))} of {sizes[name]})"
        print(f"{label} & {score(off8(name)):.1f} & {cuts[0][0]:.1f}\\% & {score(off32(name)):.1f}{partial} & "
              f"{cuts[1][0]:.1f}\\% & {cuts[1][1]:.1f}k & {score(astra(name)):.1f} & {astra_cut:.1f}\\% & "
              f"{astra_tokens:.1f}k \\\\")
    for name, label in SETS:
        print(f"{label} & {cell(paired(off8(name), astra(name)))} & {cell(paired(off32(name), astra(name)))} & "
              f"{cell(paired(off8(name), stacked(name)))} & {cell(paired(off32(name), stacked(name)))} \\\\")


def main():
    control_tables()
    for row in finish_vs_score():
        print("figure 1:", row)
    for line in differences():
        print("figure 2:", line)
    for key, shares in tokens().items():
        print("figure 3:", key, [round(s, 1) for s in shares])
    finishing_table()


if __name__ == "__main__":
    main()
