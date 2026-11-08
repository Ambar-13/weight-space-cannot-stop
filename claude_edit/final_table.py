"""Prints the paper's benchmark table from results_local/ and post_logs/.

    python3 claude_edit/final_table.py
    python3 claude_edit/final_table.py post

With no argument it prints the table, with paired differences where two runs share problems.
post compares our runs with the post's own run of Astra's edit, problem by problem: first the
stacked edit, then our run of Astra's edit.
"""
import glob, json, math, sys

NAMES = {"math500": "MATH-500", "gsm8k": "GSM8K", "amc23": "AMC23", "minerva": "Minerva",
         "olympiad": "OlympiadBench", "aime24": "AIME 24", "aime25": "AIME 25",
         "mmlupro1k": "MMLU-Pro", "gpqa": "GPQA", "ifeval": "IFEval"}


def ours(*runs):
    """Returns get(name), which gives {id: marks} for one set, merged over the runs in results_local/."""
    def get(name):
        out = {}
        for run in runs:
            for path in glob.glob(f"results_local/{run}/**/{name}_per_problem.json", recursive=True):
                for row in json.load(open(path)):
                    out[row["id"]] = row["correct"]
        return out
    return get


def post(run, name):
    """Returns {id: marks} for one set of a run in the post's logs."""
    out = {}
    for path in glob.glob(f"post_logs/{run}/parts/{name}_s*/{name}_per_problem.json"):
        for row in json.load(open(path)):
            out[row["id"]] = row["correct"]
    return out


def mean(v):
    return sum(v) / len(v)


def difference(a, b):
    """Returns the shared ids, the mean of b minus a per problem, and its standard error."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return ids, 0.0, 0.0
    d = [mean(b[i]) - mean(a[i]) for i in ids]
    m = mean(d)
    return ids, m, math.sqrt(sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1) / len(d))


def score(get, name, size):
    """Returns (text, marks) for one set: its accuracy in percent, or 'not run'.

    The text adds the count when fewer than size problems have marks.
    """
    marks = get(name)
    if not marks:
        return "not run", {}
    flat = [x for v in marks.values() for x in v]
    note = "" if len(marks) >= size else f" ({len(marks)} of {size})"
    return f"{100*sum(flat)/len(flat):.1f}{note}", marks


def paired(a, b):
    ids, m, se = difference(a, b)
    return f"{100*m:+.1f} ({100*se:.1f})" if ids else ""


def table():
    post_base = json.load(open("post_logs/unedited/merged.json"))
    post_astra = json.load(open("post_logs/p50c/merged.json"))
    astra = ours("edited", "edited_rest", "other/astra")
    stacked = ours("s2_t50", "other/s2_t50")
    off = ours("base_nothink32k", "other/base_nothink32k")  # thinking off at the edit's 32,768-token limit
    wait = ours("s4_wait", "other/s4_wait")
    editor = ours("editor", "other/editor")
    print("| Benchmark | Base (post) | Astra (post) | Astra (our run) | Thinking off (32,768) | Editor | "
          "Astra + Wait neuron | Stacked | Stacked minus Astra (se) | Editor minus Astra (se) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, label in NAMES.items():
        size = len(post("p50c", name)) or 198  # GPQA's marks are not in the post's logs; it has 198 questions
        sa, ra = score(astra, name, size)
        so, _ = score(off, name, size)
        sw, _ = score(wait, name, size)
        se, re_ = score(editor, name, size)
        ss, rs = score(stacked, name, size)
        print(f"| {label} | {100*post_base[name]['acc']:.1f} | {100*post_astra[name]['acc']:.1f} | "
              f"{sa} | {so} | {se} | {sw} | {ss} | {paired(ra, rs)} | {paired(ra, re_)} |")


def against_post():
    runs = (("the post's Astra vs stacked", ours("s2_t50", "other/s2_t50")),
            ("the post's Astra vs our Astra", ours("edited", "other/astra", "edited_rest")))
    for label, get in runs:
        for name in NAMES:
            a, b = post("p50c", name), get(name)
            ids, m, se = difference(a, b)
            if not ids:
                print(f"{name:10s} {label}: no shared problems ({len(a)}, {len(b)})")
                continue
            print(f"{name:10s} {label}: n {len(ids):4d}  "
                  f"a {100*mean([mean(a[i]) for i in ids]):5.1f}  "
                  f"b {100*mean([mean(b[i]) for i in ids]):5.1f}  "
                  f"b minus a {100*m:+5.1f} se {100*se:.1f}")


if __name__ == "__main__":
    against_post() if sys.argv[1:] == ["post"] else table()
