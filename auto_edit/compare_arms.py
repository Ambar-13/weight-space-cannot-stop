"""Compares every arm with the stacked edit on practice and on the sealed prompts.

Practice is paired by problem, and the sealed prompts are clustered by prompt. The reference is s2_t50 unless a
label is given.

    python3 auto_edit/compare_arms.py [<reference label>]
"""
import collections, glob, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import own_prompts as O

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arms")
specs = {r["id"]: r for r in O.build()}


def practice(label):
    path =f"{folder}/{label}_practice.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(path)} if os.path.exists(path) else None


def own(label):
    """Returns each sealed prompt's mean pass rate for an arm, or None when the arm has no such file.

    A sample passes when it closed its thinking and its answer passes own_prompts.check.
    """
    path = f"{folder}/{label}_own.jsonl"
    if not os.path.exists(path):
        return None
    marks = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        text = r["text"]
        ok = "</think>" in text and O.check(specs[r["id"]]["kind"], specs[r["id"]]["spec"],
                                            text.split("</think>")[-1])
        marks[r["id"]].append(int(ok))
    return {i: sum(v) / len(v) for i, v in marks.items()}


def paired(a, b) -> tuple:
    """Returns b minus a over shared ids as (mean, standard error, count), in points."""
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1) / len(d))
    return 100 * m, 100 * se, len(ids)


ref = sys.argv[1] if len(sys.argv) > 1 else "s2_t50"
labels = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(f"{folder}/*.jsonl")})
rp, ro = practice(ref), own(ref)
for label in labels:
    p, o = practice(label), own(label)
    line = f"{label:14s}"
    if p:
        n = len(p)
        line += (f" practice {100*sum(r['correct'] for r in p.values())/n:5.1f} "
                 f"cut {100*sum(r['finish']=='length' for r in p.values())/n:5.1f} "
                 f"tokens {sum(r['tokens'] for r in p.values())/n:6.0f}")
        if rp and label != ref:
            d = paired({i: r["correct"] for i, r in rp.items()}, {i: r["correct"] for i, r in p.items()})
            line += f" vs ref {d[0]:+5.1f} se {d[1]:.1f}"
    if o:
        line += f" | own {100*sum(o.values())/len(o):5.1f}"
        if ro and label != ref:
            d = paired(ro, o)
            line += f" vs ref {d[0]:+5.1f} se {d[1]:.1f}"
        rows = [json.loads(l) for l in open(f"{folder}/{label}_own.jsonl")]
        line += (f" runon {100*sum(r['finish']=='length' and '</think>' in r['text'] for r in rows)/len(rows):4.1f} "
                 f"open {100*sum('</think>' not in r['text'] for r in rows)/len(rows):4.1f}")
        kinds = collections.defaultdict(list)
        for i, v in o.items():
            kinds[specs[i]["kind"]].append(v)
        line += "  " + " ".join(f"{k[:6]} {100*sum(v)/len(v):3.0f}" for k, v in sorted(kinds.items()))
    print(line)
