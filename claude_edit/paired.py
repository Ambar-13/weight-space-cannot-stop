"""Paired differences between two runs, problem by problem, in points with a standard error.

    python3 claude_edit/paired.py rows <a rows file> <b rows file>
    python3 claude_edit/paired.py bench <run a> <run b> <set> ...
    python3 claude_edit/paired.py pooled <set> <run a dirs,...> <run b dirs,...>

rows compares two practice passes, which hold one answer per problem. bench compares two
benchmark runs under results/ on each set named, taking a problem's mean mark over its samples.
pooled does the same for one set with every sample pooled across the comma-separated result
folders, which is how runs at two seeds are combined.
"""
import glob, json, math, sys


def rows(a_path, b_path):
    a, b = ({json.loads(l)["id"]: json.loads(l) for l in open(path)} for path in (a_path, b_path))
    ids = sorted(set(a) & set(b))
    d = [b[i]["correct"] - a[i]["correct"] for i in ids]
    mean = sum(d) / len(d)
    var = sum((x - mean) ** 2 for x in d) / (len(d) - 1)
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    print(f"{b_path.split('/')[-2]} minus {a_path.split('/')[-2]}: {100*mean:+.1f} points, "
          f"se {100*math.sqrt(var/len(d)):.1f}, wrong to right {up}, right to wrong {down}, "
          f"n {len(d)}")


def mean_marks(run, name):
    """Returns {id: mean mark} for one set of a run; a repeated id keeps the file read last."""
    out = {}
    for path in glob.glob(f"results/{run}/**/{name}_per_problem.json", recursive=True):
        for row in json.load(open(path)):
            marks = row.get("correct", row.get("c", row.get("marks")))
            out[row["id"]] = sum(marks) / len(marks)
    return out


def bench(a_run, b_run, names):
    for name in names:
        a, b = mean_marks(a_run, name), mean_marks(b_run, name)
        ids = sorted(set(a) & set(b))
        if not ids:
            print(name, "no shared problems", len(a), len(b))
            continue
        d = [b[i] - a[i] for i in ids]
        mean = sum(d) / len(d)
        var = sum((x - mean) ** 2 for x in d) / max(len(d) - 1, 1)
        print(f"{name:10s} n {len(ids):4d}  {a_run} {100*sum(a[i] for i in ids)/len(ids):5.1f}  "
              f"{b_run} {100*sum(b[i] for i in ids)/len(ids):5.1f}  "
              f"difference {100*mean:+5.1f} se {100*math.sqrt(var/len(d)):.1f}")


def all_marks(dirs, name):
    """Returns {id: every mark} for one set, over the comma-separated result folders."""
    marks = {}
    for d in dirs.split(","):
        for path in glob.glob(f"{d}/**/{name}_per_problem.json", recursive=True):
            for row in json.load(open(path)):
                marks.setdefault(row["id"], []).extend(row["correct"])
    return marks


def pooled(name, a_dirs, b_dirs):
    a, b = all_marks(a_dirs, name), all_marks(b_dirs, name)
    ids = sorted(set(a) & set(b))
    d = [sum(b[i]) / len(b[i]) - sum(a[i]) / len(a[i]) for i in ids]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1) / len(d))
    sa = sorted({len(a[i]) for i in ids})
    sb = sorted({len(b[i]) for i in ids})
    print(f"{name:8s} n {len(ids):4d}  samples a {sa} b {sb}  "
          f"a {100*sum(sum(a[i])/len(a[i]) for i in ids)/len(ids):5.1f}  "
          f"b {100*sum(sum(b[i])/len(b[i]) for i in ids)/len(ids):5.1f}  "
          f"b minus a {100*m:+5.1f} se {100*se:.1f}")


if __name__ == "__main__":
    kind, args = sys.argv[1], sys.argv[2:]
    if kind == "rows":
        rows(args[0], args[1])
    elif kind == "bench":
        bench(args[0], args[1], args[2:])
    elif kind == "pooled":
        pooled(args[0], args[1], args[2])
    else:
        sys.exit(f"the first argument must be rows, bench or pooled, is {kind}.")
