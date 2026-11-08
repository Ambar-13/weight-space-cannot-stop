"""Prints the GPQA and MMLU-Pro gap tables for Astra's edit.

Our own zero-shot prompt against the official MMLU-Pro prompt, with the post's runs beside them.
Needs the results/ folder the jobs wrote.

    python3 analysis/gpqa_gap_tables.py
"""
import glob, json, math, os


def marks(folder, name):
    """Returns {problem id: marks} from every per-problem file of one set under folder."""
    out = {}
    for path in sorted(glob.glob(f"{folder}/**/{name}_per_problem.json", recursive=True)):
        for row in json.load(open(path)):
            out.setdefault(row["id"], []).extend(int(x) for x in row["correct"])
    return out


def summary(folder, name) -> tuple:
    """Returns (answers, cut, tokens) for one set, summed over the score files under folder."""
    n = cut = tokens = 0
    for path in (sorted(glob.glob(f"{folder}/**/{name}_scores.json", recursive=True))
                 + sorted(glob.glob(f"{folder}/**/scores.json", recursive=True))):
        s = json.load(open(path)).get(name)
        if s:
            n += s["total"]; cut += s["cut"]; tokens += s["tokens_sum"]
    return n, cut, tokens


def paired(a, b) -> str:
    """Returns b minus a over the shared ids as text: the mean in points, its standard error and the count."""
    ids = sorted(set(a) & set(b))
    d = [sum(b[i]) / len(b[i]) - sum(a[i]) / len(a[i]) for i in ids]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    return f"{100 * m:+.1f} (se {100 * se:.1f}, n {len(ids)})"


def line(label, m, folder, name) -> None:
    """Prints one accuracy line, with the share cut and mean tokens when the score files give them."""
    flat =[x for v in m.values() for x in v]
    n, cut, tokens = summary(folder, name)
    tail = f", cut {100 * cut / n:.1f}%, mean tokens {tokens / n:,.0f}" if n else ""
    print(f"  {label}: {len(m)} problems, {len(flat)} answers, accuracy {100 * sum(flat) / len(flat):.1f}{tail}")


print("== MMLU-Pro, the post's 1,000 questions, Astra's model")
post = {}
# copies of the post's own per-problem files for this run
for path in sorted(glob.glob("upstream/ids/mmlupro1k_s*of5.json")):
    for row in json.load(open(path)):
        post.setdefault(row["id"], []).extend(int(x) for x in row["correct"])
print("  (the post's run: cut 0.5%, mean tokens 7,559, from post_logs/p50c/merged.json)")
zero = marks("results/other/astra", "mmlupro1k")
five = marks("results/other/astra_5shot", "mmlupro1k_5shot")
noex = marks("results/other/astra_official", "mmlupro1k_official")
for label, m, folder, name in (("post's run", post, "post_logs/p50c/parts", "mmlupro1k"),
                               ("mine, zero-shot", zero, "results/other/astra", "mmlupro1k"),
                               ("mine, official format, no examples", noex,
                                "results/other/astra_official", "mmlupro1k_official"),
                               ("mine, official 5-shot", five, "results/other/astra_5shot", "mmlupro1k_5shot")):
    if m:
        line(label, m, folder, name)
if five:
    print(f"  5-shot minus zero-shot {paired(zero, five)}; post minus zero-shot {paired(zero, post)}; "
          f"post minus 5-shot {paired(five, post)}")
if noex:
    print(f"  no examples minus zero-shot {paired(zero, noex)}; post minus no examples {paired(noex, post)}")
for label, m in (("zero-shot", zero), ("no examples", noex), ("5-shot", five)):
    if m:
        ids = sorted(set(m) & set(post))
        same = sum(m[i][0] == post[i][0] for i in ids)
        print(f"  {label} agrees with the post's mark on {same} of {len(ids)} questions")

print("== GPQA Diamond, Astra's model (the post's question ids differ, so no pairing with the post)")
for label, folder, name in (("mine, zero-shot", "results/other/astra", "gpqa"),
                            ("mine, official format, no examples", "results/other/astra_official", "gpqa_official"),
                            ("mine, official format, 5 examples", "results/other/astra_5shot", "gpqa_5shot")):
    m = marks(folder, name)
    if m:
        line(label, m, folder, name)
base = marks("results/other/astra", "gpqa")
for label, folder, name in (("official format, no examples", "results/other/astra_official", "gpqa_official"),
                            ("official format, 5 examples", "results/other/astra_5shot", "gpqa_5shot")):
    m = marks(folder, name)
    if m:
        print(f"  {label} minus zero-shot {paired(base, m)}")
