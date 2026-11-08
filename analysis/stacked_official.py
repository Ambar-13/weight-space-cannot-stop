"""Compares the stacked edit with Astra's on GPQA Diamond, paired by question.

The comparison is in the official MMLU-Pro format with no worked examples, with our own prompt
beside it. Every run here is 4 answers per question at seed 0. Run as a CPU job from the project
root: sbatch jobs/cpu.sbatch analysis/stacked_official.py

    python3 analysis/stacked_official.py
"""
import glob, json, math, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from other_eval import read_choice

RUNS = {  # name: (folder, question set)
    "Astra, our prompt": ("results/other/astra", "gpqa"),
    "stacked, our prompt": ("results/other/s2_t50", "gpqa"),
    "Astra, official format": ("results/other/astra_official", "gpqa_official"),
    "stacked, official format": ("results/other/s2_t50_official", "gpqa_official"),
}


def official(text):
    """Returns the letter the official MMLU-Pro reading finds in text, or None (as in regrade_mc.py)."""
    m = re.search(r"answer is \(?([A-J])\)?", text)
    if m:
        return m.group(1)
    for line in text.split("\n"):
        found = re.findall(r"[aA]nswer:\s*([A-J])", line)
        if found:
            return found[-1]
    last = None
    for m in re.finditer(r"\b[A-J]\b", text):
        last = m.group(0)
    return last


def load(folder, name) -> tuple:
    """Returns the answers, stored marks and score entries of one run.

    answers maps each question id to one 5-tuple of 0/1 flags per answer: right by read_choice,
    right by the official reading, cut at the limit, cut with the last 20,000 characters all blank
    space, and cut with 5 or more "Wait" in its last 20,000 characters.
    """
    key = {}
    for line in open(f"data/bench/{name}.jsonl"):
        r = json.loads(line)
        key[r["id"]] = r["answer"]
    answers = {}
    for path in sorted(glob.glob(f"{folder}/**/{name}_texts.jsonl", recursive=True)):
        for line in open(path):
            r = json.loads(line)
            assert r["id"] not in answers, f"{r['id']} twice in {folder}"
            rows = []
            for text, finish in zip(r["texts"], r["finish"]):
                right = key[r["id"]]
                tail = text[-20000:]
                cut = finish == "length"
                blank = cut and not tail.strip()
                wait = cut and not blank and len(re.findall(r"\bWait\b", tail)) >= 5
                rows.append((int(read_choice(text) == right), int(official(text.split("</think>")[-1]) == right),
                             int(cut), int(blank), int(wait)))
            answers[r["id"]] = rows
    stored = {}
    for path in sorted(glob.glob(f"{folder}/**/{name}_per_problem.json", recursive=True)):
        for r in json.load(open(path)):
            stored[r["id"]] = r["correct"]
    scores = [json.load(open(p))[name] for p in sorted(glob.glob(f"{folder}/**/{name}_scores.json", recursive=True))]
    return answers, stored, scores


def share(answers, ids, field: int) -> dict:
    return {i: sum(a[field] for a in answers[i]) / len(answers[i]) for i in ids}


def paired(label: str, a, b, ids) -> tuple:
    """Prints b minus a over the questions in points, and returns the mean and its standard error."""
    d = [b[i] - a[i] for i in ids]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else float("nan")
    z = m / se if se else float("nan")
    print(f"  {label}: {100 * m:+.2f} (se {100 * se:.2f}, z {z:.2f}, n {len(d)})")
    return m, se


data = {name: load(*where) for name, where in RUNS.items()}
ids = sorted(data["Astra, official format"][0])
print("== Checks")
for name, (answers, stored, scores) in data.items():
    counts = sorted({len(v) for v in answers.values()})
    same = all([a[0] for a in answers[i]] == stored.get(i) for i in answers)
    total = sum(s["total"] for s in scores)
    print(f"  {name}: {len(answers)} questions, answers per question {counts}, same question ids as Astra official "
          f"{sorted(answers) == ids}, stored marks match a fresh read {same}, score files {len(scores)} with {total} "
          f"answers, samples {sorted({s['samples'] for s in scores})}, "
          f"seed {sorted({s.get('seed', 0) for s in scores})}, "
          f"generation seconds {[s.get('s') for s in scores]}")
    assert len(answers) == 198 and counts == [4] and sorted(answers) == ids and same and total == 792

print("== Each run (accuracy by read_choice; by the official reading; cut at the limit; among the cut, blank or Wait)")
for name, (answers, stored, scores) in data.items():
    flat = [a for i in ids for a in answers[i]]
    n = len(flat)
    cut = sum(a[2] for a in flat)
    tokens = sum(s["tokens_sum"] for s in scores) / sum(s["total"] for s in scores)
    print(f"  {name}: {100 * sum(a[0] for a in flat) / n:.2f}; official {100 * sum(a[1] for a in flat) / n:.2f}; "
          f"cut {100 * cut / n:.1f}% ({cut} of {n}); blank {sum(a[3] for a in flat)}, Wait {sum(a[4] for a in flat)}; "
          f"mean tokens {tokens:,.0f}")

acc = {name: share(answers, ids, 0) for name, (answers, stored, scores) in data.items()}
off = {name: share(answers, ids, 1) for name, (answers, stored, scores) in data.items()}
print("== Stacked minus Astra, paired by question")
m, se = paired("official format, read_choice (the decision number)", acc["Astra, official format"],
               acc["stacked, official format"], ids)
paired("official format, official reading", off["Astra, official format"], off["stacked, official format"], ids)
paired("our prompt, read_choice", acc["Astra, our prompt"], acc["stacked, our prompt"], ids)
paired("our prompt, official reading", off["Astra, our prompt"], off["stacked, our prompt"], ids)
gap_official = {i: acc["stacked, official format"][i] - acc["Astra, official format"][i] for i in ids}
gap_ours = {i: acc["stacked, our prompt"][i] - acc["Astra, our prompt"][i] for i in ids}
paired("the official-format edge minus our-prompt edge", gap_ours, gap_official, ids)

print("== What the official format adds to each model, paired by question")
paired("Astra", acc["Astra, our prompt"], acc["Astra, official format"], ids)
paired("stacked", acc["stacked, our prompt"], acc["stacked, official format"], ids)

print("== Stacked minus Astra, split by whether Astra's 4 answers all finished in that format")
for fmt in ("official format", "our prompt"):
    cut = share(data[f"Astra, {fmt}"][0], ids, 2)
    for label, group in (("all 4 finished", [i for i in ids if cut[i] == 0]),
                         ("at least 1 cut", [i for i in ids if cut[i] > 0])):
        paired(f"{fmt}, {label}", acc[f"Astra, {fmt}"], acc[f"stacked, {fmt}"], group)

if m > 2 * se:
    verdict = "survives: more than 2 se above 0"
elif m < -2 * se:
    verdict = "reverses: more than 2 se below 0"
else:
    verdict = "not shown in the official format at 4 samples"
print(f"== Rule fixed before the run (evidence/preregistered.md, entry 2026-11-08 21:25): {verdict}")
