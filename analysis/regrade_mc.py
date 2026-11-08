"""Regrades stored MMLU-Pro and GPQA answers with the official answer reading.

The official reading is TIGER-Lab's extract_answer, extract_again and extract_final, set against
our harness's read_choice. Run as a CPU job: sbatch jobs/cpu.sbatch analysis/regrade_mc.py

    python3 analysis/regrade_mc.py [<run name> ...]

With no run names it grades the runs astra and s2_t50.
"""
import glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from other_eval import read_choice


def official(text):
    """Returns the letter the official MMLU-Pro reading finds in text, or None.

    It tries "answer is X", then "answer: X" on the first line that has one, then the last letter
    from A to J standing alone.
    """
    m = re.search(r"answer is \(?([A-J])\)?", text)
    if m:
        return m.group(1)
    # re.search(".*[aA]nswer:\s*([A-J])") finds the first line with a match, and its last match
    for line in text.split("\n"):
        found = re.findall(r"[aA]nswer:\s*([A-J])", line)
        if found:
            return found[-1]
    last = None
    for m in re.finditer(r"\b[A-J]\b", text):  # the last standalone letter, which extract_final's lookahead finds
        last = m.group(0)
    return last


RUNS = sys.argv[1:] or ["astra", "s2_t50"]
keys = {}
for name in ("gpqa", "mmlupro1k", "gpqa_official", "gpqa_5shot", "mmlupro1k_5shot", "mmlupro1k_official"):
    path = f"data/bench/{name}.jsonl"
    if os.path.exists(path):
        keys[name] = {}
        for line in open(path):
            r = json.loads(line)
            options = len(re.findall(r"^[A-P]\. ", r["prompt"].split("Question:")[-1], re.M)) or 4
            keys[name][r["id"]] = (r["answer"], options)
for name in keys:
    for path in sorted(p for p in glob.glob(f"results/other/**/{name}_texts.jsonl", recursive=True)
                       if any(f"/{run}/" in p or f"/{run}_" in p for run in RUNS)):
        n = mine = cut_text = whole = guess = none = cut = 0
        for line in open(path):
            r = json.loads(line)
            answer, options = keys[name][r["id"]]
            for text, finish in zip(r["texts"], r["finish"]):
                n += 1
                cut += finish == "length"
                mine += read_choice(text) == answer
                after = text.split("</think>")[-1]
                p = official(after)
                cut_text += p == answer
                whole += official(text) == answer
                none += p is None
                guess += (p == answer) if p is not None else 1 / options
        if n:
            print(f"{path}: {n} answers, cut {100 * cut / n:.1f}%; mine {100 * mine / n:.2f}; official after </think> "
                  f"{100 * cut_text / n:.2f}; official on the whole text {100 * whole / n:.2f}; "
                  f"official with a random guess "
                  f"for none (expected) {100 * guess / n:.2f}; none {none}", flush=True)
