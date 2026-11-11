"""Grades the answers that reasoning states before it runs out of tokens.

    python3 analysis/last_candidate.py <texts> <dev|math500> <out json>

<texts> is a JSONL file of stored thinking-on answers, or a folder whose *_texts.jsonl files hold them, with id,
sample, finish and text. The post's grader reads the last box after the last </think>; in a cut answer, which never
wrote </think>, that is the last box anywhere in it.

This script reads every candidate answer the reasoning states, in order of position: each box, each "the answer is
X", "answer: X" and their kin (solution, result, seems to be, ...), and the right-hand side of the last "=" on a line
that opens with So, Thus, Therefore or Hence. For each answer it grades with the post's checker: the last box (the
grader's own reading); the last candidate of any kind; the last candidate before the loop begins
(claude_edit/failures.onset, cut answers only); and whether any of the last 10 distinct candidates is right, which
is a ceiling and not a score.

The reader is checked first on answers that closed their reasoning: how often the last candidate inside the
reasoning is the same answer as the final box, and how often the two are both right or both wrong. Prints and
writes a summary for cut and finished answers.
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "claude_edit"))
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402
import failures  # noqa: E402

ANSWER_IS = re.compile(r"(?:answer|solution|result|decision|proceed with|go with)\s*"
                       r"(?:seems to be|should be|would be|will be|must be|is|:|=|with)?\s*([^\n]{1,80})",
                       re.IGNORECASE)
CONCLUDES = re.compile(r"^[\s*#>-]*(?:So|Thus|Therefore|Hence|Total|Sum|Final)\b[^\n]*?[=:]\s*([^\n=:]{1,80})$",
                       re.MULTILINE)


def clean(value):
    """Returns a stated answer without the math delimiters and words around it, or None if it does not look like one.

    An answer has a digit or a backslash in it, or is a choice letter A to E; one that ends in a question mark is a
    question. Thousands separators are dropped, so that 48,000 is not read as a pair.
    """
    value = value.replace("\\$", "").strip().strip("*").strip()
    for start in ("$$", "$", "\\(", "\\["):
        if value.startswith(start):
            value = value[len(start):]
    for stop in ("$", "\\)", "\\]", " because", " since", " which", ", ", ". ", " (", " -"):
        if stop in value:
            value = value[:value.index(stop)]
    value = value.strip().rstrip(".,;:!").strip().strip("*").strip()
    if value.endswith("?") or not (re.search(r"[\d\\]", value) or re.fullmatch(r"\(?[A-E]\)?", value)):
        return None
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", value):
        value = value.replace(",", "")
    return value if len(value) <= 60 else None


def candidates(text):
    """Returns (position, value, kind) for every answer the text states, in order of position."""
    found = {}
    for m in Q._BOX_FORMS.finditer(text):
        value = Q._box_at(text, m.start())
        if value:
            found[m.start()] = (m.start(), value, "box")
    for pattern in (ANSWER_IS, CONCLUDES):
        for m in pattern.finditer(text):
            value = clean(m.group(1))
            if value and "\\boxed" not in value and m.start(1) not in found:
                found[m.start(1)] = (m.start(1), value, "stated")
    return sorted(found.values())


def stored(path):
    files = (sorted(glob.glob(os.path.join(path, "**", "*_texts.jsonl"), recursive=True))
             if os.path.isdir(path) else [path])
    return [json.loads(line) for file in files for line in open(file)]


def problems(name):
    if name == "dev":
        rows = {}
        for path in glob.glob(os.path.join(ROOT, "practice", "*.jsonl")):
            for line in open(path):
                row = json.loads(line)
                rows[row["id"]] = row
        return rows
    return {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "data", "bench", f"{name}.jsonl")))}


def share(rows, key):
    rows = [r for r in rows if r.get(key) is not None]
    return {"n": len(rows), "right": sum(r[key] for r in rows),
            "share": round(sum(r[key] for r in rows) / len(rows), 4) if rows else None}


def main():
    texts, name, out = sys.argv[1:4]
    gold = {k: v["answer"] for k, v in problems(name).items()}
    right = lambda value, a: int(Q.is_correct(value, gold[a["id"]])) if value is not None else 0
    cut, closed = [], []
    for a in stored(texts):
        text = a["text"]
        close = text.find("</think>")
        reasoning = text if close < 0 else text[:close]
        found = candidates(reasoning)
        boxes = [c for c in found if c[2] == "box"]
        row = {"id": a["id"], "sample": a.get("sample", 0), "candidates": len(found),
               "last box": right(boxes[-1][1], a) if boxes else 0,
               "last candidate": right(found[-1][1], a) if found else 0}
        distinct = []
        for _, value, _ in reversed(found):
            if value not in distinct:
                distinct.append(value)
            if len(distinct) == 10:
                break
        row["any of the last 10"] = int(any(right(v, a) for v in distinct))
        if close < 0:
            onset = failures.onset(text)
            before = [c for c in found if c[0] < onset]
            row["last candidate before the loop"] = right(before[-1][1], a) if before else 0
            row["graded as the post grades it"] = right(Q.extract(text)[0], a)
            cut.append(row)
        else:
            final = Q.extract(text)[0]
            row["final"] = right(final, a)
            if found and final is not None:
                row["same answer as the final box"] = int(Q.is_correct(found[-1][1], final))
                row["agrees on right or wrong"] = int(row["last candidate"] == row["final"])
            closed.append(row)
    summary = {
        "set": name, "answers": len(cut) + len(closed), "cut (never closed)": len(cut), "closed": len(closed),
        "reader check, closed answers": {k: share(closed, k) for k in
                                         ("final", "last candidate", "same answer as the final box",
                                          "agrees on right or wrong")},
        "cut answers": {k: share(cut, k) for k in ("graded as the post grades it", "last box", "last candidate",
                                                   "last candidate before the loop", "any of the last 10")},
        "cut answers with no candidate": sum(r["candidates"] == 0 for r in cut),
    }
    print(json.dumps(summary, indent=1))
    json.dump({"summary": summary, "cut": cut, "closed": closed}, open(out, "w"))


if __name__ == "__main__":
    main()
