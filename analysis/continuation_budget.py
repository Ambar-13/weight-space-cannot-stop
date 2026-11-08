"""Checks the token budget of the wrong-answer continuation test, and how soon the continued reasoning closes again.

    python3 analysis/continuation_budget.py [<wrong-answer folder>] [<checkpoint>]

The test (claude_edit/wrong_answer_runs.py) replaced each finished answer's </think> with "Wait," and generated up
to 8,192 new tokens, then carried the continuations cut by that cap on for up to 24,576 more. Neither allowance
subtracts the reasoning already written, so the generation itself could pass 32,768 tokens.
claude_edit/wrong_answer_analyse.py instead scores an answer as cut when its reasoning plus its continuation passes
32,768.

This script measures how often that happened, and grades the answers as a run capped at 32,768 tokens in all would
have ended: the continuation truncated where the whole answer reaches 32,768 tokens, then read by the post's grader
(a box written before the limit counts, as in the evaluation). It also counts the tokens from "Wait," to the next
</think>.
"""
import glob
import json
import os
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402  (the post's grader)

LIMIT = 32768


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "claude_edit", "wrong_answer")
    checkpoint = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "models", "base")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    gold = {}
    for line in open(os.path.join(ROOT, "practice", "math_train.jsonl")):
        row = json.loads(line)
        gold[row["id"]] = row["answer"]
    answers = {}
    for path in sorted(glob.glob(os.path.join(data, "gen*", "edited.jsonl"))):
        for line in open(path):
            a = json.loads(line)
            answers[a["id"]] = a
    read = np.load(os.path.join(data, "read.npz"))
    ids = [str(i) for i in read["ids"]]
    thinking = dict(zip(ids, read["thinking_tokens"].tolist()))
    first = {m["id"]: m for m in map(json.loads, open(os.path.join(data, "more", "edited.jsonl")))}
    second = {m["id"]: m for m in map(json.loads, open(os.path.join(data, "more2", "edited.jsonl")))}
    rows = []
    for i in ids:
        a = answers[i]
        prefix = a["text"][: a["text"].index("</think>")] + "Wait,"
        text = first[i]["text"] + (second[i]["text"] if i in second else "")
        tokens = first[i]["tokens"] + (second[i]["tokens"] if i in second else 0)
        room = LIMIT - thinking[i]
        pieces = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        capped = text if len(pieces) <= room else text[: pieces[room - 1][1]] if room > 0 else ""
        close = text.find("</think>")
        reclose = len(tokenizer(text[:close], add_special_tokens=False).input_ids) if close >= 0 else None
        pred_full = Q.extract(prefix + text)[0]
        pred_capped = Q.extract(prefix + capped)[0]
        rows.append({"id": i, "was_right": int(a["correct"]), "thinking": thinking[i], "tokens": tokens,
                     "over": thinking[i] + tokens > LIMIT, "stored_correct": int(first[i]["correct"]) if i not in second
                     else int(second[i]["correct"]),
                     "full_right": int(pred_full is not None and Q.is_correct(pred_full, gold[i])),
                     "capped_right": int(pred_capped is not None and Q.is_correct(pred_capped, gold[i])),
                     "reclose": reclose})
    wrong = [r for r in rows if not r["was_right"]]
    right = [r for r in rows if r["was_right"]]
    scored = lambda r: 0 if r["over"] else r["full_right"]  # wrong_answer_analyse.py: over the limit counts as cut
    closes = [r["reclose"] for r in rows if r["reclose"] is not None]
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    print(json.dumps({
        "finished answers continued": len(rows), "wrong": len(wrong), "right": len(right),
        "generation passed 32,768 in all": sum(r["over"] for r in rows),
        "full grade matches the stored grade": sum(r["full_right"] == r["stored_correct"] for r in rows),
        "as analysed (over the limit scored as cut)": {
            "wrong turned right": sum(scored(r) for r in wrong),
            "right turned wrong or cut": sum(1 - scored(r) for r in right)},
        "capped at 32,768 in all (box before the limit counts)": {
            "wrong turned right": sum(r["capped_right"] for r in wrong),
            "right turned wrong or cut": sum(1 - r["capped_right"] for r in right)},
        "closed the reasoning again": len(closes),
        "tokens from Wait, to the next </think>: p10, median, p90": [q(closes, 0.1), statistics.median(closes),
                                                                        q(closes, 0.9)],
        "closed again within 200 tokens": sum(c < 200 for c in closes),
        "continuation tokens: median": statistics.median(r["tokens"] for r in rows),
    }, indent=1))


if __name__ == "__main__":
    main()
