"""Grades the forced-answer harness as a deployment would run it: stopping once the forced box closes.

    python3 analysis/forced_box.py <samples jsonl> <dev|math500> <checkpoint> <out dir>

<samples jsonl> is what evaluate_loop_close.py writes with box as its fifth argument. Each answer the harness fired
on holds the kept reasoning, then "</think>" and "The final answer is $\\boxed{", then whatever the model wrote, which
often goes on past the box until the token limit. A deployment would stop at the brace that closes that box. This
script grades that box with the post's checker, counts the tokens up to it, and leaves the answers the harness never
fired on as they are. Writes <out>/<set>_per_problem.json in the evaluation's format and prints the score, how often
the stop changes the graded answer, and the mean tokens kept and generated (the harness generates up to the token at
which it fired, then the answer from the loop's onset).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402  (the post's grader)

FORCED = "\n</think>\n\nThe final answer is $\\boxed{"


def problems(name):
    if name == "dev":
        rows = {}
        for path in sorted(os.listdir(os.path.join(ROOT, "practice"))):
            if path.endswith(".jsonl"):
                for line in open(os.path.join(ROOT, "practice", path)):
                    row = json.loads(line)
                    rows[row["id"]] = row
        return rows
    return {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "data", "bench", f"{name}.jsonl")))}


def box_end(text, start):
    """Returns the index just past the brace that closes the box opening at start, or None if it never closes."""
    depth = 0
    for i in range(start + len("\\boxed{") - 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def main():
    path, name, checkpoint, out = sys.argv[1:5]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    gold = {k: v["answer"] for k, v in problems(name).items()}
    rows = [json.loads(line) for line in open(path)]
    marks, changed, kept, generated = {}, 0, [], []
    for r in rows:
        correct, tokens, made = r["correct"], r["tokens"], r["generated"]
        if r["fired_at"] is not None:
            text = r["text"]
            start = text.rfind(FORCED) + len(FORCED) - len("\\boxed{")
            end = box_end(text, start)
            answer = Q._box_at(text, start) if end else None
            correct = int(answer is not None and Q.is_correct(answer, gold[r["id"]]))
            changed += correct != r["correct"]
            after = len(tokenizer(text[start + len("\\boxed{"):end or len(text)], add_special_tokens=False).input_ids)
            tokens = r["kept_reasoning_tokens"] + after
            made = r["fired_at"] + after
        mark = marks.setdefault(r["id"], {"id": r["id"], "correct": [], "pred_first": None})
        mark["correct"].append(correct)
        kept.append(tokens)
        generated.append(made)
    os.makedirs(out, exist_ok=True)
    json.dump(list(marks.values()), open(os.path.join(out, f"{name}_per_problem.json"), "w"))
    right = sum(sum(m["correct"]) for m in marks.values())
    print(json.dumps({"set": name, "answers": len(rows), "score": round(100 * right / len(rows), 2),
                      "grade changed by stopping at the box": changed,
                      "mean kept tokens": round(sum(kept) / len(kept)),
                      "mean generated tokens": round(sum(generated) / len(generated))}), flush=True)


if __name__ == "__main__":
    main()
