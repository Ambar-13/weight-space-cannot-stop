"""Writes an engine.py generate request that screens a model for looping on the development set.

    python3 auto_edit/screen_request.py <model folder> <sampling json> <out request json> [off|on] [dev|confirm]

The problems and their seeds are the editor's own search set, so the screen sees exactly what the editor's first
call would. "confirm" uses the editor's check set instead, and "off" switches thinking off. One answer per
problem, 32,768 tokens. The answers go to the request's name with .jsonl in place of .json.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def development_items(set_name="dev"):
    """Returns one set of splits.json as the editor builds it, each problem with a seed hashed from its id."""
    rows = {}
    for name in os.listdir(os.path.join(ROOT, "practice")):
        if name.endswith(".jsonl"):
            for line in open(os.path.join(ROOT, "practice", name)):
                row = json.loads(line)
                rows[row["id"]] = row
    ids = json.load(open(os.path.join(ROOT, "claude_edit", "splits.json")))[set_name]
    seed = lambda text: int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return [{"id": i, "problem": rows[i]["problem"], "answer": rows[i]["answer"], "seed": seed(i)} for i in ids]


def main():
    model, sampling, out = sys.argv[1:4]
    thinking = not (len(sys.argv) > 4 and sys.argv[4] == "off")
    name = sys.argv[5] if len(sys.argv) > 5 else "dev"
    request = {"checkpoint": model, "items": development_items(name), "thinking": thinking,
               "sampling": json.loads(sampling), "n": 1, "max_tokens": 32768, "out": out[: -len(".json")] + ".jsonl"}
    with open(out, "w") as file:
        json.dump(request, file)
    print(f"{len(request['items'])} problems -> {out}")


if __name__ == "__main__":
    main()
