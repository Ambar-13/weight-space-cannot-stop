"""Runs one edit on the sealed prompts of our own and on fresh practice problems.

Practice is 1,024 problems, 768 MATH and 256 GSM8K, drawn from the practice files with the dev, confirm and
hard-split problems skipped. --sampling takes a JSON object that overrides the evaluation's sampling, --label
names the output files (default: the edit's name), and --skip-practice leaves the practice run out.

    python3 auto_edit/arm.py <edit name> [--sampling VALUE] [--label VALUE] [--skip-practice]
"""
import argparse, hashlib, json, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "claude_edit"))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import own_prompts as O

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
seed_of = lambda text: int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def fresh_practice() -> list:
    """Returns the 1,024 fresh practice problems, MATH first, each with a seed hashed from its id."""
    rows = {}
    for name in ("math_train", "gsm8k_train"):
        for line in open(os.path.join(ROOT, "practice", f"{name}.jsonl")):
            r = json.loads(line)
            rows[r["id"]] = r
    splits = json.load(open(os.path.join(ROOT, "claude_edit", "splits.json")))
    hard = json.load(open(os.path.join(HERE, "hard_split.json")))
    used = set(splits["dev"]) | set(splits["confirm"]) | set(hard["search"]) | set(hard["check"])
    math = sorted(i for i in rows if i.startswith("math") and i not in used)
    gsm = sorted(i for i in rows if i.startswith("gsm8k") and i not in used)
    rng = random.Random(8)
    rng.shuffle(math)
    rng.shuffle(gsm)
    ids = math[:768] + gsm[:256]
    return [{"id": i, "problem": rows[i]["problem"], "answer": rows[i]["answer"], "seed": seed_of(i)} for i in ids]


def run(request):
    """Runs the generation engine on a request, and once more with less GPU memory if the first try fails."""
    os.makedirs(os.path.join(HERE, "requests"), exist_ok=True)
    path = request["out"] + ".request.json"
    for memory in (0.8, 0.55):
        request["memory"] = memory
        json.dump(request, open(path, "w"))
        if subprocess.run([sys.executable, os.path.join(HERE, "engine.py"), "generate", path],
                          cwd=ROOT).returncode == 0:
            return
    raise RuntimeError("generation failed twice")


def main() -> None:
    """Writes arms/LABEL_own.jsonl and arms/LABEL_practice.jsonl, skipping a file that already exists."""
    parser = argparse.ArgumentParser()
    parser.add_argument("edit")
    parser.add_argument("--sampling", default="{}")
    parser.add_argument("--label")
    parser.add_argument("--skip-practice", action="store_true")
    args = parser.parse_args()
    import forward
    ckpt = forward.checkpoint(None if args.edit == "base" else args.edit)
    label = args.label or args.edit
    sampling = {**SAMPLING, **json.loads(args.sampling)}
    folder = os.path.join(HERE, "arms")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"{label}_own.jsonl")
    if not os.path.exists(out):
        run({"checkpoint": ckpt, "items": O.build(), "n": 4, "out": out, "max_tokens": 5000,
             "sampling": sampling, "thinking": True})
    out = os.path.join(folder, f"{label}_practice.jsonl")
    if not args.skip_practice and not os.path.exists(out):
        run({"checkpoint": ckpt, "items": fresh_practice(), "n": 1, "out": out, "max_tokens": 32768,
             "sampling": sampling, "thinking": True})


if __name__ == "__main__":
    main()
