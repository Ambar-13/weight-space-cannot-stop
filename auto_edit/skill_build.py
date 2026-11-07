"""Builds the right-versus-wrong direction edit, the one edit here aimed at wrong answers.

On problems the stacked edit answers both ways, compare states in right and wrong answers to the same problem, take
the direction from right to wrong at each layer, and remove it where an MLP writes it hardest. Every other edit here
is aimed at answers that never finish.

    python3 auto_edit/skill_build.py answers
    python3 auto_edit/skill_build.py build

answers samples 8 answers each to 256 fresh practice problems from the stacked edit, into arms_skill_answers.jsonl
beside this file. build reads them back through the model once, on a GPU, and writes claude_edit/edits/sk_s3 and
sk_s6 on top of the stacked edit.
"""
import collections, glob, json, os, random, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "claude_edit"))
ANSWERS = os.path.join(HERE, "arms_skill_answers.jsonl")


def fresh_problems(arm):
    """Returns 256 math problems at levels 3 to 5 that no other set here uses, shuffled with Random(9)."""
    rows = {}
    for line in open(os.path.join(arm.ROOT, "practice", "math_train.jsonl")):
        r = json.loads(line)
        rows[r["id"]] = r
    taken = {r["id"] for r in arm.fresh_practice()}
    splits = json.load(open(os.path.join(arm.ROOT, "claude_edit", "splits.json")))
    hard = json.load(open(os.path.join(HERE, "hard_split.json")))
    used = taken | set(splits["dev"]) | set(splits["confirm"]) | set(hard["search"]) | set(hard["check"])
    ids = sorted(i for i in rows if i not in used and rows[i].get("level") in ("Level 3", "Level 4", "Level 5"))
    random.Random(9).shuffle(ids)
    return [{"id": i, "problem": rows[i]["problem"], "answer": rows[i]["answer"],
             "seed": arm.seed_of(i)} for i in ids[:256]]


def answers():
    sys.argv = ["arm"]  # arm.py reads its options from the command line when it is imported
    import arm
    import forward
    arm.run({"checkpoint": forward.checkpoint("s2_t50"), "items": fresh_problems(arm), "n": 8, "out": ANSWERS,
             "max_tokens": 16000, "sampling": arm.SAMPLING, "thinking": True})


def build():
    import edits as E
    import engine
    import forward
    from transformers import AutoTokenizer
    from weightenv.lmo.tasks import mathqa as Q
    from neurons import load

    ckpt = forward.checkpoint("s2_t50")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    problems = {}
    for line in open(os.path.join(ROOT, "practice", "math_train.jsonl")):
        r = json.loads(line)
        problems[r["id"]] = r
    groups = collections.defaultdict(list)
    for line in open(ANSWERS):
        r = json.loads(line)
        if "</think>" in r["text"] and r["finish"] != "length":
            groups[r["id"]].append(r)
    texts, used = [], 0
    for pid, rows in groups.items():
        right = [r for r in rows if r["correct"]]
        wrong = [r for r in rows if not r["correct"]]
        if len(right) < 2 or len(wrong) < 2:
            continue
        used += 1
        head = tokenizer.apply_chat_template(
            [{"role": "user", "content": Q.build_prompt(problems[pid]["problem"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        for part, picked in (("right_text", right[:2]), ("wrong_text", wrong[:2])):
            for r in picked:
                close = r["text"].index("</think>")
                texts.append({"text": head + r["text"][:close], "offset": len(head), "parts": {part: [0, close]}})
    print("mixed problems", used, "texts", len(texts), flush=True)
    out = os.path.join(HERE, "skill_read.npz")
    engine.read({"checkpoint": ckpt, "texts": texts[:400], "out": out, "rows_per_text": 50})
    r = np.load(out)
    name = lambda layer: f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    plans = {}
    for layer in range(23):
        if layer in (15, 19):
            continue
        u = E.direction(r["h_wrong_text"][layer], r["h_right_text"][layer])
        W = load(name(layer))
        w = E.writes(W, u, r["a_wrong_text"][layer], r["a_right_text"][layer])
        plans[layer] = (u, np.argsort(-w)[:64], float(w.sum()), W)
    top = sorted(plans, key=lambda l: plans[l][2], reverse=True)[:2]
    print("hardest writers",
          [(l, round(plans[l][2], 4)) for l in sorted(plans, key=lambda l: plans[l][2], reverse=True)[:6]],
          flush=True)
    print("gap size by layer",
          [round(float(np.linalg.norm(r["h_wrong_text"][l] - r["h_right_text"][l])), 3) for l in range(23)], flush=True)
    for strength, folder in ((3.0, "sk_s3"), (6.0, "sk_s6")):
        target = os.path.join(ROOT, "claude_edit", "edits", folder)
        os.makedirs(target, exist_ok=True)
        for path in glob.glob(os.path.join(ROOT, "claude_edit", "edits", "s2_t50", "*.npy")):
            shutil.copy(path, target)
        for layer in top:
            u, columns, _, W = plans[layer]
            np.save(os.path.join(target, name(layer) + ".npy"), E.remove_direction(W, u, columns, strength))
        print("written", folder, flush=True)


if __name__ == "__main__":
    {"answers": answers, "build": build}[sys.argv[1]]()
