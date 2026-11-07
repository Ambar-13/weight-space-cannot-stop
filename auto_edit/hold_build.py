"""Builds the gated end hold on the stacked edit.

In plain-text answers the end of text is pushed down, so an answer keeps going until its last required part. In math
and multiple-choice answers the gate stays shut, because there the same push makes the model write past its box.
1 read, 1 discriminant, 1 constrained least squares. Writes claude_edit/edits/s10_hold.

    python3 auto_edit/hold_build.py
"""
import glob, json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "claude_edit"))
import edits as E
import engine
import own_prompts as O
import forward
from weightenv.lmo.tasks import mathqa as Q
from transformers import AutoTokenizer

PUSH = 3.0
ckpt = forward.checkpoint("s2_t50")
tokenizer = AutoTokenizer.from_pretrained(ckpt)
head = lambda message: tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=True)
texts = []


def add(prefix: str, row_head, text, name) -> None:
    """Appends an answer to texts as two parts, its body and its last 160 characters, if it is long enough."""
    close = text.rfind("</think>")
    if close < 0:
        return
    start = close + len("</think>")
    if len(text) - start < 40:
        return
    tail = max(start, len(text) - 160)
    texts.append({"text": row_head + text, "offset": len(row_head),
                  "parts": {name: [start, tail], name + "_end": [tail, len(text)]}})


# plain-text answers: the first own prompts' answers, and the general prompts of pass 036 that are not multiple choice
own = {r["id"]: r for r in O.build()}
for line in list(open("auto_edit/arms/s2_t50_own.jsonl"))[::3]:
    r = json.loads(line)
    add("own", head(own[r["id"]]["message"]), r["text"], "plain")
prompts = json.load(open("claude_edit/requests/036_s2_t50_general.json"))["prompts"]
choice = [i for i, p in enumerate(prompts) if "(A)" in p or "A)" in p or "\nA." in p]
for line in open("claude_edit/passes/036_s2_t50_general/edited.jsonl"):
    r = json.loads(line)
    i = int(r["id"].split("_")[1])
    add("gen", head(prompts[i]), r["text"], "choice" if i in choice else "plain")
# math answers, from practice problems only
problems = {}
for name in ("math_train", "gsm8k_train"):
    for line in open(f"practice/{name}.jsonl"):
        p = json.loads(line)
        problems[p["id"]] = p
count = 0
for line in open("auto_edit/arms/s2_t50_practice.jsonl"):
    r = json.loads(line)
    if r["finish"] == "stop" and count < 220:
        add("math", head(Q.build_prompt(problems[r["id"]]["problem"])), r["text"], "math")
        count += 1
print("texts", len(texts), "choice prompts", len(choice), flush=True)
out = "auto_edit/hold_read.npz"
engine.read({"checkpoint": ckpt, "texts": texts, "out": out, "rows_per_text": 120})
r = np.load(out)
print({k: r[k].shape[0] for k in r.files if k.startswith("x_")}, flush=True)


def split(name) -> tuple:
    """Returns the fit rows and the held-out rows of one set in the hold read (every third text is held out)."""
    x, t = np.asarray(r[f"x_{name}"], np.float32), r[f"t_{name}"]
    return x[t % 3 != 0], x[t % 3 == 0]


positives = [split("plain"), split("plain_end")]
negatives = [split(k) for k in ("math", "math_end", "choice", "choice_end") if f"x_{k}" in r.files]
w, mid = E.detector(np.concatenate([p[0] for p in positives]), [n[0] for n in negatives])
held_pos = np.concatenate([p[1] for p in positives]) @ w - mid
held_end = positives[1][1] @ w - mid
held_neg = {k: n[1] @ w - mid for k, n in zip(("math", "math_end", "choice", "choice_end"), negatives)}
print("plain p10", np.percentile(held_pos, 10), "median", np.median(held_pos),
      "plain end median", np.median(held_end), flush=True)
print({k: (round(float(np.percentile(v, 50)), 3), round(float(np.percentile(v, 99)), 3),
           round(float(np.percentile(v, 99.9)), 3)) for k, v in held_neg.items()}, flush=True)
low = np.concatenate(list(held_neg.values()))
limit = float(np.percentile(low, 99))
typical = float(np.median(held_pos))
print("limit", limit, "typical", typical, "share of plain rows above limit", float((held_pos > limit).mean()),
      "share of end rows above limit", float((held_end > limit).mean()), flush=True)
assert typical > limit + 0.2, "the 2 groups overlap too much"
d = np.load("claude_edit/detector_astra.npz")
reader = d["reader"]
import neurons as N
frequent = json.load(open("claude_edit/frequent_tokens.json"))
vector, side_mean, side_max = N.logit_vector({248046: -PUSH, 248044: -PUSH, 248069: 0.0}, frequent,
                                             N.final_scale(), 0.31)
print("side effect", side_mean, side_max, flush=True)
gate, up, down = E.gated_neuron(w, mid, limit, reader, reader, 0.0, vector, typical, 1.0)
use = r["use"]
index = next(int(i) for i in np.argsort(use) if int(i) not in (1998, 3083))
print("neuron", index, flush=True)
target = "claude_edit/edits/s10_hold"
os.makedirs(target, exist_ok=True)
for path in glob.glob("claude_edit/edits/s2_t50/*.npy"):
    shutil.copy(path, target)
for part, row in (("gate_proj", gate), ("up_proj", up)):
    name = f"{target}/{N.PREFIX}{part}.weight.npy"
    t = np.load(name)
    t[index] = row
    np.save(name, t)
name = f"{target}/{N.PREFIX}down_proj.weight.npy"
t = np.load(name)
t[:, index] = down
np.save(name, t)
print("written", flush=True)
