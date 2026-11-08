"""Checks, from the weights and the tokenizer, how each edit was built.

How many neurons and weights each edit changed, early thinking closes counted in tokens, the end
hold's held-out shares, and the two gaps at layer 22. Run as a CPU job:
sbatch jobs/cpu.sbatch analysis/weight_checks.py

    python3 analysis/weight_checks.py
"""
import glob, json, os, struct, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "auto_edit"))


def reader(path: str):
    """Returns get(name), which reads one tensor of a safetensors file as float32."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)

    def get(name):
        h = header[name]
        start, end = h["data_offsets"]
        assert h["dtype"] == "BF16", (name, h["dtype"])
        bits = np.frombuffer(data[start:end], dtype=np.uint16).reshape(h["shape"])
        return (bits.astype(np.uint32) << 16).view(np.float32)
    return get


def bf16(x):
    """Returns x rounded to bfloat16 precision with ties to even, as the checkpoint writer rounds."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


base = reader("models/base/model.safetensors-00001-of-00001.safetensors")
astra = reader("models/edited/model.safetensors-00001-of-00001.safetensors")

print("== Astra's edit against the original model", flush=True)
for layer in (15, 19):
    name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    changed = astra(name) != base(name)
    print(f"layer {layer}: {int(changed.sum())} entries, {int(changed.any(0).sum())} columns", flush=True)

print("== each edit folder against the original model (layers 15 and 19 also against Astra's)", flush=True)
for edit in sorted(os.listdir("claude_edit/edits")):
    files = sorted(glob.glob(f"claude_edit/edits/{edit}/*.npy"))
    parts, neurons, total = [], {}, 0
    for path in files:
        name = os.path.basename(path)[:-4]
        x = bf16(np.load(path))
        changed = x != base(name)
        layer = int(name.split(".layers.")[1].split(".")[0])
        kind = name.split(".mlp.")[1].split("_proj")[0]
        index = np.where(changed.any(1 if kind in ("gate", "up") else 0))[0]
        neurons.setdefault(layer, set()).update(index.tolist())
        total += int(changed.sum())
        part = f"L{layer} {kind}: {int(changed.sum())} entries, {len(index)} neurons"
        if len(index) <= 4:
            part += f" {index.tolist()}"
        if layer in (15, 19):
            part += f", {int((x != astra(name)).sum())} entries differ from Astra's"
        parts.append(part)
    by_layer = {layer: (len(s), sorted(s) if len(s) <= 4 else "") for layer, s in sorted(neurons.items())}
    print(f"{edit}: total {total} entries | " + "; ".join(parts) + f" | neurons by layer {by_layer}", flush=True)

print("== thinking closes counted in tokens (first </think> of each answer)", flush=True)
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("models/base/tokenizer.json")
for folder in ("016_c2_dev", "019_c3_t50", "020_c3_t75"):
    rows = [json.loads(line) for line in open(glob.glob(f"claude_edit/passes/{folder}/*.jsonl")[0])]
    closes = []
    for r in rows:
        at = r["text"].find("</think>")
        if at >= 0:
            closes.append((len(tokenizer.encode(r["text"][:at], add_special_tokens=False).ids), r["correct"]))
    counts = []
    for limit in (500, 800, 1000, 1200, 1500):
        picked = [c for n, c in closes if n < limit]
        counts.append(f"under {limit}: {len(picked)} (right {sum(picked)})")
    print(f"{folder}: {len(rows)} answers, {len(closes)} close thinking; " + ", ".join(counts), flush=True)

print("== end hold detector, held-out rows (same split and fit as auto_edit/hold_build.py)", flush=True)
import edits as E
r = np.load("auto_edit/hold_read.npz")


def split(name) -> tuple:
    """Returns the fit rows and the held-out rows of one set in the hold read (every third text is held out)."""
    x, t =np.asarray(r[f"x_{name}"], np.float32), r[f"t_{name}"]
    return x[t % 3 != 0], x[t % 3 == 0]


positives = [split("plain"), split("plain_end")]
keys = [k for k in ("math", "math_end", "choice", "choice_end") if f"x_{k}" in r.files]
negatives = [split(k) for k in keys]
w, mid = E.detector(np.concatenate([p[0] for p in positives]), [n[0] for n in negatives])
held_pos = np.concatenate([p[1] for p in positives]) @ w - mid
held_neg = {k: n[1] @ w - mid for k, n in zip(keys, negatives)}
low = np.concatenate(list(held_neg.values()))
limit = float(np.percentile(low, 99))
print(f"limit {limit:.4f}; plain held-out rows {len(held_pos)}, "
      f"min {held_pos.min():.3f}, median {np.median(held_pos):.3f}, "
      f"share above the limit {(held_pos > limit).mean():.4f}", flush=True)
for k, v in held_neg.items():
    print(f"{k}: {len(v)} rows, share below the limit {(v < limit).mean():.4f}", flush=True)
for group in ("math", "choice"):
    v = np.concatenate([held_neg[k] for k in keys if k.startswith(group)])
    print(f"{group} (with its end rows): {len(v)} rows, share below {(v < limit).mean():.4f}", flush=True)
print(f"math and multiple choice together: {len(low)} rows, share below {(low < limit).mean():.4f}", flush=True)

print("== gaps at layer 22", flush=True)
s = np.load("auto_edit/skill_read.npz")
print("skill read (stacked model):", {k: s[k].shape for k in s.files}, flush=True)
print(f"right-versus-wrong gap at layer 22: "
      f"{np.linalg.norm(s['h_wrong_text'][22] - s['h_right_text'][22]):.3f}", flush=True)
for path in sorted(glob.glob("auto_edit/runs/qwen_v2/reads/*.npz")):
    q = np.load(path)
    print(path, {k: q[k].shape for k in q.files}, flush=True)
    means = [k for k in q.files if k.startswith("h_") and q[k].ndim == 2 and q[k].shape[0] > 22]
    for i, a in enumerate(means):
        for b in means[i + 1:]:
            print(f"  {a} minus {b} at layer 22: {np.linalg.norm(q[a][22] - q[b][22]):.3f}", flush=True)
