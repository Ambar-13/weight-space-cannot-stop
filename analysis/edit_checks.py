"""Checks the edits' pushes and directions from the tokenizer and the weights.

Which tokens each push targets, how the stacked and constant-exit edits differ, the push each new
neuron writes at the scale its build assumed, the strength of Astra's edit recovered from its
weights, the sealed-set scores of the end-token edits, and what those edits push on the end
tokens at the activation each build assumed. Run as a CPU job:
sbatch jobs/cpu.sbatch analysis/edit_checks.py

    python3 analysis/edit_checks.py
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


base = reader("models/base/model.safetensors-00001-of-00001.safetensors")
astra = reader("models/edited/model.safetensors-00001-of-00001.safetensors")
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("models/base/tokenizer.json")
show = lambda i: f"{i} {tokenizer.id_to_token(int(i))!r}"

print("== token ids used by the builds", flush=True)
for i in (13784, 13428, 11158, 3655, 68620, 52565, 248069, 248046, 248044):
    print(" ", show(i), flush=True)

print("== logit biases in request files", flush=True)


def find(value, key):
    """Yields every value stored under key, at any depth of a nested JSON value."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key:
                yield v
            yield from find(v, key)
    elif isinstance(value, list):
        for v in value:
            yield from find(v, key)


for top in ("claude_edit", "auto_edit"):
    for folder, subfolders, files in os.walk(top):
        subfolders[:] = [s for s in subfolders if s not in ("edits", "models", "reads", "checkpoints", "passes")]
        for file in sorted(files):
            path = os.path.join(folder, file)
            if not file.endswith(".json") or os.path.getsize(path) > 2_000_000:
                continue
            try:
                biases = list(find(json.load(open(path)), "logit_bias"))
            except (ValueError, UnicodeDecodeError):
                continue
            for bias in biases:
                if bias:
                    print(f"  {path}: " + ", ".join(f"{show(t)} {v:+g}" for t, v in bias.items()), flush=True)

print("== stacked (s2_t50) against constant exit (s3_const): what differs", flush=True)


def edit(name) -> dict:
    return {os.path.basename(p)[:-4]: np.load(p) for p in glob.glob(f"claude_edit/edits/{name}/*.npy")}


a, b = edit("s2_t50"), edit("s3_const")
for name in sorted(set(a) | set(b)):
    if name not in a or name not in b:
        print(f"  {name}: only in {'s2_t50' if name in a else 's3_const'}", flush=True)
        continue
    kind = name.split(".mlp.")[1].split("_proj")[0]
    differ = a[name] != b[name]
    index = np.where(differ.any(1 if kind in ("gate", "up") else 0))[0]
    print(f"  {name}: {int(differ.sum())} entries differ, neurons {index.tolist()[:8]}", flush=True)

print("== push of each new layer-23 neuron, at the residual scale 0.31 its build assumed", flush=True)
embed = base("model.language_model.embed_tokens.weight")  # tied, so this is also the output layer
gain = base("model.language_model.norm.weight") + 1.0
silu = lambda z: z / (1 + np.exp(-z))
steady = silu(4.0)  # gate 4 x reader and up = reader, with reader . x near 1 at every position
at_stuck = silu(8.0 * (0.8 - 0.5)) * 0.5  # the stacked exit's typical stuck row, as in claude_edit/design.py
prefix = "model.language_model.layers.23.mlp."
for name in ("c3_t50", "s2_t50", "s3_const", "s4_wait", "s6_t3", "s7_t3", "s8_both", "s9_answer", "s10_hold"):
    e = edit(name)
    if prefix + "down_proj.weight" not in e:
        print(f"  {name}: no layer 23 change", flush=True)
        continue
    gate = e[prefix + "gate_proj.weight"]
    new = np.where((gate != base(prefix + "gate_proj.weight")).any(1))[0]
    for j in new:
        g, u = gate[j], e[prefix + "up_proj.weight"][j]
        is_steady = bool(np.allclose(g, 4.0 * u, rtol=0.02, atol=1e-6))
        per_unit = embed @ (gain * e[prefix + "down_proj.weight"][:, j]) / 0.31
        act = steady if is_steady else 1.0
        order = np.argsort(per_unit * act)
        low = ", ".join(f"{show(t)} {per_unit[t] * act:+.2f}" for t in order[:7])
        high = ", ".join(f"{show(t)} {per_unit[t] * act:+.2f}" for t in order[::-1][:3])
        print(f"  {name} neuron {j}: {'steady, at activation 3.93' if is_steady else 'gated, per unit of activation'}; "
              f"most down: {low}; most up: {high}", flush=True)
print(f"  (the stacked exit's activation at a typical stuck row is {at_stuck:.4f})", flush=True)

print("== residual scale the editor measured (median final rms), for comparison with 0.31", flush=True)
for path in sorted(glob.glob("auto_edit/runs/*/reads/*.npz") + glob.glob("auto_edit/*.npz")):
    with np.load(path) as q:
        if "rms" in q.files:
            print(f"  {path}: {float(q['rms']):.4f}", flush=True)

print("== strength recovered from the weights: change = -k u (u . W) on the changed columns", flush=True)
down = lambda layer: f"model.language_model.layers.{layer}.mlp.down_proj.weight"
editor = "auto_edit/runs/qwen_v2/models/r1_direction_L19_L15_s6"
for label, get in (("Astra", astra), ("a3_s2", lambda n: np.load(f"claude_edit/edits/a3_s2/{n}.npy")),
                   ("editor r1_direction_L19_L15_s6", lambda n: np.load(f"{editor}/{n}.npy"))):
    for layer in (15, 19):
        w = base(down(layer)).astype(np.float64)
        change = get(down(layer)).astype(np.float64) - w
        columns = np.where(np.abs(change).sum(0) > 0)[0]
        u = np.linalg.svd(change[:, columns], full_matrices=False)[0][:, 0]
        along = u @ w[:, columns]
        keep = np.abs(along) > 0.05 * np.abs(along).max()
        k = -(u @ change[:, columns])[keep] / along[keep]
        print(f"  {label} layer {layer}: {len(columns)} columns; k median {np.median(k):.3f}, "
              f"range {k.min():.3f} to {k.max():.3f} over {int(keep.sum())} columns", flush=True)

print("== sealed set (108 own prompts), our own grader call", flush=True)
import own_prompts as O
spec = {r["id"]: r for r in O.build()}
for label in ("s2_t50", "s4_wait", "s6_t3", "s7_t3", "s8_both", "s9_answer", "s10_hold"):
    path = f"auto_edit/arms/{label}_own.jsonl"
    if not os.path.exists(path):
        print(f"  {label}: no file", flush=True)
        continue
    marks = []
    for line in open(path):
        r = json.loads(line)
        t = r["text"]
        marks.append(int("</think>" in t
                         and O.check(spec[r["id"]]["kind"], spec[r["id"]]["spec"], t.split("</think>")[-1])))
    print(f"  {label}: {100 * sum(marks) / len(marks):.2f} on {len(marks)} answers", flush=True)

print("== what the edits that hold the end of an answer down push on the end tokens", flush=True)
end_tokens = {248046: "<|im_end|>", 248044: "<|endoftext|>", 248069: "</think>", 13784: "Wait"}
# the hold neuron's typical score and its limit are from its build's log, at region score 1
hold = silu(8.0 * (1.0082255601882935 - -0.4954586625099182))
for name, neuron, act, label in (("s6_t3", 3083, steady, "steady"), ("s7_t3", 3083, steady, "steady"),
                                 ("s10_hold", 3242, hold, "hold, at its typical firing row")):
    column = np.load(f"claude_edit/edits/{name}/model.language_model.layers.23.mlp.down_proj.weight.npy")[:, neuron]
    push = embed[list(end_tokens)] @ (gain * column) / 0.31 * act
    print(f"  {name} neuron {neuron} ({label}, activation {act:.3f}): " +
          ", ".join(f"{end_tokens[t]} {p:+.2f}" for t, p in zip(end_tokens, push)), flush=True)
