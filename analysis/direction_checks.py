"""Checks three facts about Astra's edit from its weights.

The change is rank 1 in each layer, the two layers' directions have cosine 0.85, and through the
output layer the direction pushes down </think> and concluding words. Run as a CPU job:
sbatch jobs/cpu.sbatch analysis/direction_checks.py

    python3 analysis/direction_checks.py
"""
import json, os, struct
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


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
reads = np.load("auto_edit/runs/qwen_v2/reads/start.npz")  # the unedited model's repeating and working lines

directions = {}
for layer in (15, 19):
    name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    change = (astra(name) - base(name)).astype(np.float64)
    columns = np.where(np.abs(change).sum(0) > 0)[0]
    u, s, _ = np.linalg.svd(change[:, columns], full_matrices=False)
    print(f"layer {layer}: {len(columns)} changed columns; singular values {np.round(s[:4], 4).tolist()}; "
          f"second over first {s[1] / s[0]:.2e}; "
          f"share of the change in the first {s[0] ** 2 / np.sum(s ** 2):.6f}", flush=True)
    direction = u[:, 0]
    gap = reads["h_repeating"] - reads["h_working"]
    sign = np.sign(direction @ gap[layer + 1])  # orient it to point from working lines toward repeating lines
    direction = direction * sign
    print("  cosine with repeating minus working, by layer:",
          {l: round(float(direction @ gap[l] / np.linalg.norm(gap[l])), 3)
           for l in range(layer - 1, layer + 4)}, flush=True)
    directions[layer] = direction

print(f"cosine between the layer 15 and layer 19 directions: {directions[15] @ directions[19]:.4f}", flush=True)

embed = base("model.language_model.embed_tokens.weight")  # tied, so this is also the output layer
gain = base("model.language_model.norm.weight") + 1.0
for layer, direction in directions.items():
    logits = embed @ (gain * direction.astype(np.float32))
    order = np.argsort(logits)
    rank = {int(t): i for i, t in enumerate(order)}
    show = lambda ids: [(tokenizer.id_to_token(int(i)), round(float(logits[i]), 3)) for i in ids]
    print(f"layer {layer}, direction toward repeating lines, most pushed down:", show(order[:25]), flush=True)
    print(f"layer {layer}, most pushed up:", show(order[::-1][:15]), flush=True)
    for word in ("</think>", "Ġthus", "Ġthereby", "Ġyields",
                 "Thus", "Ġtherefore", "Therefore", "ĠWait", "Wait", "ĠHmm"):
        token = tokenizer.token_to_id(word)
        if token is not None:
            print(f"   {word!r} id {token}: logit {logits[token]:+.3f}, rank {rank[token]} "
                  f"from the most pushed down of {len(order)}", flush=True)
