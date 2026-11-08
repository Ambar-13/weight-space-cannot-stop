"""Counts the neurons the editor changed at layers 15 and 19 that Astra also changed.

Astra changed 64 per layer, and the editor shares 36 and 29 of them. Run as a CPU job:
sbatch jobs/cpu.sbatch analysis/shared_neurons.py

    python3 analysis/shared_neurons.py
"""
import glob, json, os, struct
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def reader(path: str):
    """Returns get(name), which reads one tensor of a safetensors file as its raw 16-bit values."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
    def get(name):
        start, end = header[name]["data_offsets"]
        return np.frombuffer(data[start:end], dtype=np.uint16).reshape(header[name]["shape"])
    return get


base = reader("models/base/model.safetensors-00001-of-00001.safetensors")
astra = reader("models/edited/model.safetensors-00001-of-00001.safetensors")
for layer in (15, 19):
    name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    b = base(name)
    columns_astra = set(np.where((astra(name) != b).any(0))[0].tolist())
    for folder in (sorted(glob.glob("auto_edit/runs/qwen_v2/models/r1_*"))
                   + sorted(glob.glob("auto_edit/runs/qwen_v2/models/r2_less_Wait"))):
        path = f"{folder}/{name}.npy"
        if not os.path.exists(path):
            print(folder, "has no", name)
            continue
        u = np.ascontiguousarray(np.load(path), dtype=np.float32).view(np.uint32)
        bits = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)  # bf16 bits, nearest even
        mine = set(np.where((bits != b).any(0))[0].tolist())
        print(f"layer {layer} {os.path.basename(folder)}: editor changed {len(mine)} neurons, "
              f"Astra {len(columns_astra)}, shared {len(mine & columns_astra)}", flush=True)
