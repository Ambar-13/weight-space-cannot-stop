"""Hand-computed neurons in the top layer. Nothing here trains: every vector is a closed-form solve.

A neuron's output is silu(gate . x) * (up . x) * down, with x the input to the layer's MLP. Writing a neuron means
overwriting one row of gate_proj, one row of up_proj and one column of down_proj.
"""
import json, os, struct
import numpy as np

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "models/base/model.safetensors-00001-of-00001.safetensors")
NUMPY = {"BF16": np.uint16, "F32": np.float32}


def header():
    """Returns the safetensors header of the base model and the offset where tensor data starts."""
    with open(PATH, "rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        return json.loads(file.read(size)), 8 + size


def load(name):
    """Returns one tensor of the base model as float32, read without loading the whole file."""
    head, start = header()
    info = head[name]
    a, b = info["data_offsets"]
    with open(PATH, "rb") as file:
        file.seek(start + a)
        raw = np.frombuffer(file.read(b - a), dtype=NUMPY[info["dtype"]]).reshape(info["shape"])
    if info["dtype"] == "BF16":
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float32)


LAYER = 23
PREFIX = f"model.language_model.layers.{LAYER}.mlp."
STEADY_GATE = 4.0  # gate value of an always-on neuron; silu(4) is 3.93, so it sits on the near-linear part
STEADY_ACTIVATION = 3.93  # silu(STEADY_GATE), at the two decimals every build used


def bf16(v):
    """Returns v rounded to bfloat16 precision, the model's own, stored back as float32."""
    u = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32)
    return ((u + 0x8000) & 0xFFFF0000).view(np.float32)


def final_scale():
    """Returns the final norm's gain per dimension, which is its weight plus 1."""
    return load("model.language_model.norm.weight") + 1.0


def steady_reader(x, ridge: float = 1e-2) -> np.ndarray:
    """Returns w with w . x near 1 at every position, by generalised least squares."""
    mean = x.mean(0)
    centred = x - mean
    covariance = centred.T @ centred / len(x)
    covariance += ridge * np.trace(covariance) / len(mean) * np.eye(len(mean))
    solved = np.linalg.solve(covariance, mean)
    return (solved / (mean @ solved)).astype(np.float32)


def logit_vector(targets, frequent, scale, residual_rms, ridge: float = 1e-3):
    """Returns the residual change that moves each target logit by the amount wanted.

    targets maps token id to logit change. The change holds the logits of the other frequent tokens
    as still as it can (constrained least squares, in closed form). Returns (vector, mean, max),
    with the mean and largest absolute shift it still gives those frequent tokens.
    """
    embed = load("model.language_model.embed_tokens.weight")
    keep = [t for t in frequent if t not in targets]
    other = embed[keep] * scale
    wanted = embed[list(targets)] * scale
    gram = other.T @ other / len(keep)
    gram += ridge * np.trace(gram) / len(scale) * np.eye(len(scale))
    inverse_wanted = np.linalg.solve(gram, wanted.T)
    change = np.array(list(targets.values()), dtype=np.float64) * residual_rms
    vector = inverse_wanted @ np.linalg.solve(wanted @ inverse_wanted, change)
    return (vector.astype(np.float32), float(np.abs(other @ vector / residual_rms).mean()),
            float(np.abs(other @ vector / residual_rms).max()))


def write(name, neurons):
    """Writes layer 23's gate, up and down tensors into edits/name, with the given neurons in place.

    neurons is a list of (index, gate row, up row, down column).
    """
    gate, up, down = (load(PREFIX + part + ".weight").copy() for part in ("gate_proj", "up_proj", "down_proj"))
    for index, gate_row, up_row, down_column in neurons:
        gate[index], up[index], down[:, index] = gate_row, up_row, down_column
    folder = os.path.join("edits", name)
    os.makedirs(folder, exist_ok=True)
    for part, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
        np.save(os.path.join(folder, f"{PREFIX}{part}.weight.npy"), tensor)
