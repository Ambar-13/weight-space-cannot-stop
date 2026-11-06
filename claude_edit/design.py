"""Builds the hand-computed edits, one family per command.

Nothing here trains. Every neuron is three vectors solved in closed form and written into
layer 23 (see neurons.py). Run from claude_edit/:

    python3 design.py bias
    python3 design.py exit <edit> <boost> <threshold> <wait bias> [<box boost> <box threshold>]
    python3 design.py stack <edit> <boost> <threshold> <wait bias>
    python3 design.py wait
    python3 design.py const [<edit> [<push on </think>>]]
    python3 design.py tail
    python3 design.py arms

bias is the first check that a logit bias can live in the weights. exit builds the exit neuron
on the unedited model; stack builds the same two neurons on Astra's model (the stacked edit is
`stack s2_t50 16 0.5 -4`). wait and const are its two controls, and tail and arms are the
variants of the end-of-answer search. A wait bias of 0 leaves the Wait neuron out.
"""
import collections, glob, json, os, shutil, sys
import numpy as np
import neurons as N
from neurons import load

WAIT_TOKENS = (13784, 13428, 11158, 3655, 68620, 52565)  # the six spellings of "Wait"
CLOSE_THINK = 248069  # </think>
END_TOKENS = (248046, 248044)  # end of turn, end of text
BACKSLASH = 59  # the token that starts \boxed
EXIT_NEURON, WAIT_NEURON, THIRD_NEURON = 1998, 3083, 3529  # three neurons the unedited model barely uses
KAPPA = 8.0  # slope of the exit gate
RMS = 0.31  # typical rms of the final residual, which turns a logit change into a residual change
ASTRA_LAYERS = "edits/astra_c3_t75/*layers.{}*.npy"
DOWN = N.PREFIX + "down_proj.weight.npy"


def silu(z):
    return z / (1 + np.exp(-z))


def frequent_tokens():
    return json.load(open("frequent_tokens.json"))


def steady(reader, vector):
    """Returns the gate row, up row and down column of an always-on neuron that writes vector."""
    return N.bf16(N.STEADY_GATE * reader), N.bf16(reader), N.bf16(vector / N.STEADY_ACTIVATION)


def wait_neuron(reader, frequent, scale, bias):
    vector, _, _ = N.logit_vector({t: bias for t in WAIT_TOKENS}, frequent, scale, RMS)
    return (WAIT_NEURON, *steady(reader, vector))


def copy_astra_layers(name):
    for path in glob.glob(ASTRA_LAYERS.format(15)) + glob.glob(ASTRA_LAYERS.format(19)):
        shutil.copy(path, f"edits/{name}/")


def bias():
    """Checks the final norm's form, then writes a steady neuron that lowers Wait by 4 (c1_wait4).

    Also writes frequent_tokens.json and steady_reader.npy, which the later builds read.
    """
    read = "passes/009_read_top_layer"
    x = np.load(f"{read}/x23.npy", mmap_mode="r")
    f = np.load(f"{read}/f.npy", mmap_mode="r")
    track = np.load(f"{read}/track_lp.npy", mmap_mode="r")
    meta = json.load(open(f"{read}/meta.json"))
    rows = np.linspace(0, x.shape[0] - 1, 80000).astype(int)
    X = np.asarray(x[rows], dtype=np.float32)
    F = np.asarray(f[rows], dtype=np.float32)
    T = np.asarray(track[rows], dtype=np.float32)
    embed = load("model.language_model.embed_tokens.weight")
    gain = load("model.language_model.norm.weight")
    rms = np.sqrt((F ** 2).mean(1, keepdims=True) + 1e-6)
    real = T[:, 0] - T[:, 2]
    for label, s in (("1+w", 1 + gain), ("w", gain)):
        predicted = (F / rms * s) @ (embed[13784] - embed[CLOSE_THINK])
        print("final norm as", label, "corr %.4f slope %.3f"
              % (np.corrcoef(predicted, real)[0, 1], np.polyfit(predicted, real, 1)[0]))
    scale = N.final_scale()
    reader = N.steady_reader(X)
    value = X @ reader
    print("steady reader: mean %.3f std %.3f p0.1 %.3f p99.9 %.3f"
          % (value.mean(), value.std(), np.percentile(value, 0.1), np.percentile(value, 99.9)))
    counts = collections.Counter(t for row in meta["ids"] for t in row)
    frequent = [t for t, _ in counts.most_common(4000)]
    print("share of tokens covered by the frequent list %.3f"
          % (sum(counts[t] for t in frequent) / sum(counts.values())))
    json.dump(frequent, open("frequent_tokens.json", "w"))
    np.save("steady_reader.npy", reader)
    wait = {t: -4.0 for t in WAIT_TOKENS}
    vector, mean_side, max_side = N.logit_vector(wait, frequent, scale, float(rms.mean()))
    print("Wait vector norm %.3f; side effect on frequent logits mean %.4f max %.4f"
          % (np.linalg.norm(vector), mean_side, max_side))
    # this first neuron was written at full precision; every later one is rounded to bfloat16
    N.write("c1_wait4", [(WAIT_NEURON, N.STEADY_GATE * reader, reader, vector / N.STEADY_ACTIVATION)])
    print("written c1_wait4")


def exit_neuron(name, boost, threshold, wait_bias, box=None):
    """Builds the exit neuron on the unedited model: silu(k * (stuck - threshold)) * thinking * down.

    The gate reads how stuck the model is, the up row reads whether it is still thinking, and the
    down column writes </think>. boost is the push on the </think> logit at a typical stuck row.
    With CLOCK_TOKENS set, a third neuron closes thinking past that length. box, a pair
    (boost, threshold), adds a neuron that starts a box when an answer is stuck; it was tested
    and rejected.
    """
    from detector_rows import hard_rows, stuck_rows
    d = np.load("detector_hard_negatives.npz")
    reader = np.load("steady_reader.npy")
    frequent, scale = frequent_tokens(), N.final_scale()
    first = np.load("detector.npz")
    think_w, think_mid = first["think"], float(first["think_mid"])  # the version the tested edits used
    gate = N.bf16(KAPPA * (d["stuck"] - (float(d["stuck_mid"]) + threshold) * reader))
    up = N.bf16(think_w - think_mid * reader)
    X, y, close = stuck_rows()
    g, u = X @ gate, X @ up
    activation = silu(g) * u
    typical = float(np.median(activation[y == 2]))
    print("share of stuck rows with the gate open %.3f" % np.mean(g[y == 2] > 0))
    print("activation: stuck median %.2f p10 %.2f; healthy p99.9 %.3f max %.2f; answer min %.2f max %.2f"
          % (typical, np.percentile(activation[y == 2], 10), np.percentile(activation[y == 0], 99.9),
             activation[y == 0].max(), activation[y == 1].min(), activation[y == 1].max()))
    exit_vector, mean_side, max_side = N.logit_vector({CLOSE_THINK: 1.0}, frequent, scale, RMS)
    print("exit vector norm per logit %.3f; side effect mean %.4f max %.4f"
          % (np.linalg.norm(exit_vector), mean_side, max_side))
    per_unit = boost / typical
    after = close + activation * per_unit
    for label, rows in (("stuck", y == 2), ("healthy thinking", y == 0), ("answer", y == 1)):
        print(label, "rows where </think> reaches logprob -1: %.4f; reaches -4: %.4f"
              % (np.mean(after[rows] > -1), np.mean(after[rows] > -4)))
    neurons = [(EXIT_NEURON, gate, up, N.bf16(exit_vector * per_unit))]
    if wait_bias:
        neurons.append(wait_neuron(reader, frequent, scale, wait_bias))
    if os.environ.get("CLOCK_TOKENS"):
        clock = np.load("clock.npz")
        limit = float(np.log(float(os.environ["CLOCK_TOKENS"])))
        slope = 6.0
        clock_gate = N.bf16(slope * (clock["w"] + (float(clock["bias"]) - limit) * reader))
        at_full = silu(slope * 0.4) * 1.0  # activation once the clock reads 1.5 times the limit
        neurons.append((THIRD_NEURON, clock_gate, N.bf16(think_w - think_mid * reader),
                        N.bf16(exit_vector * (float(os.environ.get("CLOCK_BOOST", 16)) / at_full))))
        print("clock neuron at", os.environ["CLOCK_TOKENS"], "tokens")
    if box:
        box_boost, box_threshold = box
        box_gate = N.bf16(KAPPA * (d["answer"] - (float(d["answer_mid"]) + box_threshold) * reader))
        box_up = N.bf16(reader)  # about 1 everywhere; the gate alone decides
        XH, yH = hard_rows()
        a3 = silu(XH @ box_gate) * (XH @ box_up)
        typical3 = float(np.median(a3[yH == 3]))
        print("box neuron: answer-stuck median %.2f, p10 %.2f; healthy answer p99.9 %.3f; thinking max %.3f"
              % (typical3, np.percentile(a3[yH == 3], 10), np.percentile(a3[yH == 1], 99.9), a3[yH == 4].max()))
        box_vector, _, _ = N.logit_vector({BACKSLASH: 1.0}, frequent, scale, RMS)
        neurons.append((THIRD_NEURON, box_gate, box_up, N.bf16(box_vector * box_boost / typical3)))
    N.write(name, neurons)
    print("written", name, "with", len(neurons), "neurons")


def stack(name, boost, threshold, wait_bias):
    """Builds the exit neuron and the Wait neuron on Astra's model, from detector_astra.npz.

    DETECTOR names another detector file. ALONE=1 leaves Astra's layers 15 and 19 out of the
    edit folder, which gives the two neurons on the unedited model.
    """
    d = np.load(os.environ.get("DETECTOR", "detector_astra.npz"))
    reader = d["reader"]
    frequent, scale = frequent_tokens(), N.final_scale()
    gate = N.bf16(KAPPA * (d["stuck"] - (float(d["stuck_mid"]) + threshold) * reader))
    up = N.bf16(d["think"] - float(d["think_mid"]) * reader)
    at_stuck = silu(KAPPA * (0.8 - threshold)) * 0.5  # a typical stuck row: stuck score 0.8, thinking score about 0.5
    exit_vector, _, _ = N.logit_vector({CLOSE_THINK: 1.0}, frequent, scale, RMS)
    neurons = [(EXIT_NEURON, gate, up, N.bf16(exit_vector * boost / at_stuck))]
    if wait_bias:
        neurons.append(wait_neuron(reader, frequent, scale, wait_bias))
    N.write(name, neurons)
    if os.environ.get("ALONE") != "1":
        copy_astra_layers(name)
    print("written", name, len(os.listdir(f"edits/{name}")), "tensors; activation at a typical stuck row", at_stuck)


def wait_only():
    """Builds s4_wait: Astra's edit with the steady Wait neuron and no exit neuron."""
    reader = np.load("detector_astra.npz")["reader"]
    N.write("s4_wait", [wait_neuron(reader, frequent_tokens(), N.final_scale(), -4.0)])
    copy_astra_layers("s4_wait")
    print("written", len(os.listdir("edits/s4_wait")), "tensors")


def const(name="s3_const", push=8.0):
    """Builds the control with no detector: a constant Wait -4 and a constant push on </think>."""
    reader = np.load("detector_astra.npz")["reader"]
    frequent, scale = frequent_tokens(), N.final_scale()
    exit_vector, _, _ = N.logit_vector({CLOSE_THINK: push}, frequent, scale, RMS)
    N.write(name, [(EXIT_NEURON, *steady(reader, exit_vector)), wait_neuron(reader, frequent, scale, -4.0)])
    copy_astra_layers(name)
    print("written", name, push, len(os.listdir(f"edits/{name}")), "tensors")


def replace_column(name, parent, neuron, column):
    """Copies the parent edit to edits/name with one layer 23 output column replaced."""
    os.makedirs(f"edits/{name}", exist_ok=True)
    for path in glob.glob(f"edits/{parent}/*.npy"):
        shutil.copy(path, f"edits/{name}/")
    down = np.load(f"edits/{parent}/{DOWN}")
    down[:, neuron] = column
    np.save(f"edits/{name}/{DOWN}", down)


def tail():
    """Builds the edits that push the end of an answer down, by changing output columns only.

    s6 and s7 add the two end tokens to the Wait neuron's targets. s8 and s9 give the exit neuron
    a second job. Its up row is positive in thinking and negative in answers, so a push of -k on
    the end tokens at a thinking row becomes about +2k at a stuck answer row: an answer that is
    running on is told to stop.
    """
    frequent, scale = frequent_tokens(), N.final_scale()
    # s4_wait has no exit neuron, so s7 is the Wait neuron alone with the end tokens held down
    arms = (("s6_t15", 1.5, "s2_t50"), ("s6_t3", 3.0, "s2_t50"), ("s7_t3", 3.0, "s4_wait"))
    for name, push, parent in arms:
        if os.path.isdir(f"edits/{name}"):
            continue
        targets = {t: -4.0 for t in WAIT_TOKENS}
        targets.update({END_TOKENS[0]: -push, END_TOKENS[1]: -push, CLOSE_THINK: 0.0})
        vector, mean_side, max_side = N.logit_vector(targets, frequent, scale, RMS)
        replace_column(name, parent, WAIT_NEURON, N.bf16(vector / N.STEADY_ACTIVATION))
        print(name, "side effect mean", round(mean_side, 3), "max", round(max_side, 3))
    at_stuck = silu(KAPPA * (0.8 - 0.5)) * 0.5
    for name, exit_push, stop_push, parent in (("s8_both", 16.0, 4.0, "s6_t3"), ("s9_answer", 0.0, 4.0, "s6_t3")):
        if os.path.isdir(f"edits/{name}"):
            continue
        targets = {END_TOKENS[0]: -stop_push, END_TOKENS[1]: -stop_push, CLOSE_THINK: exit_push}
        vector, mean_side, max_side = N.logit_vector(targets, frequent, scale, RMS)
        replace_column(name, parent, EXIT_NEURON, N.bf16(vector / at_stuck))
        print(name, "side effect mean", round(mean_side, 3), "max", round(max_side, 3))


def arms():
    """Builds the arms that keep the stacked edit's two neurons and change Astra's layers.

    h15 and h19 keep one of Astra's two layers, a3_s2 halves Astra's change (strength 3 in its
    formula), and ed_s2 uses the editor's directions in place of Astra's.
    """
    layer_23 = glob.glob("edits/s2_t50/*layers.23*.npy")

    def file(layer):
        return f"model.language_model.layers.{layer}.mlp.down_proj.weight.npy"

    def arm(folder, tensors):
        os.makedirs(f"edits/{folder}", exist_ok=True)
        for path in layer_23:
            shutil.copy(path, f"edits/{folder}/")
        for name, value in tensors.items():
            np.save(f"edits/{folder}/{name}", value)
        print(folder, sorted(os.listdir(f"edits/{folder}"))[:5])

    s2 = {layer: np.load(f"edits/s2_t50/{file(layer)}") for layer in (15, 19)}
    arm("h15", {file(15): s2[15]})
    arm("h19", {file(19): s2[19]})
    editor = "../auto_edit/runs/qwen_v2/models/r1_direction_L19_L15_s6"
    arm("ed_s2", {file(layer): np.load(f"{editor}/{file(layer)}") for layer in (15, 19)})
    half = {}
    for layer in (15, 19):
        base = load(file(layer)[:-4])
        half[file(layer)] = base + (s2[layer] - base) / 2
    arm("a3_s2", half)


if __name__ == "__main__":
    family, args = sys.argv[1], sys.argv[2:]
    if family == "bias":
        bias()
    elif family == "exit":
        box = (float(args[4]), float(args[5])) if len(args) > 4 else None
        exit_neuron(args[0], float(args[1]), float(args[2]), float(args[3]), box)
    elif family == "stack":
        stack(args[0], float(args[1]), float(args[2]), float(args[3]))
    elif family == "wait":
        wait_only()
    elif family == "const":
        const(*args[:1], *(float(a) for a in args[1:2]))
    elif family == "tail":
        tail()
    elif family == "arms":
        arms()
    else:
        sys.exit(f"family must be bias, exit, stack, wait, const, tail or arms, is {family}.")
