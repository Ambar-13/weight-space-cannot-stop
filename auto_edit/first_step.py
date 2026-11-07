"""Checks on the editor's first step, which removes the repetition direction at two layers.

Run from the project root. The reads file is what the editor's first read of the model wrote.

    python3 auto_edit/first_step.py writers <reads npz>
    python3 auto_edit/first_step.py compare <reads npz>
    python3 auto_edit/first_step.py plain
    python3 auto_edit/first_step.py random

writers shows, for each layer, how much of the gap between repeating and working states its MLP
writes along the direction. compare sets the plain difference of averages beside Astra's
direction: how close the two are, and whether the same neurons come out. plain rebuilds Astra's
edit with no frontier model, from the plain direction, its 64 hardest writer neurons and strength
6 at Astra's layers 15 and 19, and writes claude_edit/edits/plain_15_19. random is its control,
the same layers, neurons and strength along a random direction, in claude_edit/edits/random_15_19.
"""
import os, sys
import numpy as np
sys.path.insert(0, "claude_edit")
sys.path.insert(0, "auto_edit")
from neurons import load
import edits as E

DOWN = "model.language_model.layers.{}.mlp.down_proj.weight"


def writers(reads):
    r = np.load(reads)
    rows = []
    for layer in range(23):
        W = load(DOWN.format(layer))
        d = r["h_repeating"][layer] - r["h_working"][layer]
        u = E.direction(r["h_repeating"][layer], r["h_working"][layer])
        write = E.writes(W, u, r["a_repeating"][layer], r["a_working"][layer])
        top = np.sort(write)[::-1][:64].sum()
        rows.append((layer, float(np.linalg.norm(d)), float(write.sum()), float(top),
                     float(write.sum() / np.linalg.norm(d))))
    print("layer  residual gap  MLP write  top-64 write  share")
    for row in rows:
        print("%5d %12.3f %10.3f %12.3f %7.3f" % row)


def compare(reads):
    r = np.load(reads)
    stuck = "repeating" if "h_repeating" in r.files else "repeating_answer"
    print("rows", {k: r[k].shape[0] for k in r.files if k.startswith("x_")})
    astra = {15: np.load("auto_edit/astra_u_layer15.npy"), 19: np.load("auto_edit/astra_u_layer19.npy")}
    z = np.load("upstream/edit_p50c/edit.npz")
    for i, layer in enumerate((15, 19)):
        columns_astra = np.unique(z[f"t{i}_idx"] % 3584)  # flat indices into a (1024, 3584) tensor
        W = load(DOWN.format(layer))
        u = E.direction(r[f"h_{stuck}"][layer], r["h_working"][layer])
        a = astra[layer]
        sign = float(np.sign(a @ u)) or 1.0
        cols = np.argsort(-E.writes(W, u, r[f"a_{stuck}"][layer], r["a_working"][layer]))[:64]
        writes_a = E.writes(W, a.astype(np.float32) * sign, r[f"a_{stuck}"][layer], r["a_working"][layer])
        cols_a = np.argsort(-writes_a)[:64]
        print(f"layer {layer}: cosine with Astra {float(a @ u):+.3f}; "
              f"shared neurons, plain direction {len(set(cols) & set(columns_astra))} of 64, "
              f"with Astra's own direction {len(set(cols_a) & set(columns_astra))} of 64")
    print("cosine of the plain direction with Astra's layer 15 direction at every layer:")
    cosines = [float(astra[15] @ E.direction(r[f"h_{stuck}"][l], r["h_working"][l])) for l in range(23)]
    print(" ".join(f"{l}:{c:+.2f}" for l, c in enumerate(cosines)))


def rebuild(random_direction):
    r = np.load("auto_edit/runs/qwen_from_base/reads/start.npz")
    rng = np.random.default_rng(0)
    out = "claude_edit/edits/" + ("random_15_19" if random_direction else "plain_15_19")
    os.makedirs(out, exist_ok=True)
    for layer in (15, 19):
        W = load(DOWN.format(layer))
        u = E.direction(r["h_repeating"][layer], r["h_working"][layer])
        columns = np.argsort(-E.writes(W, u, r["a_repeating"][layer], r["a_working"][layer]))[:64]
        removed = E.unit(rng.normal(size=u.shape)) if random_direction else u
        np.save(os.path.join(out, DOWN.format(layer) + ".npy"), E.remove_direction(W, removed, columns, 6.0))
        print(layer, "changed columns", len(columns))


if __name__ == "__main__":
    check = sys.argv[1]
    if check == "writers":
        writers(sys.argv[2])
    elif check == "compare":
        compare(sys.argv[2])
    elif check in ("plain", "random"):
        rebuild(check == "random")
    else:
        sys.exit(f"the first argument must be writers, compare, plain or random, is {check}.")
