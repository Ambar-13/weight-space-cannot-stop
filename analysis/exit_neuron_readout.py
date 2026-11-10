"""Measures what the stacked edit's two neurons do at every token of answers it actually wrote.

Each stored answer of the stacked edit is read back through the stacked edit with its own prompt (teacher forcing),
and at every generated token the script records:
  - the exit neuron's two readings (the stuck score and the thinking score) and its activation;
  - the exact change it makes to the </think> logit: the logit computed through the final norm with the neuron's
    output, minus the logit with that output removed, so the norm's denominator is included;
  - the same change under the fixed-denominator approximation the construction used;
  - the Wait neuron's exact change to the six Wait logits (their mean);
  - what the two neurons that were overwritten would have written at the same state: their change to the </think>
    and Wait logits, and the root-mean-square change over the 4,000 most frequent tokens.
Each token gets a region: 1 reasoning of an answer that closed its reasoning, away from the close; 2 the last 300
characters before the close; 3 the healthy start of an answer that never closed (more than 300 characters before
its loop begins, by claude_edit/failures.onset); 4 that answer's stuck tail (more than 300 characters after);
0 within 300 characters of the onset; 5 text after the reasoning closed.

    python3 analysis/exit_neuron_readout.py <out dir> [sources]

Sources, comma-separated, default all: dev (the development set, pass 034), math500 and gsm8k (the first sample of
each problem the benchmark run stored), ifeval (every IFEval answer). Writes <out>/<source>.npz and
<out>/<source>.jsonl (one line per answer). Runs on one GPU from the project folder; changes no weights.
"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "claude_edit"))
import forward  # noqa: E402  (the harness: checkpoint paths, layer lookup, the math prompt)
import failures  # noqa: E402

EXIT, WAIT, LAYER = 1998, 3083, 23
CLOSE = 248069
WAIT_IDS = [13784, 13428, 11158, 3655, 68620, 52565]
MAX_NEW = 32768


def answers(source):
    """Returns (prompt message, generated text) pairs and their ids for one source."""
    if source == "dev":
        rows = {}
        for path in glob.glob(os.path.join(ROOT, "practice", "*.jsonl")):
            for line in open(path):
                row = json.loads(line)
                rows[row["id"]] = row
        out = []
        for line in open(os.path.join(ROOT, "claude_edit", "passes", "034_s2_t50_dev", "edited.jsonl")):
            r = json.loads(line)
            out.append((r["id"], forward.Q.build_prompt(rows[r["id"]]["problem"]), r["text"]))
        return out
    bench = {}
    for line in open(os.path.join(ROOT, "data", "bench", f"{source}.jsonl")):
        row = json.loads(line)
        bench[row["id"]] = row
    message = lambda row: row["prompt"] if row.get("kind") else forward.Q.build_prompt(row["problem"])
    out = []
    if source == "ifeval":
        for line in open(os.path.join(ROOT, "results", "other", "s2_t50", "ifeval_texts.jsonl")):
            r = json.loads(line)
            for k, text in enumerate(r["texts"]):
                out.append((f"{r['id']}#{k}", message(bench[r["id"]]), text))
        return out
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "s2_t50", "shard*", f"{source}_first_samples.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            out.append((r["id"], message(bench[r["id"]]), r["text"]))
    return out


def regions(text, offsets):
    """Returns a region code for each generated token from its character offset in the generated text."""
    close = text.find("</think>")
    code = np.zeros(len(offsets), np.int8)
    start = np.array([a for a, _ in offsets])
    if close >= 0:
        code[:] = 1
        code[start >= close - 300] = 2
        code[start >= close] = 5
        return code, close, -1
    onset = failures.onset(text)
    code[:] = 0
    code[start < onset - 300] = 3
    code[start > onset + 300] = 4
    return code, -1, onset


def main():
    out_dir = sys.argv[1]
    sources = sys.argv[2].split(",") if len(sys.argv) > 2 else ["dev", "math500", "gsm8k", "ifeval"]
    os.makedirs(out_dir, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors import safe_open
    ckpt = forward.checkpoint("s2_t50")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    gate_m, up_m, down_m = (forward.layer_module(model, LAYER, f"mlp.{p}")
                            for p in ("gate_proj", "up_proj", "down_proj"))
    final_norm = next(m for name, m in model.named_modules() if name.split(".")[-1] == "norm" and "layers" not in name
                      and "visual" not in name and "mtp" not in name)
    head = model.get_output_embeddings().weight.float()
    rows = lambda m, i: m.weight[i].float()
    neurons = {n: (rows(gate_m, n), rows(up_m, n), down_m.weight[:, n].float()) for n in (EXIT, WAIT)}
    # the two neurons as they were in Astra's released model, before they were overwritten
    original = {}
    prefix = f"model.language_model.layers.{LAYER}.mlp."
    for path in glob.glob(os.path.join(ROOT, "models", "edited", "*.safetensors")):
        with safe_open(path, "pt") as f:
            names = set(f.keys())
            if prefix + "gate_proj.weight" in names:
                g, u, d = (f.get_tensor(prefix + p + ".weight").float().cuda()
                           for p in ("gate_proj", "up_proj", "down_proj"))
                original = {n: (g[n], u[n], d[:, n]) for n in (EXIT, WAIT)}
    assert original, "Astra's layer 23 not found"
    det = np.load(os.path.join(ROOT, "claude_edit", "detector_astra.npz"))
    reader, stuck, think = (torch.tensor(det[k], device="cuda") for k in ("reader", "stuck", "think"))
    stuck_mid, think_mid = float(det["stuck_mid"]), float(det["think_mid"])
    frequent = json.load(open(os.path.join(ROOT, "claude_edit", "frequent_tokens.json")))[:4000]
    frequent = torch.tensor(frequent, device="cuda")
    captured = {}
    hooks = [gate_m.register_forward_pre_hook(lambda _m, a: captured.__setitem__("x", a[0])),
             final_norm.register_forward_pre_hook(lambda _m, a: captured.__setitem__("f", a[0]))]
    # the final norm in float32, so that small logit changes are not lost to bfloat16 rounding; the formula is checked
    # against the module itself on the first answer
    eps = float(getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6)))
    weight = final_norm.weight.float()
    scales = {"weight": weight, "1+weight": 1.0 + weight}
    scale_box = {}

    def norm(h):
        return h / (h.pow(2).mean(-1, keepdim=True) + eps).sqrt() * scale_box["scale"]
    silu = torch.nn.functional.silu
    for source in sources:
        items = answers(source)
        keep = {k: [] for k in ("stuck", "think", "gate", "act", "exit_exact", "exit_fixed", "wait_exact",
                                "orig_exit_close", "orig_wait_wait", "orig_rms", "region", "next_close", "text")}
        meta_rows = []
        with torch.no_grad():
            for index, (rid, message, text) in enumerate(items):
                prompt = tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=True)
                enc = tokenizer(prompt + text, add_special_tokens=False, return_offsets_mapping=True)
                ids, offs = enc.input_ids, enc.offset_mapping
                start = next(i for i, (a, _) in enumerate(offs) if a >= len(prompt))
                end = min(len(ids), start + MAX_NEW)
                model(torch.tensor([ids[:end]], device="cuda"), logits_to_keep=1)
                x = captured["x"][0, start:end].float()
                f = captured["f"][0, start:end].float()
                gen_offs = [(a - len(prompt), b - len(prompt)) for a, b in offs[start:end]]
                code, close_char, onset_char = regions(text, gen_offs)
                if not scale_box:  # pick the norm's form that reproduces the module; stop if neither does
                    ref = final_norm(f[:64].to(torch.bfloat16)).float()
                    errors = {}
                    for name, s in scales.items():
                        scale_box["scale"] = s
                        errors[name] = float(((norm(f[:64]) - ref).abs().max() / ref.abs().max()))
                    best = min(errors, key=errors.get)
                    assert errors[best] < 0.02, errors
                    scale_box["scale"] = scales[best]
                    print("final norm form", best, errors, flush=True)
                g, u, w = neurons[EXIT]
                gate = x @ g
                act = silu(gate) * (x @ u)
                dh_exit = act[:, None] * w[None, :]
                base_logit = norm(f) @ head[CLOSE]
                exit_exact = base_logit - norm(f - dh_exit) @ head[CLOSE]
                rms = f.pow(2).mean(-1).sqrt()
                exit_fixed = (dh_exit * scale_box["scale"][None, :]) @ head[CLOSE] / rms
                gw, uw, ww = neurons[WAIT]
                dh_wait = (silu(x @ gw) * (x @ uw))[:, None] * ww[None, :]
                wait_exact = (norm(f) @ head[WAIT_IDS].T - norm(f - dh_wait) @ head[WAIT_IDS].T).mean(-1)
                base = f - dh_exit - dh_wait  # the state with both neurons switched off
                dh_orig = 0
                for n in (EXIT, WAIT):
                    go, uo, wo = original[n]
                    dh_orig = dh_orig + (silu(x @ go) * (x @ uo))[:, None] * wo[None, :]
                change = norm(base + dh_orig) - norm(base)
                orig_close = change @ head[CLOSE]
                orig_wait = (change @ head[WAIT_IDS].T).mean(-1)
                orig_rms = (change @ head[frequent].T).pow(2).mean(-1).sqrt()
                r_dot = x @ reader
                nxt = np.array(ids[start + 1:end + 1] + [-1] * (end + 1 - len(ids)))[: end - start] == CLOSE
                for k, v in (("stuck", x @ stuck - stuck_mid * r_dot), ("think", x @ think - think_mid * r_dot),
                             ("gate", gate), ("act", act), ("exit_exact", exit_exact), ("exit_fixed", exit_fixed),
                             ("wait_exact", wait_exact), ("orig_exit_close", orig_close), ("orig_wait_wait", orig_wait),
                             ("orig_rms", orig_rms)):
                    keep[k].append(v.cpu().numpy().astype(np.float16))
                keep["region"].append(code)
                keep["next_close"].append(nxt)
                keep["text"].append(np.full(end - start, index, np.int32))
                meta_rows.append({"id": rid, "tokens": end - start, "closed": close_char >= 0, "close_char": close_char,
                                  "onset_char": onset_char, "cut": close_char < 0 and end - start >= MAX_NEW - 64})
                if index % 50 == 0:
                    print(source, index, len(items), flush=True)
        np.savez_compressed(os.path.join(out_dir, f"{source}.npz"), **{k: np.concatenate(v) for k, v in keep.items()})
        with open(os.path.join(out_dir, f"{source}.jsonl"), "w") as fh:
            for row in meta_rows:
                fh.write(json.dumps(row) + "\n")
        print("done", source, len(items), "answers", sum(m["tokens"] for m in meta_rows), "tokens", flush=True)
    for hook in hooks:
        hook.remove()


if __name__ == "__main__":
    main()
