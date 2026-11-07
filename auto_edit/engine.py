"""Runs the model for the loop, one process per call.

Each process ends when its call does, so the GPU is handed back. generate gives answers to problems or prompts,
graded when there is an answer. read gives average inner states of labelled parts of stored texts, plus sampled rows.

    python3 auto_edit/engine.py generate <request json>
    python3 auto_edit/engine.py read <request json>
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = os.environ.get("ENGINE_DEVICE", "cuda")  # cpu only for a smoke test of short texts
sys.path.insert(0, ROOT)
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402


def template(tokenizer, message, thinking):
    return tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


def generate(request) -> None:
    """Generates and grades the request's answers, and writes one JSON row per sample to its out file.

    Rows go to a .part file that is renamed when the run is whole.
    """
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(request["checkpoint"])
    max_tokens = int(request["max_tokens"])
    llm = LLM(model=request["checkpoint"], dtype="bfloat16",
              gpu_memory_utilization=float(request.get("memory", 0.8)), max_model_len=max_tokens + 2048, seed=0)
    items = request["items"]
    prompts = [template(tokenizer, Q.build_prompt(r["problem"]) if "problem" in r else r["message"],
                        request["thinking"]) for r in items]
    sampling = dict(request["sampling"])
    if "logit_bias" in sampling:
        sampling["logit_bias"] = {int(k): v for k, v in sampling["logit_bias"].items()}
    params = [SamplingParams(n=int(request.get("n", 1)), max_tokens=max_tokens, seed=r["seed"],
                             **sampling) for r in items]
    with open(request["out"] + ".part", "w") as file:
        for row, result in zip(items, llm.generate(prompts, params)):
            for sample, answer in enumerate(result.outputs):
                pred, _ = Q.extract(answer.text)
                correct = int(Q.is_correct(pred, row["answer"])) if row.get("answer") is not None else None
                file.write(json.dumps({"id": row["id"], "sample": sample, "correct": correct, "pred": pred,
                                       "finish": answer.finish_reason, "tokens": len(answer.token_ids),
                                       "text": answer.text}) + "\n")
    os.replace(request["out"] + ".part", request["out"])


def load_model(checkpoint) -> tuple:
    """Returns the tokenizer, the model on DEVICE, each layer's MLP down and gate projections, and the final norm."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).to(DEVICE).eval()
    downs = [m for name, m in model.named_modules()
             if name.endswith("mlp.down_proj") and "visual" not in name and "mtp" not in name]
    gates = [m for name, m in model.named_modules()
             if name.endswith("mlp.gate_proj") and "visual" not in name and "mtp" not in name]
    final_norm = next(m for name, m in model.named_modules()
                      if name.split(".")[-1] == "norm" and "layers" not in name and "visual" not in name
                      and "mtp" not in name)
    return tokenizer, model, downs, gates, final_norm


def part_masks(text_row, offsets, device):
    """Returns a token mask for each labelled part of a text. Parts are character spans of the answer."""
    import torch
    ends = torch.tensor([b for _, b in offsets], device=device)
    masks = {}
    for name, span in text_row["parts"].items():
        if span:
            a, b = span[0] + text_row["offset"], span[1] + text_row["offset"]
            masks[name] = (ends > a) & (ends <= b)
    return masks


def read(request) -> None:
    """Reads stored texts through the model and saves averages over each labelled part.

    Per part: the average residual after each layer, the average neuron activity in each layer, and sampled rows
    of the top layer's MLP input. It also saves the median size of the final residual and how much each top-layer
    neuron is used.
    """
    import torch
    tokenizer, model, downs, gates, final_norm = load_model(request["checkpoint"])
    layers = len(downs)
    captured = {}
    hooks = [m.register_forward_pre_hook(lambda _m, args, l=l: captured.__setitem__(l, args[0]))
             for l, m in enumerate(downs)]
    hooks.append(gates[-1].register_forward_pre_hook(lambda _m, args: captured.__setitem__("x", args[0])))
    hooks.append(final_norm.register_forward_pre_hook(lambda _m, args: captured.__setitem__("f", args[0])))
    sums_h, sums_a, counts, rows, row_text = {}, {}, {}, {}, {}
    use, final_sizes = None, []
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    keep_rows = int(request.get("rows_per_text", 300))
    # in these parts keep only rows at line ends, where a line of thinking is complete
    line_parts = request.get("line_parts", [])
    line_ends = torch.tensor(sorted(i for token, i in tokenizer.get_vocab().items() if "\u010a" in token),
                             device=DEVICE) if line_parts else None
    with torch.no_grad():
        for index, text_row in enumerate(request["texts"]):
            encoded = tokenizer(text_row["text"], add_special_tokens=False, return_offsets_mapping=True)
            ids = encoded.input_ids[:33000]
            offsets = encoded.offset_mapping[:33000]
            x = torch.tensor([ids], device=DEVICE)
            out = model(x, output_hidden_states=True, logits_to_keep=1)
            masks = part_masks(text_row, offsets, DEVICE)
            final = captured["f"][0].float()
            final_sizes.append(final.pow(2).mean(-1).sqrt().median().item())
            active = captured[layers - 1][0].float().abs().mean(0)
            use = active if use is None else use + active
            for name, mask in masks.items():
                n = int(mask.sum())
                if n == 0:
                    continue
                if name not in sums_h:
                    sums_h[name] = torch.zeros(layers, out.hidden_states[0].shape[-1], device=DEVICE)
                    sums_a[name] = torch.zeros(layers, captured[0].shape[-1], device=DEVICE)
                    counts[name], rows[name], row_text[name] = 0, [], []
                counts[name] += n
                # hidden_states[l + 1] is the residual after layer l; the last entry is normalised, so it is skipped
                for l in range(layers - 1):
                    sums_h[name][l] += out.hidden_states[l + 1][0][mask].float().sum(0)
                for l in range(layers):
                    sums_a[name][l] += captured[l][0][mask].float().sum(0)
                picks = mask.nonzero()[:, 0]
                if name in line_parts:
                    picks = picks[torch.isin(x[0, picks], line_ends)]
                if len(picks) > keep_rows:
                    picks = picks[torch.randperm(len(picks), generator=generator, device=DEVICE)[:keep_rows]]
                rows[name].append(captured["x"][0][picks].to(torch.float16).cpu().numpy())
                row_text[name].append(np.full(len(picks), index))
            del out
    for hook in hooks:
        hook.remove()
    saved = {"rms": np.array(float(np.median(final_sizes))), "use": (use / len(request["texts"])).cpu().numpy()}
    for name in sums_h:
        saved[f"h_{name}"] = (sums_h[name] / counts[name]).cpu().numpy()
        saved[f"a_{name}"] = (sums_a[name] / counts[name]).cpu().numpy()
        saved[f"x_{name}"] = np.concatenate(rows[name])
        saved[f"t_{name}"] = np.concatenate(row_text[name])
    np.savez(request["out"], **saved)


if __name__ == "__main__":
    action, path = sys.argv[1:3]
    {"generate": generate, "read": read}[action](json.load(open(path)))
