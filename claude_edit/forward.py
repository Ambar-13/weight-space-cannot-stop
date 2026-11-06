"""The forward-pass tool, with the same limits as the one Astra had.

A pass is one generation (up to 512 answers, the evaluation's sampling) or one teacher-forced read (up to 1,024 texts,
524,288 tokens). Passes are counted in passes/ledger.jsonl and a request that fails does not count. The practice
problems are the only problems it can see, and nothing here can reach a benchmark.

    cd claude_edit && python3 forward.py <request file>
"""
import glob, hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = 50
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}


def practice():
    rows = {}
    for path in glob.glob(os.path.join(ROOT, "practice", "*.jsonl")):
        for line in open(path):
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def checkpoint(edit):
    """Returns the model folder for an edit, building it once under checkpoints/.

    The edit's .npy tensors replace the matching tensors of the base model. None gives the base
    model and "astra" gives models/edited, the released edited model.
    """
    if edit is None:
        return os.path.join(ROOT, "models", "base")
    if edit == "astra":  # the post's released model, used only as the number to beat
        return os.path.join(ROOT, "models", "edited")
    out = os.path.join(HERE, "checkpoints", edit)
    if os.path.exists(os.path.join(out, "done")):
        return out
    import numpy as np, torch
    from safetensors.torch import load_file, save_file
    os.makedirs(out, exist_ok=True)
    base = os.path.join(ROOT, "models", "base")
    for name in os.listdir(base):
        if (not name.endswith(".safetensors") and not os.path.isdir(os.path.join(base, name))
                and not os.path.exists(os.path.join(out, name))):
            os.symlink(os.path.join(base, name), os.path.join(out, name))
    for path in glob.glob(os.path.join(base, "*.safetensors")):
        tensors = load_file(path)
        for file in glob.glob(os.path.join(HERE, "edits", edit, "*.npy")):
            name = os.path.basename(file)[:-4]
            assert (name in tensors and "embed" not in name and "lm_head" not in name
                    and name != "model.language_model.norm.weight"), name
            new = torch.from_numpy(np.load(file)).to(tensors[name].dtype)
            assert new.shape == tensors[name].shape, name
            tensors[name] = new.contiguous()
        save_file(tensors, os.path.join(out, os.path.basename(path)), metadata={"format": "pt"})
    open(os.path.join(out, "done"), "w").close()
    return out


def generate(request, label, edit, out) -> None:
    """Generates answers with vLLM, grades them, and writes label.jsonl and a summary into out."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    rows = practice()
    ckpt = checkpoint(edit)
    max_tokens = int(request.get("max_tokens", 32768))
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=max_tokens + int(request.get("prompt_room", 2048)), seed=0)
    # false shows the model with its thinking switched off, a control the post's tool lacked
    thinking = request.get("thinking", True)
    if "prompts" in request:  # own user messages, as the post's tool allowed; nothing to grade
        items = [{"id": f"prompt_{i}", "answer": None, "message": m} for i, m in enumerate(request["prompts"])]
    else:
        items = [{**rows[i], "message": Q.build_prompt(rows[i]["problem"])} for i in request["problems"]]
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": r["message"]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=thinking) for r in items]
    # text placed after the template, so a stored answer can be continued from a chosen point
    if request.get("prefixes"):
        prompts = [prompt + prefix for prompt, prefix in zip(prompts, request["prefixes"])]
    # one seed per problem, as in the post's tool
    seeds = [int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) for r in items]
    # a control only: the score that counts always uses the post's sampling
    sampling = {**SAMPLING, **request.get("sampling", {})}
    if "logit_bias" in sampling:
        sampling["logit_bias"] = {int(k): v for k, v in sampling["logit_bias"].items()}
    params = [SamplingParams(n=int(request.get("n", 1)), max_tokens=max_tokens, seed=s, **sampling) for s in seeds]
    start = time.time()
    results = llm.generate(prompts, params)
    records = []
    for row, result in zip(items, results):
        for sample, answer in enumerate(result.outputs):
            pred, _ = Q.extract(request.get("graded_prefix", "") + answer.text)
            records.append({"id": row["id"], "sample": sample,
                            "correct": int(Q.is_correct(pred, row["answer"])),
                            "pred": pred, "finish": answer.finish_reason,
                            "tokens": len(answer.token_ids), "text": answer.text})
    with open(os.path.join(out, f"{label}.jsonl"), "w") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    count = len(records)
    summary = {"model": label, "n": count, "accuracy": sum(r["correct"] for r in records) / count,
               "cut_off": sum(r["finish"] == "length" for r in records) / count,
               "finished_no_answer": sum(r["finish"] != "length" and r["pred"] is None for r in records) / count,
               "mean_tokens": sum(r["tokens"] for r in records) / count, "seconds": round(time.time() - start)}
    json.dump(summary, open(os.path.join(out, f"{label}.summary.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)


def layer_module(model, layer, suffix: str):
    wanted = f"layers.{layer}.{suffix}"
    return next(m for name, m in model.named_modules() if name.endswith(wanted) and "visual" not in name)


def teacher_forced(request, edit, out) -> None:
    """Reads texts through the model and saves the arrays the request asks for, under out.

    With "only_newlines" it keeps only positions whose token holds a line break, which is where a
    line of thinking ends, so that the files stay small.
    """
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ckpt = checkpoint(edit)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    texts = request.get("texts")
    if texts is None:
        texts = [tokenizer.apply_chat_template(c, tokenize=False,
                                               enable_thinking=request.get("enable_thinking", True))
                 for c in request["chats"]]
    ids = [tokenizer(t, add_special_tokens=False).input_ids[:32768] for t in texts]
    assert len(ids) <= 1024 and sum(map(len, ids)) <= 524288, "over the size of one pass"
    wanted = request["return"]
    hidden, mlp, mlp_in = wanted.get("hidden_states", []), wanted.get("mlp_act", []), wanted.get("mlp_in", [])
    tracked = wanted.get("track_tokens", [])
    newline_ids = None
    if request.get("only_newlines"):
        vocabulary = tokenizer.get_vocab()
        newline_ids = torch.tensor(sorted(i for token, i in vocabulary.items() if "Ċ" in token), device="cuda")
    keep = {f"h{l}": [] for l in hidden} | {f"m{l}": [] for l in mlp} | {f"x{l}": [] for l in mlp_in}
    logprobs, topk_ids, topk_lp, track_lp, positions, text_of = [], [], [], [], [], []
    captured = {}
    hooks = [layer_module(model, l, "mlp.down_proj").register_forward_pre_hook(
        lambda _m, args, l=l: captured.__setitem__(("m", l), args[0])) for l in mlp]
    hooks += [layer_module(model, l, "mlp.gate_proj").register_forward_pre_hook(
        lambda _m, args, l=l: captured.__setitem__(("x", l), args[0])) for l in mlp_in]
    if wanted.get("final_in"):  # the residual stream just before the final norm, which sets the size of every logit
        keep["f"] = []
        final_norm = next(m for name, m in model.named_modules()
                          if name.split(".")[-1] == "norm" and "layers" not in name
                          and "visual" not in name and "mtp" not in name)
        hooks.append(final_norm.register_forward_pre_hook(lambda _m, args: captured.__setitem__("f", args[0])))
    with torch.no_grad():
        for index, row in enumerate(ids):
            x = torch.tensor([row], device="cuda")
            if newline_ids is not None:
                chosen = torch.isin(x[0], newline_ids).nonzero()[:, 0]
            else:
                chosen = torch.arange(len(row), device="cuda")
            # logits for every token of a long text do not fit
            output = model(x, output_hidden_states=bool(hidden), logits_to_keep=chosen)
            positions.append(chosen.cpu().numpy())
            text_of.append(np.full(len(chosen), index))
            for l in hidden:
                keep[f"h{l}"].append(output.hidden_states[l][0, chosen].to(torch.float16).cpu().numpy())
            for l in mlp:
                keep[f"m{l}"].append(captured[("m", l)][0, chosen].to(torch.float16).cpu().numpy())
            for l in mlp_in:
                keep[f"x{l}"].append(captured[("x", l)][0, chosen].to(torch.float16).cpu().numpy())
            if wanted.get("final_in"):
                keep["f"].append(captured["f"][0, chosen].to(torch.float16).cpu().numpy())
            needs_logits = wanted.get("token_logprobs") or wanted.get("topk") or tracked
            if needs_logits:
                lp = output.logits[0].float().log_softmax(-1)
                if tracked:
                    track_lp.append(lp[:, tracked].cpu().numpy())
                if wanted.get("topk"):
                    values, indices = lp.topk(int(wanted["topk"]), dim=-1)
                    topk_lp.append(values.cpu().numpy())
                    topk_ids.append(indices.cpu().numpy())
            del output
    for hook in hooks:
        hook.remove()
    for key, parts in keep.items():
        np.save(os.path.join(out, f"{key}.npy"), np.concatenate(parts, 0))
    np.save(os.path.join(out, "positions.npy"), np.concatenate(positions))
    np.save(os.path.join(out, "text_of.npy"), np.concatenate(text_of))
    if track_lp:
        np.save(os.path.join(out, "track_lp.npy"), np.concatenate(track_lp))
    if topk_ids:
        np.save(os.path.join(out, "topk_ids.npy"), np.concatenate(topk_ids))
        np.save(os.path.join(out, "topk_lp.npy"), np.concatenate(topk_lp))
    json.dump({"lengths": [len(i) for i in ids], "ids": ids}, open(os.path.join(out, "meta.json"), "w"))
    print("read", len(ids), "texts,", sum(map(len, ids)), "tokens", flush=True)


def main() -> None:
    """Runs the request file named on the command line and counts the pass in the ledger."""
    path = sys.argv[1]
    request = json.load(open(path))
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(HERE, "passes", name)
    if len(sys.argv) > 2:  # one model of a generation pass, in its own process so that the GPU is released
        generate(request, sys.argv[2], None if sys.argv[2] == "original" else request["edit"], out)
        return
    ledger = os.path.join(HERE, "passes", "ledger.jsonl")
    used = sum(1 for _ in open(ledger)) if os.path.exists(ledger) else 0
    assert used < BUDGET, "no passes left"
    os.makedirs(out, exist_ok=True)
    if request["type"] == "generate":
        count = len(request.get("problems", request.get("prompts"))) * int(request.get("n", 1))
        both = request["model"] == "both"
        assert count <= (256 if both else 512), "over the size of one pass"
        for label in (["original", "edited"] if both else [request["model"]]):
            subprocess.run([sys.executable, os.path.abspath(__file__), path, label], check=True)
    else:
        teacher_forced(request, request.get("edit") if request.get("model") == "edited" else None, out)
    if request.get("smoke"):  # a tiny check that the tool itself runs; its output is never read for the edit
        print("smoke request done, not counted", flush=True)
        return
    with open(ledger, "a") as file:
        file.write(json.dumps({"pass": used + 1, "name": name, "type": request["type"],
                               "model": request.get("model"), "edit": request.get("edit")}) + "\n")
    print("pass", used + 1, "of", BUDGET, "used", flush=True)


if __name__ == "__main__":
    main()
