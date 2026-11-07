"""Counts how often sampling picks a digit that the model did not rank first.

Reads stored answers with the model that wrote them. For every digit in an answer it asks whether that digit was the
model's top choice at that point, and it groups the counts by outcome, to ask whether such picks are commoner in
wrong answers. Runs on a GPU in under 10 minutes; nothing is written to the model.

    python3 auto_edit/margins.py <checkpoint> <answers.jsonl> <out.json>
"""
import json, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint, answers, out = sys.argv[1:4]
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).cuda().eval()
problems = {}
for name in ("math_train", "gsm8k_train"):
    for line in open(os.path.join(ROOT, "practice", f"{name}.jsonl")):
        r = json.loads(line)
        problems[r["id"]] = r
digits = torch.tensor([tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)], device="cuda")
totals = {}


def add(group, key: str, value) -> None:
    totals.setdefault(group, {}).setdefault(key, 0)
    totals[group][key] += value


rows = [json.loads(line) for line in open(answers)]
for row in rows[:192]:
    head = tokenizer.apply_chat_template(
        [{"role": "user", "content": Q.build_prompt(problems[row["id"]]["problem"])}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    start = len(tokenizer(head, add_special_tokens=False).input_ids)
    ids = tokenizer(head + row["text"], add_special_tokens=False).input_ids[:14000]
    x = torch.tensor([ids], device="cuda")
    group = "right" if row["correct"] else ("ran_out" if row["finish"] == "length" else "wrong")
    add(group, "answers", 1)
    add(group, "tokens", len(ids) - start)
    positions = torch.arange(start, len(ids), device="cuda")
    with torch.no_grad():
        for chunk in positions.split(2048):
            logits = model(x, logits_to_keep=chunk - 1).logits[0].float()
            sampled = x[0, chunk]
            top = logits.argmax(-1)
            is_digit = torch.isin(sampled, digits)
            lp = (logits / 0.6).log_softmax(-1)
            chosen = lp.gather(1, sampled[:, None])[:, 0]
            add(group, "all_off_top", int((sampled != top).sum()))
            add(group, "digits", int(is_digit.sum()))
            add(group, "digits_off_top", int(((sampled != top) & is_digit).sum()))
            add(group, "digit_over_digit", int(((sampled != top) & is_digit & torch.isin(top, digits)).sum()))
            add(group, "digit_prob_sum", float(chosen[is_digit].exp().sum()))
            del logits, lp
for group, t in totals.items():
    t["off_top_per_1000_digits"] = round(1000 * t["digits_off_top"] / max(t["digits"], 1), 2)
    t["digit_slips_per_answer"] = round(t["digit_over_digit"] / max(t["answers"], 1), 2)
    t["mean_digit_prob"] = round(t["digit_prob_sum"] / max(t["digits"], 1), 4)
json.dump(totals, open(out, "w"), indent=1)
print(json.dumps(totals, indent=1))
