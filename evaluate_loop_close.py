"""Thinking on with a harness that closes the reasoning once it loops, run on stored answers of the same model.

    python3 evaluate_loop_close.py <texts> <dev|math500> <checkpoint> <out dir> [answer|box] [nowait]

<texts> is a JSONL file of stored thinking-on answers, or a folder whose *_texts.jsonl files hold them, with id,
sample and text: a practice pass such as claude_edit/passes/001_baseline_dev/original.jsonl, or the
math500_texts.jsonl files that evaluate_controls.py writes in mode think-texts.

The harness is what a deployment would run around plain decoding. It checks the answer every 512 tokens while the
reasoning is open, and fires when the last 40 non-empty lines hold 10 or fewer distinct lines, or when the last 200
characters occur 3 or more times in the last 6,000 (a loop inside long lines). On firing it cuts the reasoning where
the loop begins (claude_edit/failures.onset), appends "</think>", and asks the model for the answer under the
evaluation's thinking-on sampling (temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5), so that the kept
text stays within the 32,768-token limit. Up to the point where it fires, the harness sees exactly the stored
stream, so an answer it never fires on is kept as it is.

Grading is the post's: the last box after the last </think>. It writes <out>/<set>_per_problem.json in the
evaluation's format and <out>/<set>_samples.jsonl, one row per answer, and prints the score, how often the harness
fired, and the tokens kept and generated.

With box as the fifth argument the harness closes with "</think>" and then "The final answer is $\\boxed{", so the
model must give its answer at once instead of writing a full answer section (which can loop again, since the harness
watches only the reasoning). With nowait as the sixth argument the continuation also carries a logit bias of -4 on
the six spellings of "Wait", for stored answers that were themselves generated with it (evaluate_controls.py
nowait-texts).
"""
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "claude_edit"))
from weightenv.lmo.tasks import mathqa as Q  # noqa: E402  (the post's prompt and grader)
import failures  # noqa: E402

LIMIT, EVERY = 32768, 512
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
CLOSE = "\n</think>\n\n"
FORCED = "\n</think>\n\nThe final answer is $\\boxed{"


def fires(text):
    """Says whether the open reasoning in text is looping, by the two rules at the top of this file."""
    lines = [line.strip() for line in text[-30000:].split("\n") if line.strip()]
    if len(lines) >= 40 and len(set(lines[-40:])) <= 10:
        return True
    return len(text) >= 1000 and text[-6000:].count(text[-200:]) >= 3


def problems(name):
    if name == "dev":
        rows = {}
        for path in glob.glob(os.path.join(ROOT, "practice", "*.jsonl")):
            for line in open(path):
                row = json.loads(line)
                rows[row["id"]] = row
        return rows
    return {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "data", "bench", f"{name}.jsonl")))}


def stored(path):
    files = (sorted(glob.glob(os.path.join(path, "**", "*_texts.jsonl"), recursive=True))
             if os.path.isdir(path) else [path])
    return [json.loads(line) for file in files for line in open(file)]


def main():
    texts, name, checkpoint, out = sys.argv[1:5]
    close_with = FORCED if len(sys.argv) > 5 and sys.argv[5] == "box" else CLOSE
    sampling = dict(SAMPLING)
    if len(sys.argv) > 6 and sys.argv[6] == "nowait":
        wait_tokens = (13784, 13428, 11158, 3655, 68620, 52565)  # the six spellings, as in evaluate_controls.py
        sampling["logit_bias"] = {token: -4.0 for token in wait_tokens}
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    rows, answers = problems(name), stored(texts)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    prompt = lambda r: tokenizer.apply_chat_template(
        [{"role": "user", "content": Q.build_prompt(rows[r["id"]]["problem"])}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    jobs = []  # (answer, kept reasoning, tokens it kept, token at which the harness fired)
    for a in answers:
        text = a["text"]
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ends = [b for _, b in enc.offset_mapping]
        close = text.find("</think>")
        a["fired_at"], a["generated"] = None, a.get("tokens") or len(ends)
        for k in (list(range(EVERY, len(ends), EVERY)) + [len(ends)]) if ends else []:
            prefix = text[:ends[k - 1]]
            if close >= 0 and len(prefix) > close:
                break
            if fires(prefix):
                kept = prefix[:failures.onset(prefix)].rstrip() + close_with
                used = len(tokenizer(kept, add_special_tokens=False).input_ids)
                if LIMIT - used >= 64:
                    a["fired_at"] = k
                    jobs.append((a, kept, used))
                break
    print(len(answers), "answers;", len(jobs), "fired", flush=True)
    llm = LLM(model=checkpoint, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=LIMIT + 2048, seed=0)
    seed = lambda a: int(hashlib.sha256(f"{a['id']}#{a['sample']}#close".encode()).hexdigest()[:8], 16)
    params = [SamplingParams(max_tokens=LIMIT - used, seed=seed(a), **sampling) for a, _, used in jobs]
    results = llm.generate([prompt(a) + kept for a, kept, _ in jobs], params) if jobs else []
    for (a, kept, used), result in zip(jobs, results):
        piece = result.outputs[0]
        a["text"] = kept + piece.text
        a["finish"] = piece.finish_reason
        a["kept_reasoning_tokens"] = used
        a["tokens"] = used + len(piece.token_ids)
        a["generated"] = a["fired_at"] + len(piece.token_ids)
    os.makedirs(out, exist_ok=True)
    marks = {}
    with open(os.path.join(out, f"{name}_samples.jsonl"), "w") as file:
        for a in sorted(answers, key=lambda a: (a["id"], a["sample"])):
            pred, _ = Q.extract(a["text"])
            a["pred"], a["correct"] = pred, int(Q.is_correct(pred, rows[a["id"]]["answer"]))
            mark = marks.setdefault(a["id"], {"id": a["id"], "correct": [], "pred_first": None})
            if a["sample"] == 0:
                mark["pred_first"] = pred
            mark["correct"].append(a["correct"])
            file.write(json.dumps({k: a.get(k) for k in (
                "id", "sample", "correct", "pred", "finish", "tokens", "generated", "fired_at",
                "kept_reasoning_tokens", "text")}) + "\n")
    json.dump(list(marks.values()), open(os.path.join(out, f"{name}_per_problem.json"), "w"))
    n = len(answers)
    fired = [a for a, _, _ in jobs]
    print(json.dumps({"set": name, "answers": n, "score": round(100 * sum(a["correct"] for a in answers) / n, 2),
                      "fired": len(fired), "right after firing": sum(a["correct"] for a in fired),
                      "cut at the limit": sum(a.get("finish") == "length" for a in answers),
                      "mean kept tokens": round(sum(a.get("tokens") or 0 for a in answers) / n),
                      "mean generated tokens": round(sum(a["generated"] for a in answers) / n)}), flush=True)


if __name__ == "__main__":
    main()
