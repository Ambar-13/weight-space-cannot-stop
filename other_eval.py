"""Scores MMLU-Pro, GPQA Diamond and IFEval with the post's thinking-on sampling.

MMLU-Pro here is the post's 1,000 questions. The post did not release its multiple-choice and IFEval graders, so
these are rebuilt from its description: the official MMLU-Pro prompt style and answer reading on the text after the
last </think>, and the official IFEval checkers on the answer after </think>. Scores here compare models with each
other; they are not exact copies of the post's numbers.

    python3 other_eval.py <checkpoint> <out_dir> <set> [<shard i/k>]

THINKING=0 switches thinking off, under the post's non-thinking sampling with an 8,192-token limit;
MAX_TOKENS sets another limit.
"""
import json, os, random, re, sys, time

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
SAMPLES = {"mmlupro1k": 1, "gpqa": 4, "ifeval": 2,
           # the official MMLU-Pro prompt (prep_benchmarks.py official), a check of the harness
           "mmlupro1k_5shot": 1, "mmlupro1k_official": 1, "gpqa_official": 4, "gpqa_5shot": 4}
LETTERS = "ABCDEFGHIJ"


def multiple_choice_prompt(category, question, options):
    lines = [f"{LETTERS[i]}. {text}" for i, text in enumerate(options)]
    return (f"The following is a multiple choice question (with answers) about {category}. "
            f"Think step by step and then "
            f'finish your answer with "the answer is (X)" '
            f'where X is the correct letter choice.\n\n'
            f"Question: {question}\nOptions:\n" + "\n".join(lines) + "\n")


def read_choice(text):
    """Returns the answer letter read from the text after its last </think>, or None.

    It tries "answer is X", then "answer: X", then the last letter from A to J standing alone.
    """
    text = text.split("</think>")[-1]
    found = re.findall(r"answer is \(?([A-J])\)?", text)
    if found:
        return found[-1]
    found = re.findall(r"[aA]nswer:\s*\(?([A-J])\)?", text)
    if found:
        return found[-1]
    found = re.findall(r"\b([A-J])\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return found[-1] if found else None


def load(name) -> list:
    return [json.loads(line) for line in open(f"data/bench/{name}.jsonl")]


def ifeval_registry():
    """Returns the official IFEval checker registry without lm_eval's slow start-up.

    The package is loaded from extra/lm_eval with its parent packages stubbed in sys.modules.
    """
    import sys, types
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra", "lm_eval")
    for name, path in (("lm_eval", root), ("lm_eval.tasks", os.path.join(root, "tasks")),
                       ("lm_eval.tasks.ifeval", os.path.join(root, "tasks", "ifeval"))):
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module
    from lm_eval.tasks.ifeval import instructions_registry
    return instructions_registry


def check_ifeval(row, text):
    """Says whether a response follows every instruction of an IFEval row.

    With thinking on, the answer is the text after </think>, and a text with no </think> fails.
    """
    registry = ifeval_registry()
    if os.environ.get("THINKING", "1") == "1":
        answer = text.split("</think>")[-1].strip() if "</think>" in text else ""
    else:
        answer = text.split("</think>")[-1].strip()
    followed = []
    for index, instruction_id in enumerate(row["instruction_id_list"]):
        instruction = registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        arguments = {k: v for k, v in (row["kwargs"][index] or {}).items() if v is not None}
        instruction.build_description(**arguments)
        wanted = instruction.get_instruction_args()
        if wanted and "prompt" in wanted:
            instruction.build_description(prompt=row["prompt"])
        followed.append(bool(answer) and bool(instruction.check_following(answer)))
    return all(followed)


def main() -> None:
    """Scores one checkpoint on one set, or one shard of it.

    The texts are written before grading, so a fault in a grader cannot lose a run.
    """
    ckpt, out, name = sys.argv[1:4]
    shard = sys.argv[4] if len(sys.argv) > 4 else "0/1"
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    os.makedirs(out, exist_ok=True)
    rows = load(name)
    i, k = map(int, shard.split("/"))
    rows = rows[i::k]
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    # 0 is the control with thinking off, under the post's non-thinking sampling
    thinking = os.environ.get("THINKING", "1") == "1"
    sampling = SAMPLING if thinking else {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    # a diagnostic only; no reported score uses it
    sampling = {**sampling, **json.loads(os.environ.get("SAMPLING_OVERRIDE", "{}"))}
    # MAX_TOKENS overrides the limit; thinking off at 32,768 gives the control the edit's budget
    max_tokens = int(os.environ.get("MAX_TOKENS", 32768 if thinking else 8192))
    llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=max_tokens + 2048, seed=0)
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                             add_generation_prompt=True,
                                             enable_thinking=thinking) for r in rows]
    start = time.time()
    # more samples of the same protocol, under a new seed
    samples = int(os.environ.get("EVAL_SAMPLES", SAMPLES[name]))
    seed = int(os.environ.get("EVAL_SEED", "0"))
    results = llm.generate(prompts, SamplingParams(n=samples, max_tokens=max_tokens, seed=seed, **sampling))
    # kept first, so that a grading fault cannot lose a run
    with open(os.path.join(out, f"{name}_texts.jsonl"), "w") as file:
        for row, result in zip(rows, results):
            file.write(json.dumps({"id": row["id"], "texts": [a.text for a in result.outputs],
                                   "finish": [a.finish_reason for a in result.outputs]}) + "\n")
    if name == "ifeval":
        ifeval_registry()
    correct = total = cut = tokens = 0
    per_problem = []
    for row, result in zip(rows, results):
        marks = []
        for answer in result.outputs:
            good = check_ifeval(row, answer.text) if name == "ifeval" else read_choice(answer.text) == row["answer"]
            marks.append(int(good))
            cut += answer.finish_reason == "length"
            tokens += len(answer.token_ids)
        correct += sum(marks)
        total += len(marks)
        per_problem.append({"id": row["id"], "correct": marks})
    summary = {"acc": correct / total, "ok": correct, "total": total, "cut": cut,
               "cut_share": cut / total, "tokens_sum": tokens,
               "mean_tokens": tokens / total, "n_problems": len(rows),
               "samples": samples, "seed": seed, "shard": shard, "s": round(time.time() - start)}
    json.dump({name: summary}, open(os.path.join(out, f"{name}_scores.json"), "w"), indent=1)
    json.dump(per_problem, open(os.path.join(out, f"{name}_per_problem.json"), "w"))
    print(name, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
