"""Builds the benchmark files in data/bench, one group per command.

    python3 prep_benchmarks.py math
    python3 prep_benchmarks.py more
    python3 prep_benchmarks.py gpqa
    python3 prep_benchmarks.py official mmlupro
    python3 prep_benchmarks.py official gpqa <labels json>

math writes MATH-500 and GSM8K, and more writes the other math sets, MMLU-Pro and IFEval, all with
the same rows as the prepare step of the post's evaluate.py. MMLU-Pro is the post's 1,000
questions, read from the ids in its released per-problem files. gpqa writes GPQA Diamond under
our own prompt, from a public mirror, because the gated original needs a sign-in.

official writes the multiple-choice sets in the official MMLU-Pro format, following TIGER-Lab's
evaluate_from_local.py: one line of instructions, 5 worked examples from the validation split of
the question's own category, and "Answer: Let's think step by step." after the question. Options
equal to "N/A" are dropped, as the official code does. Each set is written twice, with the
examples (_5shot) and without (_official). GPQA takes each question's domain (physics, chemistry
or biology) from the labels file. It reads the cached parquet files only.
"""
import glob, json, os, sys

LETTERS = "ABCDEFGHIJKLMNOP"
INITIAL = ('The following are multiple choice questions (with answers) about {$}. Think step by step and then finish '
           'your answer with "the answer is (X)" where X is the correct letter choice.\n')
MMLU = "hf/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots/*/data/"
GPQA = "hf/hub/datasets--fingertap--GPQA-Diamond/snapshots/*/test/gpqa_diamond.parquet"


def dump(name, rows):
    with open(f"data/bench/{name}.jsonl", "w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(name, len(rows), flush=True)


def math_sets():
    from datasets import load_dataset
    dump("math500", [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"]}
                     for r in load_dataset("HuggingFaceH4/MATH-500", split="test")])
    dump("gsm8k", [{"id": f"gsm8k_test_{i}", "problem": r["question"],
                    "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
                   for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test"))])


def more_sets():
    from datasets import load_dataset
    from other_eval import multiple_choice_prompt
    dump("aime24", [{"id": f"aime24_{r['id']}", "problem": r["problem"], "answer": str(r["answer"])}
                    for r in load_dataset("HuggingFaceH4/aime_2024", split="train")])
    dump("aime25", [{"id": f"aime25_{r['problem_idx']}", "problem": r["problem"], "answer": str(r["answer"])}
                    for r in load_dataset("MathArena/aime_2025", split="train")])
    dump("amc23", [{"id": f"amc23_{r['id']}", "problem": r["question"], "answer": str(r["answer"])}
                   for r in load_dataset("math-ai/amc23", split="test")])
    dump("minerva", [{"id": f"minerva_{i}", "problem": r["question"], "answer": str(r["answer"])}
                     for i, r in enumerate(load_dataset("math-ai/minervamath", split="test"))])
    rows = []
    for r in load_dataset("math-ai/olympiadbench", split="test"):
        fa = r["final_answer"]
        fa = fa if isinstance(fa, list) else json.loads(fa.replace("'", '"')) if fa.startswith("[") else [fa]
        rows.append({"id": f"olympiad_{r['id']}", "problem": r["question"], "answer": ", ".join(str(x) for x in fa)})
    dump("olympiad", rows)

    wanted = {row["id"] for path in sorted(glob.glob("upstream/ids/mmlupro1k*.json")) for row in json.load(open(path))}
    rows = []
    for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test"):
        key = f"mmlupro_{r['question_id']}"
        if key in wanted:
            rows.append({"id": key, "kind": "mc",
                         "prompt": multiple_choice_prompt(r["category"], r["question"], r["options"]),
                         "answer": r["answer"]})
    dump("mmlupro1k", rows)
    print("MMLU-Pro ids wanted", len(wanted), "found", len(rows), flush=True)

    dump("ifeval", [{"id": f"ifeval_{r['key']}", "kind": "ifeval", "prompt": r["prompt"],
                     "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}
                    for r in load_dataset("google/IFEval", split="train")])


def gpqa():
    from datasets import load_dataset
    rows = []
    for i, r in enumerate(load_dataset("fingertap/GPQA-Diamond", split="test")):
        prompt = ("The following is a multiple choice question (with answers) about science. "
                  "Think step by step and then finish your answer "
                  'with "the answer is (X)" where X is the correct letter choice.\n\n' + r["question"] + "\n")
        answer = str(r["answer"]).strip().strip("()").upper()[:1]
        rows.append({"id": f"gpqa_{i}", "kind": "mc", "prompt": prompt, "answer": answer})
    dump("gpqa", rows)
    print({a: sum(r["answer"] == a for r in rows) for a in "ABCD"}, flush=True)


def parquet_rows(pattern):
    import pyarrow.parquet as pq
    return pq.read_table(glob.glob(pattern)[0]).to_pylist()


def question_block(question, options, worked=None):
    """Returns one question in the official format, ending in its answer line or in a worked example."""
    text = "Question:\n" + question + "\nOptions:\n" + "".join(f"{LETTERS[i]}. {o}\n" for i, o in enumerate(options))
    if worked is None:
        return text + "Answer: Let's think step by step."
    return text + worked.replace("A: Let's think step by step.", "Answer: Let's think step by step.") + "\n\n"


def official_prompt(validation, category, question, options, shots):
    text = INITIAL.replace("{$}", category) + "\n"
    for r in [r for r in validation if r["category"] == category][:shots]:
        text += question_block(r["question"], r["options"], r["cot_content"])
    return text + question_block(question, options)


def official(which, labels_path=None):
    validation = [dict(r, options=[o for o in r["options"] if o != "N/A"])
                  for r in parquet_rows(MMLU + "validation-*.parquet")]
    with_shots, without = [], []
    if which == "mmlupro":
        wanted = {row["id"] for path in sorted(glob.glob("upstream/ids/mmlupro1k*.json"))
                  for row in json.load(open(path))}
        moved = 0
        for r in parquet_rows(MMLU + "test-*.parquet"):
            key = f"mmlupro_{r['question_id']}"
            if key not in wanted:
                continue
            options = [o for o in r["options"] if o != "N/A"]
            moved += (options[r["answer_index"]:r["answer_index"] + 1]
                      != r["options"][r["answer_index"]:r["answer_index"] + 1])
            for out, shots in ((with_shots, 5), (without, 0)):
                out.append({"id": key, "kind": "mc", "answer": r["answer"],
                            "prompt": official_prompt(validation, r["category"], r["question"], options, shots)})
        dump("mmlupro1k_5shot", [{"id": r["id"], "kind": "mc", "prompt": r["prompt"], "answer": r["answer"]}
                                 for r in with_shots])
        dump("mmlupro1k_official", [{"id": r["id"], "kind": "mc", "prompt": r["prompt"], "answer": r["answer"]}
                                    for r in without])
        print("wanted", len(wanted), "found", len(without), "answers moved by dropping N/A", moved, flush=True)
        return
    labels = json.load(open(labels_path))
    for i, r in enumerate(parquet_rows(GPQA)):
        text = r["question"]
        d = text.rfind("\nD. ")
        c = text.rfind("\nC. ", 0, d)
        b = text.rfind("\nB. ", 0, c)
        a = text.rfind("\nA. ", 0, b)
        assert min(a, b, c, d) >= 0, i
        stem = text[:a].strip()
        options = [text[a + 4:b].strip(), text[b + 4:c].strip(), text[c + 4:d].strip(), text[d + 4:].strip()]
        assert stem and all(options), i
        key, answer, domain = f"gpqa_{i}", str(r["answer"]).strip().strip("()").upper()[:1], labels[f"gpqa_{i}"]
        assert domain in ("physics", "chemistry", "biology"), (key, domain)
        without.append({"id": key, "kind": "mc", "prompt": official_prompt(validation, domain, stem, options, 0),
                        "answer": answer})
        with_shots.append({"id": key, "kind": "mc", "prompt": official_prompt(validation, domain, stem, options, 5),
                           "answer": answer})
    dump("gpqa_official", without)
    dump("gpqa_5shot", with_shots)


if __name__ == "__main__":
    os.makedirs("data/bench", exist_ok=True)
    group = sys.argv[1]
    if group == "official":
        official(*sys.argv[2:4])
    elif group in ("math", "more", "gpqa"):
        {"math": math_sets, "more": more_sets, "gpqa": gpqa}[group]()
    else:
        sys.exit(f"group must be math, more, gpqa or official, is {group}.")
