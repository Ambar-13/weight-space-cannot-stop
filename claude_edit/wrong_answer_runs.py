"""The runs of the wrong-answer test.

Fresh practice answers from the stacked edit, the hidden state where each finished answer stops thinking, and the
same answers made to keep thinking. These runs came after the stacked edit was frozen and sit outside its budget of
50 passes, so they write to wrong_answer/ and not to passes/.

    python3 claude_edit/wrong_answer_runs.py pick  # choose 1,024 MATH-train problems no earlier request used
    python3 claude_edit/wrong_answer_runs.py gen <shard> <of>  # one answer per chosen problem, shard 0 of 2
    python3 claude_edit/wrong_answer_runs.py read  # hidden states at the last token before </think>
    python3 claude_edit/wrong_answer_runs.py more  # each finished answer continued after "Wait,"
    python3 claude_edit/wrong_answer_runs.py more2  # the continuations cut by the 8,192 cap, carried on to 32,768
"""
import glob, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "wrong_answer")
EDIT = "s2_t50"


def pick() -> None:
    """Writes 1,024 fresh MATH-train problem ids to wrong_answer/problems.json.

    An id counts as used when an earlier request, splits.json or an auto_edit JSON file names it.
    """
    used = set()
    files = glob.glob(os.path.join(HERE, "requests", "*.json")) + [os.path.join(HERE, "splits.json")]
    files += glob.glob(os.path.join(ROOT, "auto_edit", "**", "*.json"), recursive=True)
    for path in files:
        if os.path.getsize(path) < 20_000_000:
            used |= set(re.findall(r"(?:math_train|gsm8k_train|aime)_[a-z_]*\d+", open(path).read()))
    ids = sorted(json.loads(line)["id"] for line in open(os.path.join(ROOT, "practice", "math_train.jsonl")))
    fresh = [i for i in ids if i not in used]
    random.Random(20261108).shuffle(fresh)
    os.makedirs(OUT, exist_ok=True)
    json.dump(fresh[:1024], open(os.path.join(OUT, "problems.json"), "w"))
    print(f"{len(used)} ids used before; {len(fresh)} of {len(ids)} MATH-train problems fresh; kept 1024")


def finished_answers() -> list:
    """Returns the generated answers that stopped by themselves and closed their thinking."""
    answers = [json.loads(line) for path in sorted(glob.glob(os.path.join(OUT, "gen*", "edited.jsonl")))
               for line in open(path)]
    assert len(answers) == 1024, len(answers)
    return [a for a in answers if a["finish"] == "stop" and "</think>" in a["text"]]


def gen(shard, of) -> None:
    """Generates one answer per problem of one shard, into wrong_answer/gen<shard>."""
    sys.path.insert(0, HERE)
    import forward
    ids = json.load(open(os.path.join(OUT, "problems.json")))[shard::of]
    out = os.path.join(OUT, f"gen{shard}")
    os.makedirs(out, exist_ok=True)
    request = {"type": "generate", "model": "edited", "edit": EDIT, "problems": ids, "n": 1}
    json.dump(request, open(os.path.join(out, "request.json"), "w"))
    forward.generate(request, "edited", EDIT, out)


def read() -> None:
    """Saves the hidden state of each finished answer to wrong_answer/read.npz.

    The state is the residual stream of every layer at the last token before </think>, saved with
    the </think> log-probability, the entropy there and the thinking length in tokens.
    """
    sys.path.insert(0, HERE)
    import forward, numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = forward.practice()
    finished = finished_answers()
    ckpt = forward.checkpoint(EDIT)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    end = tokenizer.convert_tokens_to_ids("</think>")
    states, end_logprob, entropy, thinking_tokens = [], [], [], []
    with torch.no_grad():
        for a in finished:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": forward.Q.build_prompt(rows[a["id"]]["problem"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            ids = tokenizer(prompt + a["text"][: a["text"].index("</think>")], add_special_tokens=False).input_ids
            output = model(torch.tensor([ids], device="cuda"), output_hidden_states=True, logits_to_keep=1)
            states.append(torch.stack([h[0, -1] for h in output.hidden_states]).to(torch.float16).cpu().numpy())
            logprobs = output.logits[0, -1].float().log_softmax(-1)
            end_logprob.append(logprobs[end].item())
            entropy.append(-(logprobs.exp() * logprobs).sum().item())
            thinking_tokens.append(len(ids) - len(prompt_ids))
            del output
    np.savez(os.path.join(OUT, "read.npz"), states=np.stack(states), ids=np.array([a["id"] for a in finished]),
             correct=np.array([a["correct"] for a in finished]), end_logprob=np.array(end_logprob),
             entropy=np.array(entropy), thinking_tokens=np.array(thinking_tokens))
    print("read", len(finished), "finished answers; states", np.stack(states).shape, flush=True)


def more() -> None:
    """Continues each finished answer for up to 8,192 tokens, with "Wait," in place of its </think>."""
    sys.path.insert(0, HERE)
    import forward
    finished = finished_answers()
    out = os.path.join(OUT, "more")
    os.makedirs(out, exist_ok=True)
    request = {"type": "generate", "model": "edited", "edit": EDIT, "problems": [a["id"] for a in finished],
               "prefixes": [a["text"][: a["text"].index("</think>")] + "Wait," for a in finished],
               "n": 1, "max_tokens": 8192, "prompt_room": 34000}
    json.dump(request, open(os.path.join(out, "request.json"), "w"))
    forward.generate(request, "edited", EDIT, out)


def more2() -> None:
    """Carries on the continuations cut by the 8,192 cap, up to the 32,768 limit."""
    sys.path.insert(0, HERE)
    import forward, numpy as np
    read = np.load(os.path.join(OUT, "read.npz"))
    thinking = dict(zip([str(i) for i in read["ids"]], read["thinking_tokens"].tolist()))
    answers = {a["id"]: a for a in finished_answers()}
    first = [json.loads(line) for line in open(os.path.join(OUT, "more", "edited.jsonl"))]
    capped = [m for m in first if m["finish"] == "length" and thinking[m["id"]] + 8192 < 32768]
    out = os.path.join(OUT, "more2")
    os.makedirs(out, exist_ok=True)
    request = {"type": "generate", "model": "edited", "edit": EDIT, "problems": [m["id"] for m in capped],
               "prefixes": [answers[m["id"]]["text"][: answers[m["id"]]["text"].index("</think>")] + "Wait," + m["text"]
                            for m in capped],
               "n": 1, "max_tokens": 32768 - 8192, "prompt_room": 34000}
    json.dump(request, open(os.path.join(out, "request.json"), "w"))
    forward.generate(request, "edited", EDIT, out)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "more2":
        more2()
    if step == "pick":
        pick()
    elif step == "gen":
        gen(int(sys.argv[2]), int(sys.argv[3]))
    elif step == "read":
        read()
    elif step == "more":
        more()
