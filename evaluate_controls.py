"""Runs the post's evaluate.py under one of several control settings.

    python3 evaluate_controls.py off-hot <checkpoint> <out dir> <shard i/k>
    python3 evaluate_controls.py nowait <checkpoint> <out dir> <shard i/k>
    python3 evaluate_controls.py off-text <checkpoint> <out dir> <shard i/k>
    python3 evaluate_controls.py <think-texts|rep1.1|rep1.2|freq0.5|freq1.0|pres2.0> <checkpoint> <out dir> <shard i/k>
    python3 evaluate_controls.py <nowait-texts|off32k-texts> <checkpoint> <out dir> <shard i/k>
    python3 evaluate_controls.py off32k <checkpoint> <out dir> <shard i/k>
    python3 evaluate_controls.py more <checkpoint> <out dir> <shard i/k> <set> <samples> <seed>

off-hot: thinking off, with the thinking-on sampling (temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5)
and its 32,768-token limit, so thinking off and the edits differ only in the mode.
nowait: thinking on with the thinking-on sampling, plus a logit bias of -4 on the six spellings of "Wait", the
decoding-time twin of the Wait neuron (claude_edit/design.py uses the same six token ids and the same push).
off-text: thinking off with the model card's non-thinking setting for text (temperature 1.0, top-p 1.0, top-k 20,
presence penalty 2.0) and the 32,768-token limit.
think-texts, rep1.1, rep1.2, freq0.5, freq1.0, pres2.0: thinking on with the thinking-on sampling on MATH-500 only,
unchanged (think-texts) or with one standard anti-repetition setting added: a repetition penalty of 1.1 or 1.2, a
frequency penalty of 0.5 or 1.0, or the presence penalty raised to 2.0, the top of the model card's range. These
modes also write every answer's text to <out>/math500_texts.jsonl (id, sample, finish, tokens, text), for
evaluate_loop_close.py and analysis/last_candidate.py.
nowait-texts: nowait on MATH-500, keeping every text the same way. off32k-texts: thinking off at the post's
non-thinking sampling and a 32,768-token limit, as off32k runs it, on MATH-500, keeping every text, so that which
answers finish can be paired with thinking-on runs.
off32k: thinking off under the post's non-thinking protocol on all seven math sets, with its token limit raised from
8,192 to 32,768, so the control has the same token budget as the edits.
more: more samples of one set under thinking on, with a new sampling seed.
Everything else is the post's protocol from exp8_math/code/evaluate.py, which is not changed: prompt, grader and
samples per problem. Each mode changes one sampling dict before run() reads it.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ["math500", "gsm8k"]
MATH_SETS = ["math500", "gsm8k", "amc23", "minerva", "olympiad", "aime24", "aime25"]
WAIT_TOKENS = (13784, 13428, 11158, 3655, 68620, 52565)
DECODING = {"think-texts": {}, "rep1.1": {"repetition_penalty": 1.1}, "rep1.2": {"repetition_penalty": 1.2},
            "freq0.5": {"frequency_penalty": 0.5}, "freq1.0": {"frequency_penalty": 1.0},
            "pres2.0": {"presence_penalty": 2.0}}

spec = importlib.util.spec_from_file_location("evaluate", os.path.join(HERE, "exp8_math", "code", "evaluate.py"))
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


def main():
    mode, checkpoint, out, shard = sys.argv[1:5]
    if mode == "off-hot":
        evaluate.SAMPLING_NOTHINK35.clear()
        evaluate.SAMPLING_NOTHINK35.update(evaluate.SAMPLING_THINK35)
        thinking, protocol = False, "nothink35"
    elif mode == "off-text":
        evaluate.SAMPLING_NOTHINK35.clear()
        evaluate.SAMPLING_NOTHINK35.update({"temperature": 1.0, "top_p": 1.0, "top_k": 20, "presence_penalty": 2.0,
                                            "max_tokens": 32768, "seed": 0})
        thinking, protocol = False, "nothink35"
    elif mode == "nowait":
        evaluate.SAMPLING_THINK35["logit_bias"] = {token: -4.0 for token in WAIT_TOKENS}
        thinking, protocol = True, "think35"
    elif mode in DECODING:
        evaluate.SAMPLING_THINK35.update(DECODING[mode])
        keep_texts(checkpoint, out, shard)
        return
    elif mode == "nowait-texts":
        evaluate.SAMPLING_THINK35["logit_bias"] = {token: -4.0 for token in WAIT_TOKENS}
        keep_texts(checkpoint, out, shard)
        return
    elif mode == "off32k-texts":
        evaluate.SAMPLING_NOTHINK35["max_tokens"] = 32768
        keep_texts(checkpoint, out, shard, thinking=False, protocol="nothink35")
        return
    elif mode == "off32k":
        evaluate.SAMPLING_NOTHINK35["max_tokens"] = 32768  # the thinking-on limit; run() reads this dict when it starts
        evaluate.run(os.path.abspath(checkpoint), os.path.abspath(out), MATH_SETS, False, "nothink35", shard)
        return
    elif mode == "more":
        name, samples, seed = sys.argv[5:8]
        evaluate.SAMPLES[name] = int(samples)
        evaluate.SAMPLING_THINK35["seed"] = int(seed)
        evaluate.run(os.path.abspath(checkpoint), os.path.abspath(out), [name], True, "think35", shard)
        return
    else:
        sys.exit(f"unknown mode {mode}; use off-hot, off-text, nowait, nowait-texts, off32k-texts, off32k, more "
                 f"or one of {', '.join(DECODING)}")
    evaluate.run(os.path.abspath(checkpoint), os.path.abspath(out), SETS, thinking, protocol, shard)


def keep_texts(checkpoint, out, shard, thinking=True, protocol="think35"):
    """Runs MATH-500 and also writes every answer's text, which run() does not keep."""
    import json
    import vllm
    generate, kept = vllm.LLM.generate, []

    def keep(self, *args, **kwargs):
        outputs = generate(self, *args, **kwargs)
        kept.append(outputs)
        return outputs
    vllm.LLM.generate = keep
    evaluate.run(os.path.abspath(checkpoint), os.path.abspath(out), ["math500"], thinking, protocol, shard)
    assert len(kept) == 1, f"{len(kept)} generate calls; a resumed run would not line up with the problems"
    rows = evaluate.load_set("math500")
    if shard:
        i, k = map(int, shard.split("/"))
        rows = rows[i::k]
    with open(os.path.join(out, "math500_texts.jsonl"), "w") as file:
        for row, result in zip(rows, kept[0]):
            for sample, answer in enumerate(result.outputs):
                file.write(json.dumps({"id": row["id"], "sample": sample, "finish": answer.finish_reason,
                                       "tokens": len(answer.token_ids), "text": answer.text}) + "\n")


if __name__ == "__main__":
    main()
