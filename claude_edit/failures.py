"""Shows where the remaining failures of a practice pass sit, from its stored texts.

It first prints accuracy, the share cut, accuracy when finished and mean tokens, by source.

Each answer falls in one group: right; closed thinking and gave a wrong box; closed thinking and got cut in the answer;
never closed thinking; closed thinking with no box. For the wrong ones it also asks whether the right answer had
already appeared in the thinking, which bounds what a "stop sooner" edit could still gain.

    python3 claude_edit/failures.py <rows file> ...
"""
import json, re, sys, collections


def gold():
    answers = {}
    for name in ("math_train", "gsm8k_train"):
        for line in open(f"practice/{name}.jsonl"):
            r = json.loads(line)
            answers[r["id"]] = str(r.get("answer"))
    return answers


def squeeze(s):
    """Returns s with spacing, dollar signs and TeX variants removed, for comparing answers."""
    s = (s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
         .replace("\\!", "").replace("\\,", "").replace("\\ ", ""))
    s = s.replace("$", "").replace(" ", "").replace("\\left", "").replace("\\right", "").rstrip(".")
    return s


def seen(text, answer) -> bool:
    """Says whether the answer appears in the text. A number must not be part of a longer number."""
    a = squeeze(answer)
    if not a:
        return False
    t = squeeze(text)
    if re.fullmatch(r"-?\d+(\.\d+)?", a):
        return re.search(r"(?<![\d.])" + re.escape(a) + r"(?![\d])", t) is not None
    return a in t


def first_box(text):
    m = re.search(r"\\boxed\{", text)
    return m.start() if m else -1


def onset(text):
    """Returns the character position where the closing loop of a stored answer begins."""
    lines = text.split("\n")
    tail = {line.strip() for line in lines[-40:] if line.strip()}
    keep = len(lines)
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip() in tail or not lines[index].strip():
            keep = index
        else:
            break
    position = len("\n".join(lines[:keep]))
    if len(text) - position < 400:  # a loop inside 1 long line
        position = text.find(text[-100:])
    return max(position, 0)


def summary(rows):
    """Prints accuracy, share cut, accuracy when finished and mean tokens, by source and in all."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups["gsm8k" if r["id"].startswith("gsm8k") else "math"].append(r)
        groups["all"].append(r)
    for name, g in sorted(groups.items()):
        n = len(g)
        cut = sum(r["finish"] == "length" for r in g)
        ok = sum(r["correct"] for r in g)
        finished = [r for r in g if r["finish"] != "length"]
        print(f"  {name:6s} n={n:3d} acc={ok/n:.3f} cut={cut/n:.3f} "
              f"acc_finished={sum(r['correct'] for r in finished)/max(len(finished),1):.3f} "
              f"mean_tokens={sum(r['tokens'] for r in g)/n:.0f}")


def report(path) -> None:
    answers = gold()
    rows = [json.loads(l) for l in open(path)]
    groups = collections.Counter()
    in_thinking = collections.Counter()
    for r in rows:
        text = r["text"]
        closed = "</think>" in text
        after = text.split("</think>")[-1] if closed else ""
        boxed = "\\boxed{" in after
        if r["correct"]:
            g = "right"
        elif not closed:
            g = "never closed"
        elif r["finish"] == "length":
            g = "closed, cut in answer"
        elif not boxed:
            g = "closed, no box"
        else:
            g = "closed, wrong box"
        groups[g] += 1
        if g != "right":
            think = text.split("</think>")[0]
            if seen(think, answers.get(r["id"], "")):
                in_thinking[g] += 1
    n = len(rows)
    print(path, n)
    summary(rows)
    for g, c in groups.most_common():
        extra = f", right answer already in thinking: {in_thinking[g]}" if g != "right" else ""
        print(f"  {g:24s} {c:4d} {100*c/n:5.1f}%{extra}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
