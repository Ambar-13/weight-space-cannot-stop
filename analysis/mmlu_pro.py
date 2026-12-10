"""Looks for faults in the stacked edit's MMLU-Pro answers that a late fix could repair, and finds few.

    python3 analysis/mmlu_pro.py

It needs the answer texts (see the README), since the marks alone do not say how an answer ended.
Three checks, each on the first sample of the 1,000 questions:

  1. how many answers are cut at the token limit, and how many give their letter the way the
     grader's first rule reads it, "the answer is (X)";
  2. how often the letter the reasoning last settles on differs from the letter the answer gives;
  3. what a fixed bias on each answer letter would gain, fitted on half of the questions and
     tested on the other half.
"""
import json, os, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = "s2_t50"
LETTERS = "ABCDEFGHIJ"
# the 12 answers that, read in full, do switch letter between the reasoning and the answer
SWITCHES = "1722 3566 3837 7104 9387 9574 10419 10612 10963 11372 11797 11860".split()

LETTER = r"\**\(?(?:[Oo]ption\s+|[Cc]hoice\s+)?\**\(?([A-J])\)?\**(?![A-Za-z0-9'\-])"
# a phrase that commits to a letter, with the letter after it ("Final answer: C") or before it ("C is correct")
LEAD = re.compile(
    r"(?:[Ff]inal\s+(?:[Aa]nswer|[Ss]election|[Dd]ecision|[Cc]hoice|[Cc]onclusion|[Vv]erdict)"
    r"(?:\s+(?:seems\s+to\s+be|is|will\s+be|should\s+be))?\s*[:=]?\s*"
    r"|[Cc]onclusion\s*[:=]\s*"
    r"|[Mm]y\s+(?:selection|choice|answer|pick)(?:\s+is)?\s*[:=]?\s*"
    r"|(?:[Cc]orrect|[Bb]est|[Rr]ight)\s+(?:[Oo]ption|[Aa]nswer|[Cc]hoice)"
    r"(?:\s+(?:is|would\s+be|should\s+be|must\s+be|seems\s+to\s+be|appears\s+to\s+be))?\s*[:=]?\s*"
    r"|[Aa]nswer\s+(?:is|should\s+be|must\s+be|would\s+be|seems\s+to\s+be|is\s+likely|is\s+probably)"
    r"\s*[:=]?\s*"
    r"|[Aa]nswer\s*[:=]\s*"
    r"|(?:[Ww]ill|'ll|[Ss]hould|[Mm]ust|[Ll]et's)\s+"
    r"(?:proceed\s+with|go\s+with|choose|select|pick|stick\s+with|take)\s+"
    r"|(?:[Ss]election|[Cc]hoice)\s*[:=]\s*"
    r"|(?:[Ss]o|[Tt]hus|[Hh]ence|[Tt]herefore),?\s+(?:the\s+answer\s+is\s+)?)" + LETTER)
TRAIL = re.compile(r"\b(?:[Oo]ption\s+)?\**\(?([A-J])\)?\**\s+(?:is|seems|looks|appears|remains)\s+"
                   r"(?:to\s+be\s+)?(?:the\s+)?"
                   r"(?:most\s+|best|correct|right|strongest|answer|only\s+(?:one|option|correct))")
NEGATED = re.compile(r"^\s*(?:is|are|seems|looks)?\s*"
                     r"(?:not|wrong|incorrect|false|out|unlikely|cannot|can't|isn't|too|also|fails|"
                     r"does|doesn't|and\b|or\b)")
# "I" is also a letter: skip it when a verb follows
PRONOUN = re.compile(r"^\s*(?:'ll|'m|'d|will|am|should|can|need|stick|think|have|would|must|could|might|do|did|was|"
                     r"guess|believe|suspect|bet|assume|go|choose|select|recall|see|know|made|get|use|pick|want|"
                     r"expect|cannot|don't)\b")


def read_choice(text):
    """Returns the letter other_eval.read_choice reads, and which of its three rules read it (0 for none)."""
    tail = text.split("</think>")[-1]
    for rule, pattern in ((1, r"answer is \(?([A-J])\)?"), (2, r"[aA]nswer:\s*\(?([A-J])\)?"), (3, r"\b([A-J])\b")):
        found = re.findall(pattern, tail)
        if found:
            return found[-1], rule
    return None, 0


def is_conditional(text, match):
    """Says whether a commit sits on a line that only weighs it: after "if", "check", "maybe", or before a "?"."""
    start = text.rfind("\n", 0, match.start()) + 1
    end = text.find("\n", match.end())
    end = len(text) if end < 0 else end
    before, after = text[start:match.start()], text[match.end():end]
    return bool(re.search(r"\b[Ii]f\b|\bcheck\b|\b[Mm]aybe\b|\bchance\b|\b[Ww]hy\b", before)) or "?" in after


def last_commit(text):
    """Returns the letter the text last commits to, or None."""
    best = None
    for pattern in (LEAD, TRAIL):
        for m in pattern.finditer(text):
            if pattern is LEAD and NEGATED.match(text[m.end():m.end() + 24]):
                continue
            if m.group(1) == "I" and PRONOUN.match(text[m.end():m.end() + 14]):
                continue
            if is_conditional(text, m):
                continue
            if best is None or m.start() > best[0]:
                best = (m.start(), m.group(1))
    return best and best[1]


def best_bias(predicted, gold, available):
    """Returns (gain in answers, fallback letter, letters to move) of the best fixed bias on the letters.

    With one letter read per answer, any bias comes down to this: answers reading some letters move
    to one fallback letter, where the question has that option.
    """
    best = (0, None, ())
    for fallback in range(10):
        moved, gain = [], 0
        for letter in list(range(10)) + [-1]:
            rows = predicted == letter
            right_kept = (gold[rows] == letter).sum()
            right_moved = ((gold[rows] == fallback) & available[rows, fallback]).sum()
            if right_moved > right_kept and letter != fallback:
                moved.append(letter)
                gain += right_moved - right_kept
        if gain > best[0]:
            best = (gain, fallback, tuple(moved))
    return best


def option_count(prompt):
    options = prompt.rsplit("\nOptions:\n", 1)[1]
    count = 0
    while count < len(LETTERS) and re.search(rf"^{LETTERS[count]}\. ", options, re.M):
        count += 1
    return count


def with_bias(predicted, available, fallback, moved):
    out = predicted.copy()
    for letter in moved:
        out[(predicted == letter) & available[:, fallback]] = fallback
    return out


def main():
    questions = [json.loads(line) for line in open(f"{ROOT}/texts_local/mmlupro1k.jsonl")]
    texts = {}
    for line in open(f"{ROOT}/texts_local/other/{RUN}/mmlupro1k_texts.jsonl"):
        row = json.loads(line)
        texts[row["id"]] = (row["texts"][0], row["finish"][0])
    n = len(questions)

    cut = sum(texts[q["id"]][1] == "length" for q in questions)
    first_rule = sum(read_choice(texts[q["id"]][0])[1] == 1 for q in questions)
    print(f"answers {n}: cut at the token limit {cut} ({100 * cut / n:.1f}%); "
          f'letter given as "the answer is (X)" {first_rule} ({100 * first_rule / n:.1f}%)')

    compared, differ = 0, set()
    for q in questions:
        text = texts[q["id"]][0]
        final, rule = read_choice(text)
        if "</think>" not in text or rule not in (1, 2):
            continue
        thinking = text.rsplit("</think>", 1)[0]
        committed = last_commit(thinking[-4000:]) or last_commit(thinking)
        if committed is not None:
            compared += 1
            if committed != final:
                differ.add(q["id"].split("_")[1])
    assert set(SWITCHES) <= differ
    print(f"the reasoning's last letter can be compared with the answer's in {compared}; they differ in "
          f"{len(differ)}, and on reading those in full {len(SWITCHES)} are switches")

    gold = np.array([LETTERS.index(q["answer"]) for q in questions])
    available = np.zeros((n, 10), bool)
    for k, q in enumerate(questions):
        available[k, :option_count(q["prompt"])] = True
    predicted = np.array([-1 if letter is None else LETTERS.index(letter)
                          for letter in (read_choice(texts[q["id"]][0])[0] for q in questions)])
    in_sample = best_bias(predicted, gold, available)[0]
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(2000):
        order = rng.permutation(n)
        for fit, test in ((order[:n // 2], order[n // 2:]), (order[n // 2:], order[:n // 2])):
            _, fallback, moved = best_bias(predicted[fit], gold[fit], available[fit])
            biased = with_bias(predicted[test], available[test], fallback, moved)
            gains.append(100 * ((biased == gold[test]).mean() - (predicted[test] == gold[test]).mean()))
    print(f"a fixed bias on the letters: best gain on all {n} questions +{100 * in_sample / n:.1f} points; "
          f"fitted on one half and tested on the other, {np.mean(gains):+.2f} (sd {np.std(gains):.2f} over "
          f"{len(gains)} splits)")


if __name__ == "__main__":
    main()
