"""Decides the loop's changes from stored answers, without running the model.

The file holds how each answer failed, which words and tokens mark the failure, and the closed-form weight
changes aimed at it. Nothing here runs the model, so all of it can be tested without a GPU.

A weight change is one of three kinds, and none of them is trained:
  remove a direction   W = W - strength * u (u . W), on the few neurons of one layer that write most along u
  steady neuron        one always-on neuron that pushes chosen tokens up or down
  gated neuron         one neuron that switches on in a detected state and pushes one token up

The limits in guard_passes are picked, not derived. The firing limit in firing_point follows from one fact: a
single firing ends the thinking, so false alarms must be rare per token, while a stuck stretch lasts thousands of
tokens and needs only a few firings. So the limit sits at the top of the negatives (99.9th percentile), and a
typical firing row is the top tenth of the positives. A limit halfway to the median would sit above the typical
row and reverse the neuron.
"""
import collections, math, re
import numpy as np

STEADY_GATE = 4.0  # gate value of an always-on neuron; silu(4) is 3.93, on the near-linear part
GATE_SHARPNESS = 8.0


def silu(z):
    return z / (1 + np.exp(-z))


# ---- how an answer failed ----

def outcome(row):
    """Returns one answer's outcome: right, ran_out (hit the token limit), no_answer or wrong."""
    if row["correct"]:
        return "right"
    if row["finish"] == "length":
        return "ran_out"
    return "no_answer" if row.get("pred") is None else "wrong"


def outcome_shares(rows) -> dict:
    counts =collections.Counter(outcome(r) for r in rows)
    return {k: counts[k] / max(len(rows), 1) for k in ("right", "ran_out", "no_answer", "wrong")}


def repeat_onset(text):
    """Returns the character position where the closing repetition of an answer begins.

    Lines are scanned backwards from the end while they repeat a line near the end or are blank. If fewer than 400
    characters follow that point, the first match of the last 100 characters is used, which catches a loop inside
    one long line.
    """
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


def spans(rows, margin: int = 300, min_part: int = 600):
    """Returns each answer's spans: where it repeats, and where it was still working.

    An answer that ran out is split where its repetition starts, with a margin either side so that the boundary
    itself is not labelled. An answer that finished right is working all the way through.
    """
    out = []
    for index, row in enumerate(rows):
        text = row["text"]
        if outcome(row) == "ran_out":
            start = repeat_onset(text)
            if start > min_part and len(text) - start > min_part:
                out.append({"row": index, "repeating": (start + margin, len(text)), "working": (0, start - margin)})
        elif outcome(row) == "right":
            out.append({"row": index, "repeating": None, "working": (0, len(text))})
    return out


# ---- words and tokens that mark a failure ----

def first_word(line):
    match =re.match(r"\s*([A-Za-z]+)", line)
    return match.group(1) if match else None


def marker_words(rows, top: int = 5, min_count: int = 30) -> list:
    """Returns the words that open many repeating lines and few working lines, as (word, odds, count).

    Words are ranked by count times smoothed log odds, so a word that floods the repetition outranks a rare word
    that happens to appear only there.
    """
    repeating, working = collections.Counter(), collections.Counter()
    for part in spans(rows):
        text = rows[part["row"]]["text"]
        a, b = part["working"]
        working.update(w for w in map(first_word, text[a:b].split("\n")) if w)
        if part["repeating"]:
            a, b = part["repeating"]
            repeating.update(w for w in map(first_word, text[a:b].split("\n")) if w)
    total_r, total_w = sum(repeating.values()) + 1, sum(working.values()) + 1
    scored = []
    for word, count in repeating.items():
        odds = math.log((count + 1) / total_r) - math.log((working[word] + 1) / total_w)
        if count >= min_count and odds > 0:
            scored.append((count * odds, word, round(odds, 2), count))
    return [(word, odds, count) for _, word, odds, count in sorted(scored, reverse=True)[:top]]


def closing_strings(rows, candidates, right_share: float = 0.8, margin: float = 0.3):
    """Returns the added tokens found in most right answers and in fewer ran-out ones.

    Each result is (string, share of right answers, share of ran-out answers).
    """
    right = [r["text"] for r in rows if outcome(r) == "right"]
    ran_out = [r["text"] for r in rows if outcome(r) == "ran_out"]
    if not right or not ran_out:
        return []
    found = []
    for string in candidates:
        in_right = sum(string in t for t in right) / len(right)
        in_ran_out = sum(string in t for t in ran_out) / len(ran_out)
        if in_right >= right_share and in_right - in_ran_out >= margin:
            found.append((string, round(in_right, 3), round(in_ran_out, 3)))
    return found


def spellings(word, vocabulary):
    """Returns the ids of the tokens that spell a word, ignoring case and a leading space."""
    wanted = {word.lower()}
    return sorted({i for token, i in vocabulary.items() if token.replace("Ġ", " ").strip().lower() in wanted})


# ---- closed-form changes ----

def direction(mean_repeating, mean_working):
    """Returns the unit direction from working states to repeating states at one layer."""
    return unit(np.asarray(mean_repeating, np.float64) - np.asarray(mean_working, np.float64))


def writes(W, u, active_repeating, active_working):
    """Returns how much each neuron of a layer writes along u: its output column's part along u times its
    activity difference between the two states.
    """
    # in words: a neuron's write along u is its output column dotted with u, times how active it is; summed over a
    # layer this says how hard that layer drives the direction, and it picks out the same 2 layers Astra chose
    return (u @ W) * (np.asarray(active_repeating) - np.asarray(active_working))


def unit(v):
    return (np.asarray(v, np.float64) / np.linalg.norm(v)).astype(np.float32)


def remove_direction(W, u, columns, strength):
    """Returns W with the chosen columns' write along u scaled back by strength.

    Strength 1 removes the write, and 6 reverses it fivefold.
    """
    new = W.copy()
    new[:, columns] -= strength * np.outer(u, u @ W[:, columns])
    return new


def steady_reader(x, ridge: float = 1e-2):
    """Returns w with w . x near 1 at every row, by generalised least squares."""
    mean = x.mean(0)
    centred = x - mean
    covariance = centred.T @ centred / len(x)
    covariance += ridge * np.trace(covariance) / len(mean) * np.eye(len(mean))
    solved = np.linalg.solve(covariance, mean)
    return (solved / (mean @ solved)).astype(np.float32)


def logit_vector(targets, keep_still, embed, gain, residual_rms, ridge: float = 1e-3):
    """Returns the residual change that moves each target logit by the amount wanted.

    targets maps token id to logit change. The logits of the other tokens in keep_still are held as still as
    constrained least squares allows.
    """
    keep = [t for t in keep_still if t not in targets]
    other = embed[keep] * gain
    wanted = embed[list(targets)] * gain
    gram = other.T @ other / len(keep)
    gram += ridge * np.trace(gram) / len(gain) * np.eye(len(gain))
    solved = np.linalg.solve(gram, wanted.T)
    change = np.array(list(targets.values()), dtype=np.float64) * residual_rms
    return (solved @ np.linalg.solve(wanted @ solved, change)).astype(np.float32)


def detector(positive, negative_groups, ridge: float = 1e-2) -> tuple:
    """Returns (w, mid) of a linear score, w . x - mid, that is about +1 on positive rows and -1 on negative ones.

    Linear discriminant analysis. Each negative group counts equally, so a small group of hard cases is not
    drowned by a large group of easy ones.
    """
    means = [g.mean(0) for g in negative_groups]
    negative_mean = np.mean(means, 0)
    positive_mean = positive.mean(0)
    parts = [np.cov(g[::3].T) for g in negative_groups] + [np.cov(positive.T)]
    within = np.mean(parts, 0)
    within += ridge * np.trace(within) / len(within) * np.eye(len(within))
    w = np.linalg.solve(within, positive_mean - negative_mean)
    high, low = positive_mean @ w, negative_mean @ w
    return (2 * w / (high - low)).astype(np.float32), float((high + low) / (high - low))


def firing_point(positive_scores, negative_scores):
    """Returns (limit, typical firing score) for a gated neuron, or None when the two groups overlap too much."""
    limit = float(np.percentile(negative_scores, 99.9))
    typical = float(np.percentile(positive_scores, 90))
    return (limit, typical) if typical >= limit + 0.1 else None


def steady_neuron(reader, vector) -> tuple:
    """Returns the gate row, up row and output column of an always-on neuron that writes vector."""
    return STEADY_GATE * reader, reader, vector / silu(STEADY_GATE)


def gated_neuron(w, mid, limit, reader, region_w, region_mid, vector, typical_score, typical_region) -> tuple:
    """Returns the gate row, up row and output column of a gated neuron.

    The neuron is off until the score w . x - mid passes limit. The up row reads the region where the fix applies,
    so the output vanishes or reverses outside it. vector is the output wanted at a typical firing row, which has
    score typical_score and region score typical_region.
    """
    gate = GATE_SHARPNESS * (w - (mid + limit) * reader)
    up = region_w - region_mid * reader
    at_typical = silu(GATE_SHARPNESS * (typical_score - limit)) * typical_region
    return gate, up, vector / at_typical


# ---- whether a change is kept ----

def paired_gain(before, after) -> tuple:
    """Returns the change in accuracy over the same problems, with its standard error."""
    ids = sorted(set(before) & set(after))
    d = [after[i] - before[i] for i in ids]
    mean = sum(d) / len(d)
    variance = sum((x - mean) ** 2 for x in d) / max(len(d) - 1, 1)
    return mean, math.sqrt(variance / len(d))


def guard_numbers(rows, close) -> dict:
    """Returns what a model does on the general prompts: the shares run out, closed and empty, and the median
    thinking length.
    """
    n = len(rows)
    closed = [r for r in rows if close and close in r["text"]]
    lengths = sorted(len(r["text"].split(close)[0]) for r in closed) if close else sorted(len(r["text"]) for r in rows)
    answers = [r["text"].split(close)[-1].strip() if close else r["text"].strip() for r in closed or rows]
    return {"ran_out": sum(r["finish"] == "length" for r in rows) / n, "closed": len(closed) / n,
            "median_length": lengths[len(lengths) // 2] if lengths else 0,
            "empty_answers": sum(not a for a in answers) / max(len(answers), 1)}


def guard_passes(before, after):
    """Says whether a change leaves general text unharmed.

    It fails a change that raises the run-out share by more than 0.03, halves the median thinking length, or
    raises the empty-answer share by more than 0.02.
    """
    return (after["ran_out"] <= before["ran_out"] + 0.03 and after["median_length"] >= 0.5 * before["median_length"]
            and after["empty_answers"] <= before["empty_answers"] + 0.02)


def keep(gain, standard_error, guard_ok):
    return gain > 2 * standard_error and gain > 0 and guard_ok
