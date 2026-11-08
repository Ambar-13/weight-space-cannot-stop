"""Gives the wrong-answer probe's AUROC a confidence interval over problems, and its lead over the text baseline.

    python3 analysis/probe_bootstrap.py <wrong-answer folder> <practice/math_train.jsonl>

The probe and the baseline are the ones claude_edit/wrong_answer_analyse.py reports: a ridge read of the hidden
state at the last token before </think>, with the layer and ridge strength chosen inside each of 5 folds, and a
ridge on the 7 text cues plus the problem's level and subject, chosen the same way. Both give one out-of-fold score
per finished answer. The bootstrap resamples answers (one per problem) 2,000 times and recomputes both AUROCs on
each resample, so the interval covers which problems were drawn, not only how the folds were cut. Needs numpy only.
"""
import json
import os
import re
import sys

import numpy as np

LAMBDAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]


def auroc(score, wrong):
    """Returns the chance that a wrong answer outscores a right one, with ties counted as half."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_score = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_wrong, n_right = wrong.sum(), (1 - wrong).sum()
    return (ranks[wrong == 1].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right)


def folds(wrong, k, seed):
    """Returns a fold number per row, dealt out evenly within the wrong and the right answers."""
    local = np.random.default_rng(seed)
    fold = np.empty(len(wrong), int)
    for label in (0, 1):
        idx = np.flatnonzero(wrong == label)
        local.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def ridge_scores(x_train, y_train, x_test, lambdas):
    """Returns the test scores of a ridge fit, one array per strength.

    With fewer training rows than features it solves the same ridge in the rows' space, which gives the same
    scores at a fraction of the cost: b (A^T A + l I)^-1 A^T y = b A^T (A A^T + l I)^-1 y.
    """
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    a, b = (x_train - mean) / std, (x_test - mean) / std
    centred = y_train - y_train.mean()
    if a.shape[0] < a.shape[1]:
        values, vectors = np.linalg.eigh(a @ a.T)
        cross, projected = (b @ a.T) @ vectors, vectors.T @ centred
        return [cross @ (projected / (values + lam)) for lam in lambdas]
    values, vectors = np.linalg.eigh(a.T @ a)
    projected = vectors.T @ (a.T @ centred)
    return [b @ (vectors @ (projected / (values + lam))) for lam in lambdas]


def nested(features, wrong, k=5, inner=4):
    """Returns out-of-fold scores, with the feature set and ridge strength chosen by inner folds."""
    outer = folds(wrong, k, 1)
    scores = np.zeros(len(wrong))
    for f in range(k):
        train, test = outer != f, outer == f
        inner_fold = folds(wrong[train], inner, 2 + f)
        best = None
        for name, x in features.items():
            inner_auc = np.zeros((inner, len(LAMBDAS)))
            for g in range(inner):
                tr, te = inner_fold != g, inner_fold == g
                for j, s in enumerate(ridge_scores(x[train][tr], wrong[train][tr], x[train][te], LAMBDAS)):
                    inner_auc[g, j] = auroc(s, wrong[train][te])
            j = int(np.argmax(inner_auc.mean(0)))
            if best is None or inner_auc.mean(0)[j] > best[0]:
                best = (inner_auc.mean(0)[j], name, LAMBDAS[j])
        _, name, lam = best
        scores[test] = ridge_scores(features[name][train], wrong[train], features[name][test], [lam])[0]
    return scores


def text_features(answers, ids, practice_path, read):
    """Returns the baseline's features: wrong_answer_analyse.py's 7 text cues, and the problem's level and subject."""
    texts = [answers[i]["text"][: answers[i]["text"].index("</think>")] for i in ids]
    cues = np.stack([
        read["thinking_tokens"].astype(float),
        read["end_logprob"],
        read["entropy"],
        np.array([len(re.findall(r"\bWait\b", t)) for t in texts], float),
        np.array([t.count("\n") for t in texts], float),
        np.array([len(set(re.findall(r"\\boxed\{([^{}]*)\}", t))) for t in texts], float),
        np.array([len(re.findall(r"\b(?:check|verify|double-check|recheck)\b", t, re.I)) for t in texts], float),
    ], 1)
    practice = {}
    for line in open(practice_path):
        row = json.loads(line)
        practice[row["id"]] = row
    level = np.array([float(practice[i]["level"].split()[-1]) if practice[i]["level"].split()[-1].isdigit() else 3.0
                      for i in ids])
    subjects = sorted({practice[i]["subject"] for i in ids})
    subject = np.array([[practice[i]["subject"] == x for x in subjects] for i in ids], float)
    return np.concatenate([cues, level[:, None], subject], 1)


def main():
    data, practice_path = sys.argv[1:3]
    answers = {}
    for name in sorted(os.listdir(data)):
        path = os.path.join(data, name, "edited.jsonl")
        if name.startswith("gen") and os.path.exists(path):
            for line in open(path):
                row = json.loads(line)
                answers[row["id"]] = row
    read = np.load(os.path.join(data, "read.npz"))
    ids = [str(i) for i in read["ids"]]
    wrong = 1 - read["correct"].astype(int)
    states = read["states"].astype(np.float32)
    probe = nested({f"layer {l}": states[:, l] for l in range(states.shape[1])}, wrong)
    baseline = nested({"text": text_features(answers, ids, practice_path, read)}, wrong)
    print(f"answers {len(ids)}, wrong {wrong.sum()}; probe AUROC {auroc(probe, wrong):.3f}, "
          f"text baseline AUROC {auroc(baseline, wrong):.3f}")
    rng = np.random.default_rng(20261110)
    draws = []
    for _ in range(2000):
        pick = rng.integers(0, len(ids), len(ids))
        if 0 < wrong[pick].sum() < len(pick):
            draws.append((auroc(probe[pick], wrong[pick]), auroc(baseline[pick], wrong[pick])))
    draws = np.array(draws)
    for label, values in (("probe", draws[:, 0]), ("text baseline", draws[:, 1]),
                          ("probe minus text baseline", draws[:, 0] - draws[:, 1])):
        low, high = np.percentile(values, [2.5, 97.5])
        print(f"{label}: bootstrap se {values.std(ddof=1):.3f}, 95% interval {low:.3f} to {high:.3f} "
              f"({len(values)} resamples over problems)")


if __name__ == "__main__":
    main()
