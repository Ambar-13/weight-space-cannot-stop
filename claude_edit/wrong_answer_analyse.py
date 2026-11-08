"""Scores the wrong-answer test.

    python3 claude_edit/wrong_answer_analyse.py [<folder>]

It reads claude_edit/wrong_answer/, or a copy of it given as the first argument, and prints the numbers and the
verdict under the rules fixed before the run (evidence/preregistered.md, entry 2026-11-08 23:00).

1. Can the stacked edit's own state tell a wrong finished answer from a right one? A ridge probe on the residual stream
   at the last token before </think>, per layer, with 5-fold cross-validation over problems (1 answer per problem), the
   layer and the ridge strength chosen inside each training fold. Baselines use only the text and the output there.
2. Would more thinking fix the wrong ones? Each finished answer was continued after "Wait,";
   a continuation counts as cut when its thinking plus the continuation passes 32,768 tokens, the original limit.
"""
import glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "wrong_answer")
LIMIT = 32768
LAMBDAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
rng = np.random.default_rng(20261108)


def auroc(score, wrong):
    """Returns the chance that a wrong answer outscores a right one, with ties counted as half."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_score = score[order]
    i = 0
    while i < len(score):  # average ranks over ties
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_wrong, n_right = wrong.sum(), (1 - wrong).sum()
    return (ranks[wrong == 1].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right)


def folds(wrong, k, seed):
    """Returns a fold number from 0 to k-1 per row, dealt out evenly within the wrong and the right answers."""
    local = np.random.default_rng(seed)
    fold = np.empty(len(wrong), int)
    for label in (0, 1):
        idx = np.flatnonzero(wrong == label)
        local.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def ridge_scores(x_train, y_train, x_test, lambdas) -> list:
    """Returns the test scores of a ridge fit, one array per ridge strength.

    Features are standardised on the training rows, and one eigendecomposition serves every strength.
    """
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    a, b = (x_train - mean) / std, (x_test - mean) / std
    values, vectors = np.linalg.eigh(a.T @ a)
    projected = vectors.T @ (a.T @ (y_train - y_train.mean()))
    return [b @ (vectors @ (projected / (values + lam))) for lam in lambdas]


def nested(features, wrong, k: int = 5, inner: int = 4):
    """Returns out-of-fold scores, with the feature set and ridge strength chosen by inner folds.

    features maps a name to a feature matrix. Returns the scores, their AUROC, its standard error
    over the outer folds, and the (name, strength) chosen in each fold.
    """
    outer = folds(wrong, k, 1)
    scores = np.zeros(len(wrong))
    chosen = []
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
        chosen.append((name, lam))
        scores[test] = ridge_scores(features[name][train], wrong[train], features[name][test], [lam])[0]
    per_fold = [auroc(scores[outer == f], wrong[outer == f]) for f in range(k)]
    return scores, auroc(scores, wrong), np.std(per_fold, ddof=1) / np.sqrt(k), chosen


def bootstrap_se(values, n: int = 2000):
    """Returns the bootstrap standard error of the mean of values, from n resamples."""
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return np.std(means, ddof=1)


answers = {}
for path in sorted(glob.glob(os.path.join(DATA, "gen*", "edited.jsonl"))):
    for line in open(path):
        a = json.loads(line)
        answers[a["id"]] = a
read = np.load(os.path.join(DATA, "read.npz"))
ids = [str(i) for i in read["ids"]]
wrong = 1 - read["correct"].astype(int)
total = len(answers)
finished = len(ids)
print("== The answers")
print(f"  {total} problems, 1 answer each: right {sum(a['correct'] for a in answers.values())}, "
      f"cut at the limit {sum(a['finish'] == 'length' for a in answers.values())}, finished {finished} "
      f"(of which wrong {wrong.sum()}, {100 * wrong.sum() / total:.1f}% of all answers)")
assert total == 1024 and all(answers[i]["finish"] == "stop" for i in ids)

print("== 1. Can its own state tell wrong from right? (AUROC: chance 0.5; a wrong answer scoring above a right one)")
states = read["states"].astype(np.float32)
layers = {f"layer {l}": states[:, l] for l in range(states.shape[1])}
probe_scores, probe_auc, probe_se, probe_chosen = nested(layers, wrong)
print(f"  probe, layer and strength chosen inside each fold: AUROC {probe_auc:.3f} (se over folds {probe_se:.3f}); "
      f"chosen {probe_chosen}")
for name in [f"layer {l}" for l in sorted(set(range(0, states.shape[1], 3)) | {states.shape[1] - 1})]:
    _, auc, se, _ = nested({name: layers[name]}, wrong)
    print(f"    {name}: {auc:.3f} ({se:.3f})")
texts = [answers[i]["text"][: answers[i]["text"].index("</think>")] for i in ids]
simple = {
    "thinking tokens": read["thinking_tokens"].astype(float),
    "</think> log-probability": read["end_logprob"],
    "entropy at the stop": read["entropy"],
    "Wait count": np.array([len(re.findall(r"\bWait\b", t)) for t in texts], float),
    "lines": np.array([t.count("\n") for t in texts], float),
    "distinct boxed answers in the thinking":
        np.array([len(set(re.findall(r"\\boxed\{([^{}]*)\}", t))) for t in texts], float),
    "check or verify words":
        np.array([len(re.findall(r"\b(?:check|verify|double-check|recheck)\b", t, re.I)) for t in texts], float),
}
best_single = 0
for name, v in simple.items():
    auc = auroc(v, wrong)
    best_single = max(best_single, auc, 1 - auc)
    print(f"  baseline, {name} alone (either direction, fitted on all, so optimistic): {max(auc, 1 - auc):.3f}")
_, base_auc, base_se, _ = nested({"simple": np.stack(list(simple.values()), 1)}, wrong)
best_baseline = max(base_auc, best_single)
print(f"  baseline, ridge on all 7 together, nested: {base_auc:.3f} ({base_se:.3f}); best baseline {best_baseline:.3f}")
print(f"  probe minus best baseline: {probe_auc - best_baseline:+.3f}")
# A stricter baseline: how hard the problem is, from the practice file's own labels.
practice = {}
for line in open(os.path.join(os.path.dirname(HERE), "practice", "math_train.jsonl")):
    r = json.loads(line)
    practice[r["id"]] = r
level = np.array([float(practice[i]["level"].split()[-1]) if practice[i]["level"].split()[-1].isdigit() else 3.0
                  for i in ids])
subjects = sorted({practice[i]["subject"] for i in ids})
subject = np.array([[practice[i]["subject"] == x for x in subjects] for i in ids], float)
print(f"  baseline, problem level alone (fitted on all, optimistic): "
      f"{max(auroc(level, wrong), 1 - auroc(level, wrong)):.3f}")
_, hard_auc, hard_se, _ = nested({"difficulty": np.concatenate([level[:, None], subject], 1)}, wrong)
_, all_auc, all_se, _ = nested({"all": np.concatenate([np.stack(list(simple.values()), 1), level[:, None],
                                                       subject], 1)}, wrong)
print(f"  baseline, level and subject, nested: {hard_auc:.3f} ({hard_se:.3f}); "
      f"the 7 text cues plus level and subject, nested: {all_auc:.3f} ({all_se:.3f})")
_, both_auc, both_se, _ = nested({f"layer {l} + cues": np.concatenate([states[:, l],
                                                                       np.stack(list(simple.values()), 1),
                                                                       level[:, None], subject], 1)
                                  for l in (3, 16)}, wrong)
print(f"  probe minus the stricter baseline: {probe_auc - max(all_auc, best_baseline):+.3f}; "
      f"a layer (3 or 16) together with all cues, nested: {both_auc:.3f} ({both_se:.3f})")

print("== 2. Would more thinking fix them? (each finished answer continued after \"Wait,\")")
more = {}
for line in open(os.path.join(DATA, "more", "edited.jsonl")):
    m = json.loads(line)
    more[m["id"]] = m
assert set(more) == set(ids)
extra = os.path.join(DATA, "more2", "edited.jsonl")
if os.path.exists(extra):  # the continuations the 8,192 cap cut, carried on toward the 32,768 limit
    for line in open(extra):
        m = json.loads(line)
        more[m["id"]] = {**m, "tokens": 8192 + m["tokens"]}
    print(f"  {sum(1 for _ in open(extra))} continuations cut by the 8,192 cap were carried on "
          f"toward the 32,768 limit")
cont = np.array([more[i]["correct"] for i in ids])
cut = np.array([more[i]["finish"] == "length" or read["thinking_tokens"][k] + more[i]["tokens"] > LIMIT
                for k, i in enumerate(ids)])
cont = np.where(cut, 0, cont)
fixed = (wrong == 1) & (cont == 1)
broken = (wrong == 0) & (cont == 0)
print(f"  wrong answers turned right: {fixed.sum()} of {wrong.sum()} ({100 * fixed.sum() / wrong.sum():.1f}%); "
      f"right answers turned wrong or cut: {broken.sum()} of {(1 - wrong).sum()} "
      f"({100 * broken.sum() / (1 - wrong).sum():.1f}%); "
      f"continuations cut: {cut.sum()} of {finished}")
change = np.zeros(total)
change[:finished] = cont - (1 - wrong)  # cut answers keep their mark, so they change nothing
print(f"  continuing every finished answer: {100 * change.mean():+.2f} points of accuracy on all {total} "
      f"(se {100 * bootstrap_se(change):.2f})")
ceiling = np.zeros(total)
ceiling[:finished] = fixed
print(f"  ceiling with a perfect gate (continue only the wrong ones): {100 * ceiling.mean():+.2f} points "
      f"(se {100 * bootstrap_se(ceiling):.2f})")
for share in (0.1, 0.2, 0.3, 0.4, 0.5):
    flagged = probe_scores >= np.quantile(probe_scores, 1 - share)
    gated = np.zeros(total)
    gated[:finished] = np.where(flagged, cont - (1 - wrong), 0)
    print(f"  gate on the out-of-fold probe, top {int(100 * share)}% of finished answers continued: "
          f"{100 * gated.mean():+.2f} points (se {100 * bootstrap_se(gated):.2f}); "
          f"flagged wrong {int((flagged & (wrong == 1)).sum())} of {int(flagged.sum())}")

print("== Rules fixed before the run (evidence/preregistered.md, entry 2026-11-08 23:00)")
probe_dead = probe_auc < 0.65 or probe_auc < best_baseline + 0.03
ceiling_dead = 100 * ceiling.mean() < 3
go = probe_auc >= 0.70 and probe_auc >= best_baseline + 0.05 and 100 * ceiling.mean() >= 5
print(f"  probe rule: {'dies' if probe_dead else 'survives'} "
      f"(AUROC {probe_auc:.3f}, best baseline {best_baseline:.3f})")
print(f"  ceiling rule: {'dies' if ceiling_dead else 'survives'} (ceiling {100 * ceiling.mean():.2f} points)")
print("  verdict:", "the route dies" if probe_dead or ceiling_dead else ("the route goes on" if go else "unclear"))
