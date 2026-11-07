"""Checks edits.py on small made-up cases and, when stored runs are present, on what the loop must find in them.

    cd auto_edit && python3 test_edits.py
"""
import glob, json, os
import numpy as np
import edits as E


def test_outcomes():
    assert E.outcome({"correct": 1, "finish": "length"}) == "right"
    assert E.outcome({"correct": 0, "finish": "length"}) == "ran_out"
    assert E.outcome({"correct": 0, "finish": "stop", "pred": None}) == "no_answer"
    assert E.outcome({"correct": 0, "finish": "stop", "pred": "3"}) == "wrong"


def test_repeat_onset_finds_the_loop():
    text = "\n".join(f"line {i} of real work" for i in range(100)) + "\n" + "\n".join(["Wait, check again."] * 200)
    assert abs(E.repeat_onset(text) - text.index("Wait")) < 30


def test_remove_direction_touches_only_chosen_columns():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(16, 40)).astype(np.float32)
    u = rng.normal(size=16).astype(np.float32)
    u /= np.linalg.norm(u)
    new = E.remove_direction(W, u, np.array([1, 5]), 1.0)
    assert np.allclose(u @ new[:, [1, 5]], 0, atol=1e-5)
    assert np.array_equal(np.delete(new, [1, 5], 1), np.delete(W, [1, 5], 1))


def test_writes_rank_the_neuron_that_writes_on_repeating_lines():
    W = np.zeros((4, 3), np.float32)
    W[0, 1] = 1.0
    W[0, 2] = 1.0
    u = np.array([1, 0, 0, 0], np.float32)
    w = E.writes(W, u, np.array([0, 5, 1.0]), np.array([0, 1, 1.0]))
    assert np.argmax(w) == 1 and w[2] == 0


def test_steady_reader_is_steady():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5000, 32)) * 0.2 + rng.normal(size=32)
    assert abs((x @ E.steady_reader(x)).mean() - 1) < 0.02


def test_logit_vector_hits_its_targets():
    rng = np.random.default_rng(2)
    embed = rng.normal(size=(300, 32)).astype(np.float32)
    gain = np.ones(32, np.float32)
    v = E.logit_vector({7: 4.0}, list(range(20, 200)), embed, gain, 1.0)
    assert abs(embed[7] @ v - 4.0) < 0.05


def test_detector_separates():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(800, 16)) + 3
    b = rng.normal(size=(800, 16)) - 3
    w, mid = E.detector(a, [b])
    assert (a @ w - mid).mean() > 0.8 and (b @ w - mid).mean() < -0.8


def test_gated_neuron_output_at_a_typical_row():
    rng = np.random.default_rng(4)
    d = 8
    reader = np.zeros(d, np.float32)
    reader[0] = 1
    w = np.zeros(d, np.float32)
    w[1] = 1
    region = np.zeros(d, np.float32)
    region[2] = 1
    gate, up, column = E.gated_neuron(w, 0.0, 0.5, reader, region, 0.0, np.ones(d, np.float32), 0.8, 0.5)
    x = np.zeros(d, np.float32)
    x[0], x[1], x[2] = 1, 0.8, 0.5
    out = E.silu(gate @ x) * (up @ x) * column
    assert np.allclose(out, 1, atol=1e-3)
    x[1] = -1
    assert np.abs(E.silu(gate @ x) * (up @ x) * column).max() < 1e-2


def test_firing_point_refuses_overlap_and_keeps_the_typical_row_above_the_limit():
    rng = np.random.default_rng(5)
    low = rng.normal(-1, 0.3, 100000)
    limit, typical = E.firing_point(rng.normal(1, 0.3, 5000), low)
    assert typical > limit
    assert E.firing_point(rng.normal(-1, 0.3, 5000), low) is None


def test_keep_needs_two_standard_errors():
    assert E.keep(0.05, 0.02, True) and not E.keep(0.03, 0.02, True) and not E.keep(0.05, 0.02, False)


def test_guard_catches_an_early_false_alarm():
    before = {"ran_out": 0.05, "closed": 0.95, "median_length": 6000, "empty_answers": 0.0}
    after = {"ran_out": 0.01, "closed": 1.0, "median_length": 250, "empty_answers": 0.0}
    assert not E.guard_passes(before, after)


def test_finds_the_marker_word_on_stored_runs():
    paths = glob.glob("../claude_edit/passes/001_baseline_dev/original.jsonl")
    if not paths:
        return
    rows = [json.loads(line) for line in open(paths[0])]
    assert E.marker_words(rows)[0][0] == "Wait", E.marker_words(rows)
    assert E.closing_strings(rows, ["</think>", "<think>", "<|im_end|>"])[0][0] == "</think>"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
