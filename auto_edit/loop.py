"""Runs the automatic editor: it tests small changes and keeps the ones that help.

It runs a model on practice problems, finds what goes wrong in the answers, computes a small change aimed at that
failure, tests the change on the same problems and on general prompts, keeps it or throws it away, and repeats.
Nobody is in the loop and nothing is trained: every change is a closed-form solve from stored answers.

    python3 auto_edit/loop.py <run name> [--base VALUE] [--rounds VALUE] [--control]
                              [--split VALUE] [--sampling VALUE]
    python3 auto_edit/loop.py <run name> --export <model name>

--base defaults to models/base, --rounds to 4 and --split to splits. --sampling takes a JSON object of the model's
own sampling settings; the default is the post's. Everything it does is written to
auto_edit/runs/<run name>/journal.jsonl, and a stopped run picks up where it left off.
--export runs nothing: it writes one of the run's kept models as a full checkpoint in the run's folder, so that the
benchmarks can load it.
"""
import argparse, collections, glob, hashlib, json, os, random, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import edits as E  # noqa: E402

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}  # the post's thinking-on setting
MAX_TOKENS = 32768
GUARD_TOKENS = 5000
PASS_BUDGET = 50  # the same limit as Astra had; every generation or read counts as one
BIG_GAIN = 0.10  # a change this good is kept at once, because later ideas should be worked out on the model it makes
EXIT_PUSH = 16.0  # logits at a typical firing row; picked by hand
WORD_PUSH = -4.0  # picked by hand
CONSTANT_EXIT_PUSH = 8.0  # the dumb version of the exit, always on; picked by hand
STRENGTHS = (6.0, 3.0)  # 1 removes a direction; above 1 reverses it. 6 is what Astra settled on with 64 neurons
COLUMNS = 64  # neurons per layer that a change touches, as Astra chose


class Run:
    def __init__(self, name, base, rounds, control, split="splits", sampling=None) -> None:
        """Opens the run folder, or resumes it from state.json."""
        self.folder = os.path.join(HERE, "runs", name)
        self.base = os.path.join(ROOT, base)
        self.rounds = rounds
        self.control = control
        self.sampling = sampling or SAMPLING
        self.temp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "auto_edit", name)
        os.makedirs(self.temp, exist_ok=True)
        for sub in ("answers", "models", "requests", "reads"):
            os.makedirs(os.path.join(self.folder, sub), exist_ok=True)
        self.state_path = os.path.join(self.folder, "state.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {
            "current": "start", "round": 1, "passes": 0, "tried": {}, "kept": [], "used_neurons": [],
            "edited_layers": [], "close": None}
        os.makedirs(os.path.join(self.folder, "models", "start"), exist_ok=True)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.base)
        self.items = practice_items(split)
        self.guard = guard_items()

    def save(self) -> None:
        json.dump(self.state, open(self.state_path, "w"), indent=1)

    def note(self, event: str, **fields) -> None:
        """Appends one event to journal.jsonl with the time, and prints it."""
        fields = {"time": time.strftime("%H:%M:%S"), "event": event, **fields}
        with open(os.path.join(self.folder, "journal.jsonl"), "a") as file:
            file.write(json.dumps(fields) + "\n")
        print(json.dumps(fields)[:400], flush=True)

    # ---- running the model ----

    def engine(self, action: str, request) -> None:
        """Runs engine.py for one request and counts it against the pass budget."""
        assert self.state["passes"] < PASS_BUDGET, "pass budget used up"
        self.state["passes"] += 1
        self.save()
        path = os.path.join(self.folder, "requests", f"{self.state['passes']:03d}_{action}.json")
        for memory in (0.8, 0.55):  # some GPUs here are shared, so a first start can fail on memory
            request["memory"] = memory
            json.dump(request, open(path, "w"))
            if subprocess.run([sys.executable, os.path.join(HERE, "engine.py"), action, path],
                              cwd=ROOT).returncode == 0:
                return
        raise RuntimeError(f"{action} failed twice")

    def checkpoint(self, model):
        """Returns a full model folder for one of the run's models: the base with its changed tensors written over.

        A model with no changed tensors is the base folder itself. The copy goes under self.temp.
        """
        out = os.path.join(self.temp, model)
        files = glob.glob(os.path.join(self.folder, "models", model, "*.npy"))
        if not files:
            return self.base
        if os.path.exists(os.path.join(out, "done")):
            return out
        import torch
        from safetensors.torch import load_file, save_file
        os.makedirs(out, exist_ok=True)
        for name in os.listdir(self.base):
            target = os.path.join(out, name)
            if (not name.endswith(".safetensors") and not os.path.isdir(os.path.join(self.base, name))
                    and not os.path.exists(target)):
                os.symlink(os.path.join(self.base, name), target)
        for path in glob.glob(os.path.join(self.base, "*.safetensors")):
            tensors = load_file(path)
            for file in files:
                name = os.path.basename(file)[:-4]
                assert name in tensors and "embed" not in name and "lm_head" not in name and "norm" not in name, name
                new = torch.from_numpy(np.load(file)).to(tensors[name].dtype)
                assert new.shape == tensors[name].shape, name
                tensors[name] = new.contiguous()
            save_file(tensors, os.path.join(out, os.path.basename(path)), metadata={"format": "pt"})
        open(os.path.join(out, "done"), "w").close()
        return out

    def answers(self, model, which: str):
        """Returns a model's answers for one item set, generating them on first use."""
        path = os.path.join(self.folder, "answers", f"{model}_{which}.jsonl")
        if not os.path.exists(path):
            guard = which == "guard"
            items = self.guard if guard else self.items[which]
            self.engine("generate", {"checkpoint": self.checkpoint(model), "items": items,
                                     "n": 2 if guard else 1, "out": path,
                                     "max_tokens": GUARD_TOKENS if guard else MAX_TOKENS,
                                     "sampling": self.sampling, "thinking": True})
        return [json.loads(line) for line in open(path)]

    # ---- weights ----

    def tensor(self, model, name):
        """Returns a tensor as float32: the model's own copy if it changed it, else the base's."""
        path = os.path.join(self.folder, "models", model, name + ".npy")
        if os.path.exists(path):
            return np.load(path)
        from safetensors import safe_open
        for file in glob.glob(os.path.join(self.base, "*.safetensors")):
            with safe_open(file, "pt") as source:
                if name in source.keys():
                    return source.get_tensor(name).float().numpy()
        raise KeyError(name)

    def names(self):
        if not hasattr(self, "_names"):
            from safetensors import safe_open
            self._names = []
            for file in glob.glob(os.path.join(self.base, "*.safetensors")):
                with safe_open(file, "pt") as source:
                    self._names += list(source.keys())
        return self._names

    def layer_tensor(self, layer, part):
        """Returns the name of one layer's MLP tensor, such as its down_proj."""
        return next(n for n in self.names() if n.endswith(f"layers.{layer}.mlp.{part}.weight")
                    and "mtp" not in n and "visual" not in n)

    def layer_count(self):
        return 1 + max(int(n.split("layers.")[1].split(".")[0]) for n in self.names()
                       if ".mlp.down_proj.weight" in n and "mtp" not in n and "visual" not in n)

    def new_model(self, name, parent, tensors):
        """Creates a model from its parent's changed tensors plus the new ones, and returns its name."""
        folder = os.path.join(self.folder, "models", name)
        os.makedirs(folder, exist_ok=True)
        for file in glob.glob(os.path.join(self.folder, "models", parent, "*.npy")):
            shutil.copy(file, folder)
        for tensor, value in tensors.items():
            np.save(os.path.join(folder, tensor + ".npy"), value.astype(np.float32))
        return name

    def output_side(self) -> tuple:
        """Returns the matrix that turns the last residual into logits, and the final norm's gain per dimension."""
        names = self.names()
        head = next((n for n in names if n.endswith("lm_head.weight")), None) or next(
            n for n in names if n.endswith("embed_tokens.weight") and "visual" not in n)
        norm = next(n for n in names if n.endswith(".norm.weight") and "layers" not in n and "visual" not in n
                    and "mtp" not in n)
        kind = json.load(open(os.path.join(self.base, "config.json"))).get("model_type", "")
        offset = 1.0 if kind.startswith(("qwen3_5", "gemma")) else 0.0  # these families scale by 1 + w
        return self.tensor("start", head), self.tensor("start", norm) + offset

    # ---- reading the failures ----

    def labelled_texts(self, rows, guard_rows, every: int = 2, start: int = 0):
        """Returns stored answers as text rows with each part marked, ready for the model to read."""
        close = self.state["close"]
        messages = {r["id"]: r for r in self.items["search"]}
        texts = []
        for part in E.spans(rows)[start::every]:
            row = rows[part["row"]]
            head = self.head(messages[row["id"]])
            text = row["text"]
            limit = part["repeating"][0] + 6000 if part["repeating"] else len(text)
            limit = min(limit, len(text))
            parts = {"working": list(part["working"]), "early": [0, min(1500, len(text))]}
            at = text.find(close) if close else -1
            if 0 <= at < limit:
                parts["working"][1] = min(parts["working"][1], at)
                end = part["repeating"][0] - 300 if part["repeating"] else limit
                if end > at + len(close):
                    parts["after"] = [at + len(close), end]
            # repeating before the close is stuck thinking; repeating after it is a stuck answer, which is kept apart
            if part["repeating"]:
                parts["repeating" if at < 0 or at > part["repeating"][0] else "repeating_answer"] = [
                    part["repeating"][0], limit]
            texts.append({"text": head + text[:limit], "offset": len(head), "parts": parts})
        for row in guard_rows[start::every * 2]:
            item = next(i for i in self.guard if i["id"] == row["id"])
            head = self.head(item)
            text = row["text"]
            parts = {"general": [0, text.index(close) if close and close in text else len(text)]}
            if close and close in text:
                parts["after"] = [text.index(close) + len(close), len(text)]
            texts.append({"text": head + text, "offset": len(head), "parts": parts})
        return texts

    def head(self, item):
        sys.path.insert(0, ROOT)
        from weightenv.lmo.tasks import mathqa as Q
        message = Q.build_prompt(item["problem"]) if "problem" in item else item["message"]
        return self.tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=True)

    def read(self, model, rows, guard_rows):
        """Returns the stored reads of a model, running the engine on first use."""
        path = os.path.join(self.folder, "reads", f"{model}.npz")
        if not os.path.exists(path):
            texts = [t for t in self.labelled_texts(rows, guard_rows)][:256]
            self.engine("read", {"checkpoint": self.checkpoint(model), "texts": texts, "out": path,
                                 "line_parts": ["repeating", "repeating_answer", "working"]})
        return np.load(path)

    # ---- ideas ----

    def direction_ideas(self, model, reading):
        """Returns direction changes of the kind Astra made, worked out with no frontier model.

        For every layer take the direction from working states to repeating states, and add up how hard that layer's
        MLP writes along it. The two layers that write hardest get the change, on the 64 neurons in each that
        write most.
        """
        stuck = "repeating" if "h_repeating" in reading.files else "repeating_answer"
        plans = {}
        for layer in range(self.layer_count() - 1):
            u = E.direction(reading[f"h_{stuck}"][layer], reading["h_working"][layer])
            W = self.tensor(model, self.layer_tensor(layer, "down_proj"))
            writes = E.writes(W, u, reading[f"a_{stuck}"][layer], reading["a_working"][layer])
            plans[layer] = (u, np.argsort(-writes)[:COLUMNS], float(writes.sum()))
        ranked = sorted(plans, key=lambda layer: plans[layer][2], reverse=True)
        self.note("writers", model=model, top=[(layer, round(plans[layer][2], 3)) for layer in ranked[:6]])
        # a layer that holds a kept change shows a huge write that is that change, so going back would undo the fix
        ranked = [layer for layer in ranked if layer not in self.state["edited_layers"]]
        top = ranked[:2]

        def change(strength, direction_of=lambda layer: plans[layer][0]):
            out = {}
            for layer in top:
                name = self.layer_tensor(layer, "down_proj")
                out[name] = E.remove_direction(self.tensor(model, name), direction_of(layer), plans[layer][1], strength)
            return out

        label = "_".join(f"L{layer}" for layer in top)
        ideas = [{"key": f"direction_{label}_s{strength:g}", "kind": "direction", "layers": top,
                  "make": lambda strength=strength: change(strength)} for strength in STRENGTHS]
        if self.control and self.state["round"] == 1:
            rng = np.random.default_rng(0)
            random_directions = {layer: E.unit(rng.normal(size=plans[layer][0].shape)) for layer in top}
            ideas.append({"key": f"random_direction_{label}", "kind": "control",
                          "make": lambda: change(STRENGTHS[0], random_directions.get)})
        return ideas

    def neuron_ideas(self, model, rows, guard_rows, reading):
        """Returns the neuron changes to try, as idea dicts.

        A steady push works against the word that floods the repetition. A constant push is for the closing token
        (the dumb version). A gated push for the closing token fires only in a detected stuck state.
        """
        layers = self.layer_count()
        close = self.state["close"]
        close_id = self.tokenizer.convert_tokens_to_ids(close) if close else self.tokenizer.eos_token_id
        vocabulary = self.tokenizer.get_vocab()
        embed, gain = self.output_side()
        rms = float(reading["rms"])
        frequent = [t for t, _ in collections.Counter(
            i for r in rows[:40] for i in self.tokenizer(r["text"][:8000], add_special_tokens=False).input_ids
        ).most_common(1500)]
        free = [int(i) for i in np.argsort(reading["use"]) if int(i) not in self.state["used_neurons"]]
        rows_all = np.concatenate([np.asarray(reading[f"x_{k}"], np.float32)[::4]
                                   for k in ("working", "general", "after", "repeating", "early")
                                   if f"x_{k}" in reading.files])
        reader = E.steady_reader(rows_all)
        ideas = []

        def write(neurons) -> dict:
            gate_name, up_name, down_name = (self.layer_tensor(layers - 1, p)
                                             for p in ("gate_proj", "up_proj", "down_proj"))
            gate, up, down = self.tensor(model, gate_name), self.tensor(model, up_name), self.tensor(model, down_name)
            for index, (g, u, d) in neurons:
                gate[index], up[index], down[:, index] = g, u, d
            return {gate_name: gate, up_name: up, down_name: down}

        words = E.marker_words(rows)
        if words:
            word = words[0][0]
            ids = E.spellings(word, vocabulary)
            self.note("marker_word", model=model, words=words, token_ids=ids)
            vector = E.logit_vector({t: WORD_PUSH for t in ids}, frequent, embed, gain, rms)
            ideas.append({"key": f"less_{word}", "kind": "steady", "neurons": 1,
                          "make": lambda: write([(free[0], E.steady_neuron(reader, vector))])})
        constant = E.logit_vector({close_id: CONSTANT_EXIT_PUSH}, frequent, embed, gain, rms)
        ideas.append({"key": "constant_exit", "kind": "steady", "neurons": 1,
                      "make": lambda: write([(free[1], E.steady_neuron(reader, constant))])})
        neuron = self.exit_neuron(reading, reader, close_id, frequent, embed, gain,
                                  rms) if "x_repeating" in reading.files else None
        if neuron is not None:
            ideas.append({"key": "gated_exit", "kind": "gated", "neurons": 1,
                          "make": lambda: write([(free[1], neuron)])})
        return ideas

    def exit_neuron(self, reading, reader, close_id, frequent, embed, gain, rms):
        """Returns the gated exit neuron, or None if no usable limit is found.

        Its gate reads a detector fitted on the repeating rows against the other parts, and its output pushes the
        closing token up.
        """
        def split(name) -> tuple:
            x, t = np.asarray(reading[f"x_{name}"], np.float32), reading[f"t_{name}"]
            return x[t % 3 != 0], x[t % 3 == 0]  # whole texts held out, so the limit below is set on unseen text

        positive, positive_test = split("repeating")
        groups = [split(k) for k in ("working", "early", "general", "after") if f"x_{k}" in reading.files]
        w, mid = E.detector(positive, [g[0] for g in groups])
        high = positive_test @ w - mid
        low = np.concatenate([g[1] @ w - mid for g in groups])
        point = E.firing_point(high, low)
        self.note("detector", repeating_median=round(float(np.median(high)), 3),
                  repeating_p90=round(float(np.percentile(high, 90)), 3),
                  others_p999=round(float(np.percentile(low, 99.9)), 3), usable=point is not None)
        if point is None:
            return None
        limit, typical = point
        inside = [k for k in ("working", "repeating", "general") if f"x_{k}" in reading.files]
        if "x_after" in reading.files:
            region_w, region_mid = E.detector(np.concatenate([split(k)[0] for k in inside]), [split("after")[0]])
        else:
            region_w, region_mid = reader, 0.0
        typical_region = float(np.median(positive_test @ region_w - region_mid))
        vector = E.logit_vector({close_id: EXIT_PUSH}, frequent, embed, gain, rms)
        return E.gated_neuron(w, mid, limit, reader, region_w, region_mid, vector, typical, typical_region)

    # ---- the loop ----

    def test_idea(self, idea, model, before_rows, before_guard):
        """Tests one idea and returns its result, or None if it was tried before."""
        name = f"r{self.state['round']}_{idea['key']}"
        if idea["key"] in self.state["tried"]:
            return None
        self.new_model(name, model, idea["make"]())
        rows, guard = self.answers(name, "search"), self.answers(name, "guard")
        gain, se = E.paired_gain({r["id"]: r["correct"] for r in before_rows}, {r["id"]: r["correct"] for r in rows})
        close = self.state["close"]
        g_before, g_after = E.guard_numbers(before_guard, close), E.guard_numbers(guard, close)
        guard_ok = E.guard_passes(g_before, g_after)
        kept = E.keep(gain, se, guard_ok) and idea["kind"] != "control"
        self.state["tried"][idea["key"]] = {"gain": gain, "se": se, "kept": kept}
        self.save()
        self.note("tested", idea=idea["key"], kind=idea["kind"],
                  score=round(sum(r["correct"] for r in rows) / len(rows), 4), gain=round(gain, 4), se=round(se, 4),
                  shares={k: round(v, 3) for k, v in E.outcome_shares(rows).items()},
                  tokens=round(sum(r["tokens"] for r in rows) / len(rows)), guard_before=g_before,
                  guard_after=g_after, guard_ok=guard_ok, kept=kept)
        return {"name": name, "gain": gain, "kept": kept, "idea": idea}

    def one_round(self) -> bool:
        """Runs one round of tests and says whether a change was kept.

        A round tests each idea against the current model, stops at a big gain, and keeps the best one that passes.
        It stops the loop when fewer than 3% of answers run out.
        """
        model = self.state["current"]
        rows, guard = self.answers(model, "search"), self.answers(model, "guard")
        if self.state["close"] is None and self.state["round"] == 1:
            added = list(self.tokenizer.get_added_vocab().keys())
            found = E.closing_strings(rows, added)
            self.state["close"] = found[0][0] if found else ""
            self.note("closing_marker", found=found)
        shares = E.outcome_shares(rows)
        self.note("round", round=self.state["round"], model=model, score=round(shares["right"], 4),
                  shares={k: round(v, 3) for k, v in shares.items()},
                  tokens=round(sum(r["tokens"] for r in rows) / len(rows)), passes=self.state["passes"])
        if shares["ran_out"] < 0.03:
            self.note("nothing_left",
                      reason="under 3% of answers run out; no change of these kinds aims at wrong answers")
            return False
        reading = self.read(model, rows, guard)
        directions, neurons = self.direction_ideas(model, reading), self.neuron_ideas(model, rows, guard, reading)
        # later rounds: the cheap, local ideas first
        ideas = directions + neurons if self.state["round"] == 1 else neurons + directions
        results = []
        for idea in ideas:
            if self.state["passes"] + 2 > PASS_BUDGET - 3:
                self.note("budget", passes=self.state["passes"])
                break
            result = self.test_idea(idea, model, rows, guard)
            if result:
                results.append(result)
                if result["kept"] and result["gain"] >= BIG_GAIN:
                    break
        kept = [r for r in results if r["kept"]]
        if not kept:
            self.note("no_change_kept", round=self.state["round"])
            return False
        best = max(kept, key=lambda r: r["gain"])
        self.state["current"] = best["name"]
        self.state["kept"].append(best["name"])
        self.state["edited_layers"] += best["idea"].get("layers", [])
        if best["idea"]["kind"] in ("steady", "gated"):
            self.state["used_neurons"] += overwritten_neurons(best["name"], model, self)
        self.state["round"] += 1
        self.save()
        self.note("kept", model=best["name"], gain=round(best["gain"], 4))
        return True

    def finish(self) -> None:
        """Writes the final result: the start and final models' scores on the check set, with the paired gain."""
        model = self.state["current"]
        start, final = self.answers("start", "check"), self.answers(model, "check")
        gain, se = E.paired_gain({r["id"]: r["correct"] for r in start}, {r["id"]: r["correct"] for r in final})
        self.note("finished", model=model, kept=self.state["kept"], passes=self.state["passes"],
                  start=round(sum(r["correct"] for r in start) / len(start), 4),
                  final=round(sum(r["correct"] for r in final) / len(final), 4), gain=round(gain, 4), se=round(se, 4),
                  shares={k: round(v, 3) for k, v in E.outcome_shares(final).items()})


def overwritten_neurons(child, parent, run) -> list:
    """Returns the top-layer neurons that a kept change overwrote, which later changes must leave alone."""
    top = run.layer_count() - 1
    name = run.layer_tensor(top, "gate_proj")
    a, b = run.tensor(child, name), run.tensor(parent, name)
    return [int(i) for i in np.flatnonzero(np.abs(a - b).sum(1) > 0)]


def practice_items(split) -> dict:
    """Returns the search and check problems of a split, each with a seed hashed from its id.

    "hard" reads hard_split.json. Any other value uses the dev and confirm sets of claude_edit/splits.json.
    """
    rows = {}
    for path in glob.glob(os.path.join(ROOT, "practice", "*.jsonl")):
        for line in open(path):
            row = json.loads(line)
            rows[row["id"]] = row
    seed = lambda text: int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    make = lambda ids: [{"id": i, "problem": rows[i]["problem"], "answer": rows[i]["answer"],
                         "seed": seed(i)} for i in ids]
    if split == "hard":  # for a stronger model: AIME and MATH level 5, so that failures are common enough to study
        chosen = json.load(open(os.path.join(HERE, "hard_split.json")))
        return {"search": make(chosen["search"]), "check": make(chosen["check"])}
    splits = json.load(open(os.path.join(ROOT, "claude_edit", "splits.json")))
    return {"search": make(splits["dev"]), "check": make(splits["confirm"])}


def guard_items() -> list:
    """Returns the general prompts that guard against harm outside math."""
    prompts = json.load(open(os.path.join(ROOT, "claude_edit", "requests", "036_s2_t50_general.json")))["prompts"]
    return [{"id": f"prompt_{i}", "message": m, "answer": None, "seed": i} for i, m in enumerate(prompts)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--base", default="models/base")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--split", default="splits", help="splits, or hard for AIME and MATH level 5")
    parser.add_argument("--sampling", help="JSON of the model's own sampling settings; default the post's")
    parser.add_argument("--export", help="a kept model to write as a full checkpoint, in place of running")
    args = parser.parse_args()
    if args.export:
        run = Run(args.run, args.base, 0, False)
        run.temp = os.path.join(run.folder, "checkpoints")
        print("written to", run.checkpoint(args.export))
        return
    run = Run(args.run, args.base, args.rounds, args.control, args.split,
              json.loads(args.sampling) if args.sampling else None)
    while run.state["round"] <= run.rounds and run.one_round():
        pass
    run.finish()


if __name__ == "__main__":
    main()
