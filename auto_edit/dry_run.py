"""Runs the loop's logic with a pretend model and no GPU, to catch mistakes before they cost a queue slot.

Stored answers stand in for generation and random arrays for what the model would report, so it says nothing
about results.

    python3 auto_edit/dry_run.py
"""
import importlib.util, json, os, shutil, sys, tempfile, types
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
spec = importlib.util.spec_from_file_location("mathqa", os.path.join(root, "upstream", "mathqa.py"))
fake = types.ModuleType("weightenv")
lmo = types.ModuleType("weightenv.lmo")
tasks = types.ModuleType("weightenv.lmo.tasks")
try:
    mathqa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mathqa)
except (ImportError, OSError):  # the grader's own imports are missing on a machine without the eval packages
    mathqa = types.SimpleNamespace(build_prompt=lambda p: p + "\nPlease reason step by step.")
tasks.mathqa = mathqa
sys.modules.update({"weightenv": fake, "weightenv.lmo": lmo, "weightenv.lmo.tasks": tasks})


class FakeTokenizer:
    """Enough of a tokenizer for the logic: the real vocabulary, and whitespace splitting for counting."""
    eos_token_id = 248046

    def __init__(self):
        data = json.load(open(os.path.join(root, "models", "base", "tokenizer.json")))
        self.vocab = dict(data["model"]["vocab"])
        self.added = {t["content"]: t["id"] for t in data["added_tokens"]}
        self.vocab.update(self.added)

    def get_vocab(self):
        return self.vocab

    def get_added_vocab(self):
        return self.added

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def apply_chat_template(self, chat, **_):
        return "<|im_start|>user\n" + chat[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[abs(hash(w)) % 200000 for w in text.split()])


class FakeTensor:
    def __init__(self, a):
        self.a = a

    def float(self):
        return self

    def numpy(self):
        return self.a


class FakeOpen:
    def __init__(self, path, framework):
        sys.path.insert(0, os.path.join(root, "claude_edit"))
        import neurons
        self.w = neurons

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def keys(self) -> list:
        return [k for k in self.w.header()[0] if k != "__metadata__"]

    def get_tensor(self, name):
        return FakeTensor(self.w.load(name))


sys.modules["transformers"] = types.SimpleNamespace(
    AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _p: FakeTokenizer()))
sys.modules["safetensors"] = types.SimpleNamespace(safe_open=FakeOpen)
sys.path.insert(0, here)
import loop as L

passes = os.path.join(root, "claude_edit", "passes")
run_name = "dry"
shutil.rmtree(os.path.join(here, "runs", run_name), ignore_errors=True)


class Pretend(L.Run):
    def engine(self, action, request) -> None:
        """Stands in for one engine call: copies a stored pass for generate, or saves random reads."""
        self.state["passes"] += 1
        layers, d, m = self.layer_count(), 1024, 3584
        rng = np.random.default_rng(self.state["passes"])
        if action == "generate":
            source = "029_astra_general/edited.jsonl" if request["n"] == 2 else "006_astra_dev/edited.jsonl"
            shutil.copy(os.path.join(passes, source), request["out"])
        elif action == "read":
            print("read texts", len(request["texts"]),
                  "parts", sorted({k for t in request["texts"] for k in t["parts"]}))
            saved = {"rms": np.array(0.31), "use": rng.random(m)}
            for name in ("repeating", "working", "early", "after", "general"):
                saved[f"h_{name}"] = rng.normal(size=(layers, d))
                saved[f"a_{name}"] = rng.random((layers, m))
                saved[f"x_{name}"] = (rng.normal(size=(600, d)) * 0.1
                                      + 1).astype(np.float16) + (0.3 if name == "repeating" else 0)
                saved[f"t_{name}"] = rng.integers(0, 30, 600)
            np.savez(request["out"], **saved)

    def checkpoint(self, model):
        return self.base


run = Pretend(run_name, "models/base", 2, True)
while run.state["round"] <= run.rounds and run.one_round():
    pass
run.finish()
print(open(os.path.join(run.folder, "journal.jsonl")).read()[-1500:])
