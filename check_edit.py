"""Rebuilds Astra's edit from its released diff and checks it against the released model, tensor for tensor.

    python3 check_edit.py
"""
import glob, hashlib, subprocess, sys
from safetensors import safe_open

base = glob.glob("models/base/*.safetensors")[0]
edited = glob.glob("models/edited/*.safetensors")[0]
subprocess.run([sys.executable, "upstream/apply_edit.py", base, "upstream/edit_p50c", "data/rebuilt.safetensors"],
               check=True)
differ = changed = 0
with safe_open(base, "pt") as b, safe_open(edited, "pt") as e, safe_open("data/rebuilt.safetensors", "pt") as r:
    names = sorted(set(b.keys()) & set(e.keys()))
    print("tensors in base", len(list(b.keys())), "in edited", len(list(e.keys())))
    for name in names:
        x, y, z = b.get_tensor(name), e.get_tensor(name), r.get_tensor(name)
        if not (y == z).all():
            differ += 1
            print("rebuilt differs from released:", name)
        if not (x == y).all():
            changed += int((x != y).sum())
            print("edited:", name, int((x != y).sum()), "entries")
print("tensors where rebuilt differs from released:", differ, "| entries changed from base:", changed)
