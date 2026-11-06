"""Prints statistics of the top layer from a teacher-forced read.

It asks whether there is a steady input to build an always-on neuron from, which neurons the
model barely uses, and how big the final residual stream is.

    python3 claude_edit/kernel_stats.py <read folder>
"""
import json, sys
import numpy as np
from neurons import load

folder = sys.argv[1]
x = np.load(f"{folder}/x23.npy", mmap_mode="r")
m = np.load(f"{folder}/m23.npy", mmap_mode="r")
f = np.load(f"{folder}/f.npy", mmap_mode="r")
track = np.load(f"{folder}/track_lp.npy", mmap_mode="r")
print("shapes", x.shape, m.shape, f.shape, track.shape)
rows = np.linspace(0, x.shape[0] - 1, 60000).astype(int)
X = np.asarray(x[rows], dtype=np.float32)
mean = X.mean(0)
print("x norm mean %.2f, mean-vector norm %.2f" % (np.linalg.norm(X, axis=1).mean(), np.linalg.norm(mean)))
proj = X @ (mean / np.linalg.norm(mean))
print("projection on mean: mean %.2f std %.2f min %.2f p1 %.2f p99 %.2f max %.2f"
      % (proj.mean(), proj.std(), proj.min(), np.percentile(proj, 1), np.percentile(proj, 99), proj.max()))
top = np.argsort(-np.abs(mean))[:8]
print("largest mean dims", [(int(i), round(float(mean[i]), 2), round(float(X[:, i].std()), 2)) for i in top])
F = np.asarray(f[rows], dtype=np.float32)
rms = np.sqrt((F ** 2).mean(1))
print("final rms: mean %.2f std %.2f p1 %.2f p50 %.2f p99 %.2f"
      % (rms.mean(), rms.std(), np.percentile(rms, 1), np.percentile(rms, 50), np.percentile(rms, 99)))
M = np.asarray(m[rows], dtype=np.float32)
down = load("model.language_model.layers.23.mlp.down_proj.weight")
col = np.linalg.norm(down, axis=0)
use = np.abs(M).mean(0) * col
order = np.argsort(use)
print("least-used neurons", [(int(i), float(f"{use[i]:.2e}")) for i in order[:8]], "median use %.3e" % np.median(use))
print("steadiest active neurons",
      [(int(i), round(float(M[:, i].mean()), 3), round(float(M[:, i].std()), 3))
       for i in np.argsort(M.std(0) / (np.abs(M.mean(0)) + 1e-3))[:6]])
T = np.asarray(track[rows], dtype=np.float32)
names = ["Wait", " Wait", "</think>"]
for k, name in enumerate(names):
    v = T[:, k]
    print(name, "logprob p50 %.1f p90 %.1f p99 %.1f p99.9 %.1f max %.1f"
          % (np.median(v), np.percentile(v, 90), np.percentile(v, 99), np.percentile(v, 99.9), v.max()))
