import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

root = pathlib.Path(__file__).resolve().parent
runs = {1: [], 2: []}
for p in sorted(root.glob("*/log.json")):
    k = 2 if "__K2__" in p.parent.name else 1
    ev = {e["step"]: e["actor"]["normalized_score"] for e in json.loads(p.read_text())["evals"]}
    runs[k].append([ev[s] for s in (120_000, 135_000, 150_000)])

x = np.arange(3)
colors = {1: "#8C8C8C", 2: "#E63312"}
labels = {1: "K = 1 (GFP)", 2: "K = 2"}
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
W, H, NAME = (float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]) if len(sys.argv) > 3 else (3.3, 1.37, "k_baseline.png")
fig, ax = plt.subplots(figsize=(W, H))
w = 0.38
for j, k in enumerate((1, 2)):
    a = np.array(runs[k])
    m = a.mean(0)
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(0, ddof=1) / np.sqrt(len(a))
    lo = np.minimum(h, m)
    hi = np.minimum(h, 100 - m)
    ax.bar(x + (j - 0.5) * w, m, w * 0.92, color=colors[k], label=labels[k], zorder=2)
    ax.errorbar(x + (j - 0.5) * w, m, yerr=[lo, hi], fmt="none", ecolor="#3C3C3C", elinewidth=0.9, capsize=2.5, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(["120k", "135k", "150k"])
ax.set_xlabel("gradient steps")
ax.set_ylabel("success (%)")
ax.set_ylim(0, 122)
ax.set_yticks([0, 50, 100])
ax.yaxis.grid(True, color="#E6E6E6", lw=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8, borderaxespad=0.1, handlelength=1.2)
fig.tight_layout(pad=0.2)
fig.savefig(root.parent.parent / "poster" / "figures" / NAME, dpi=600)
print({k: np.array(v).mean(0).round(1).tolist() for k, v in runs.items()}, {k: len(v) for k, v in runs.items()})
