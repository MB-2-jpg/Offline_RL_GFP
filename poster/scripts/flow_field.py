import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import norm

MEANS = np.array([-0.8, 0.8])
SIG = 0.13
GREY = "#5A5A5A"
RED = "#E63312"


def velocity(t, a):
    a = np.asarray(a, float)[..., None]
    var = (1 - t) ** 2 + (t * SIG) ** 2
    cov = t * SIG ** 2 - (1 - t)
    logw = -0.5 * (a - t * MEANS) ** 2 / var
    w = np.exp(logw - logw.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    u = MEANS + cov / var * (a - t * MEANS)
    return (w * u).sum(-1)


a0 = norm.ppf(np.linspace(0.07, 0.93, 8))
steps = 200
ts = np.linspace(0, 1, steps + 1)
traj = [a0]
for t in ts[:-1]:
    traj.append(traj[-1] + velocity(t, traj[-1]) / steps)
traj = np.array(traj)

plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
W, H, NAME = (float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]) if len(sys.argv) > 3 else (3.4, 1.4, "flow_field.png")
fig, ax = plt.subplots(figsize=(W, H))
tg, ag = np.meshgrid(np.linspace(0.14, 0.86, 5), np.linspace(-1.35, 1.35, 5))
v = np.vectorize(velocity)(tg, ag)
L = 0.075
for t0, y0, vv in zip(tg.ravel(), ag.ravel(), v.ravel()):
    n = np.hypot(1.0, vv)
    ax.annotate("", xy=(t0 + L / n, y0 + L * vv / n * 2.6), xytext=(t0 - L / n, y0 - L * vv / n * 2.6),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.3, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=3)
for i in range(traj.shape[1]):
    ax.plot(ts, traj[:, i], color=RED, alpha=0.7, lw=1.0, zorder=2)
y = np.linspace(-1.9, 1.9, 300)
g0 = norm.pdf(y)
g1 = sum(norm.pdf(y, m, SIG) for m in MEANS) / 2
ax.fill_betweenx(y, 0, -0.16 * g0 / g0.max(), color="#8C8C8C", alpha=0.55, lw=0)
ax.fill_betweenx(y, 1, 1 + 0.16 * g1 / g1.max(), color=RED, alpha=0.55, lw=0)
ax.text(-0.09, 1.95, "noise, $t{=}0$", ha="center", va="bottom", fontsize=9, color="#3C3C3C")
ax.text(1.09, 1.95, "action, $t{=}1$", ha="center", va="bottom", fontsize=9, color=RED)
handles = [Line2D([], [], color=GREY, marker=r"$\rightarrow$", ms=12, lw=0),
           Line2D([], [], color=RED, lw=1.6)]
ax.legend(handles, ["velocity field $v_\\omega$", "path of one sample $a_t$"], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9, handlelength=1.4, columnspacing=1.2, borderaxespad=0)
ax.set_xlim(-0.2, 1.2)
ax.set_ylim(-1.95, 2.3)
ax.axis("off")
fig.tight_layout(pad=0.05)
out = pathlib.Path(__file__).resolve().parent.parent / "figures" / NAME
fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.02)
print(out)
