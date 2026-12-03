import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GREY = "#8C8C8C"
LGREY = "#C8C8C8"
DARK = "#3C3C3C"
RED = "#E63312"
EDGES = np.array([0, 227, 511, 794, 1077, 1588, 2072]) / 2072
W, H, FS = (float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (9.5, 1.5, 10)

plt.rcParams.update({"font.size": FS, "font.family": "sans-serif", "mathtext.fontset": "dejavusans"})
fig = plt.figure(figsize=(W, H))


def q(a):
    return 0.35 * np.exp(-((a + 0.5) / 0.35) ** 2) + 1.0 * np.exp(-((a - 0.55) / 0.25) ** 2)


xs = np.linspace(-1, 1, 200)
DATA = np.array([-0.8, -0.65, -0.55, -0.45, -0.35, -0.2, 0.05, 0.45, 0.6, 0.7])
PLOT = (0.40, 0.56)
TEXT_Y = 0.17


def panel(i):
    x0, x1 = EDGES[i], EDGES[i + 1]
    pad = 0.012
    return x0 + pad, x1 - pad


def curve_axes(i, frac=0.62):
    a, b = panel(i)
    c = (a + b) / 2
    w = min(b - a, frac * (b - a) if b - a > 0.2 else b - a)
    ax = fig.add_axes([c - w / 2, PLOT[0], w, PLOT[1]])
    ax.plot(xs, q(xs), color=LGREY, lw=1.6, zorder=1)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.08, 1.25)
    ax.axis("off")
    ax.text(-1.05, 1.12, "$Q(s,a)$", fontsize=FS * 0.8, color=GREY, va="center")
    return ax


def caption(i, s, y=TEXT_Y, size=1.0, color=DARK):
    a, b = panel(i)
    fig.text((a + b) / 2, y, s, ha="center", va="center", fontsize=FS * size, color=color, linespacing=1.25)


a, b = panel(0)
ax = fig.add_axes([a, PLOT[0], b - a, PLOT[1]])
vals = np.array([1, 2, 10])
ax.bar(np.arange(3), vals, 0.6, color=GREY, zorder=2)
ax.hlines(vals.mean(), -0.4, 2.4, color=DARK, ls="--", lw=1.0, zorder=3)
ax.hlines(8.45, -0.4, 2.4, color=RED, lw=1.8, zorder=3)
ax.text(-0.5, vals.mean(), "mean", fontsize=FS * 0.75, va="center", ha="right", color=DARK)
ax.text(-0.5, 8.45, "$V$", fontsize=FS * 0.9, va="center", ha="right", color=RED)
ax.set_xlim(-2.2, 2.4)
ax.set_ylim(0, 11)
ax.axis("off")
caption(0, "$\\tau{=}0.9$:\n$V(s)\\to$ best")

ax = curve_axes(1, 0.8)
samples = np.array([-0.7, -0.5, -0.3, 0.1, 0.42, 0.62])
ax.scatter(samples, q(samples), s=22, color=GREY, zorder=2)
best = samples[np.argmax(q(samples))]
ax.scatter([best], [q(best)], s=140, marker="*", color=RED, zorder=3)
caption(1, "draw $N$ actions,\nkeep best $Q$")

caption(2, "raise $Q(s,a_\\theta)$\n\nkeep $a_\\theta\\approx a_{\\mathrm{data}}$", y=0.55, size=1.05)

ax = curve_axes(3, 0.8)
qd = q(DATA)
wts = np.exp(4 * (qd - qd.mean()))
ax.scatter(DATA, qd, s=10 + 160 * wts / wts.max(), color=RED, alpha=0.85, zorder=2)
caption(3, "weight\n$e^{\\beta(Q-\\bar Q)}$")

caption(4, "flow: copy $\\mathbf{all}$ data\n\nactor: raise $Q$,\nkeep $a_\\theta\\approx a_{\\mathrm{flow}}$", y=0.5, size=1.05)

ax = curve_axes(5, 0.62)
qa = 0.55
good = q(DATA) > qa
ax.axhline(qa, color=DARK, ls="--", lw=1.0, zorder=1)
ax.text(1.08, qa, "$Q(s,a_\\theta)$", fontsize=FS * 0.8, va="center", color=DARK)
ax.scatter(DATA[good], q(DATA[good]), s=40, color=RED, zorder=3)
ax.scatter(DATA[~good], q(DATA[~good]), s=40, facecolor="white", edgecolor=LGREY, lw=1.2, zorder=3)
ax.text(0.95, 1.05, "$g{\\approx}1$", fontsize=FS * 0.85, color=RED, ha="left")
ax.text(-0.55, -0.2, "$g{\\approx}0$", fontsize=FS * 0.85, color=GREY, ha="center")
ax.set_ylim(-0.32, 1.25)
caption(5, "copy what beats $a_\\theta$:\n$g=\\sigma(\\frac{1}{\\eta}[Q(s,a)-Q(s,a_\\theta)])$")

for e in EDGES[1:-1]:
    fig.add_artist(plt.Line2D([e, e], [0.04, 0.96], color=LGREY, lw=1.0, ls=(0, (4, 3))))

out = pathlib.Path(__file__).resolve().parent.parent / "figures" / "fig5_strip.png"
fig.savefig(out, dpi=600)
print(out)
