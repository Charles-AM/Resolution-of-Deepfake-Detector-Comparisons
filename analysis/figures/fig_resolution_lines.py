"""Alternative resolution figure: precision against test size, one curve per run count.

Same fitted surface as the contour version, read along slices of R. The point
the contour map makes only through a hatched band -- that below a few runs the
target is unreachable no matter how much test data you add -- is here just a
curve that flattens above the target line and never crosses it.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "."
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.7})
INK, WARN = "#1a1a1a", "#b3492d"

a, b, c = 0.005606, 0.000611, 0.055483
delta = 0.014
C = np.linspace(8, 200, 600)

fig, ax = plt.subplots(figsize=(3.4, 2.34))

# the curves converge at the right, so the labels are spread out and tied
# back to their curve with a short leader
shades = {3: "#c6d9ec", 5: "#a2c3e0", 10: "#6f9ec9", 20: "#44749d",
          50: "#1d3a52"}
label_y = {3: 0.0196, 5: 0.0150, 10: 0.0108, 20: 0.0070, 50: 0.0030}
for R, col in shades.items():
    h = np.sqrt(a / C + b / R + c / (C * R))
    ax.plot(C, h, color=col, lw=1.5, zorder=3)
    ax.plot([200, 206], [h[-1], label_y[R]], color=col, lw=0.5,
            clip_on=False, zorder=6)
    ax.text(208, label_y[R], f"{R} runs", fontsize=6.4, color=col,
            va="center", ha="left", clip_on=False, zorder=6)

# the target precision
ax.axhline(delta, color=WARN, lw=1.4, ls=(0, (3.0, 2.0)), zorder=4)
# key for the target line, in the empty space below the curves
ax.plot([70, 88], [0.0035, 0.0035], color=WARN, lw=1.4, ls=(0, (3.0, 2.0)),
        solid_capstyle="butt", zorder=7)
ax.text(92, 0.0035, "target half width $h=0.014$", fontsize=6.8, color=WARN,
        va="center", ha="left", zorder=7,
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="none"))

# our completed design
ax.plot(29, 0.0269, "o", ms=7, color="white", mec=INK, mew=1.5, zorder=8)
ax.annotate("our design\n29 components, 5 runs\n$h=0.0269$",
            xy=(31, 0.0269), xytext=(62, 0.0405), fontsize=6.6, color=INK,
            linespacing=1.35, zorder=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9a9a9a",
                      lw=0.6),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8,
                            mutation_scale=8,
                            connectionstyle="arc3,rad=-0.25"))

# why three runs is impossible: the curve flattens above the target
ax.annotate("at three runs, more test components\nare not enough to reach the target",
            xy=(170, np.sqrt(a / 170 + b / 3 + c / (170 * 3))),
            xytext=(86, 0.0298), fontsize=5.9, color=WARN, linespacing=1.3,
            zorder=9,
            arrowprops=dict(arrowstyle="-|>", color=WARN, lw=0.7,
                            mutation_scale=7,
                            connectionstyle="arc3,rad=0.2"))

ax.set_xlabel("test components", fontsize=7.6)
ax.set_ylabel("95 % interval half width (AUC)\nlower = more precise",
              fontsize=7.6, linespacing=1.5)
ax.set_xlim(8, 200); ax.set_ylim(0, 0.056)
ax.set_yticks([0, 0.014, 0.02, 0.03, 0.04, 0.05])
ax.set_yticklabels(["0", "0.014", "0.02", "0.03", "0.04", "0.05"])
ax.tick_params(length=2.4, width=0.6, labelsize=7)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.grid(axis="y", color="#e8e8e8", lw=0.5, zorder=0)

for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_resolution_lines.{ext}", dpi=300,
                bbox_inches="tight", facecolor="white")
print("wrote fig_resolution_lines")
for R in (3, 5, 10, 20, 50):
    floor = np.sqrt(b / R)
    rem = delta**2 - b / R
    need = (a + c / R) / rem if rem > 0 else None
    print("  R=%2d  floor h=%.4f  %s" % (
        R, floor,
        "never reaches 0.014" if need is None else "reaches 0.014 at C=%.0f" % need))
