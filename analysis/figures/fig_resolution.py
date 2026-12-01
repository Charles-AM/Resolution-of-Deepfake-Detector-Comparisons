"""Resolution map: predicted interval half width over components and runs.

Coefficients are the NNLS fit to the FAD pilot grid (transport refit):
    h^2(C,R) = a/C + b/R + c/(C R)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = "."
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.linewidth": 0.7,
})
INK, WARN = "#1a1a1a", "#b3492d"

a, b, c = 0.005606, 0.000611, 0.055483       # FAD surface, NNLS
delta = 0.014                                 # target half width
floor = b / delta ** 2                        # 3.12 runs, fitted boundary
C_MEAS, R_MEAS = 29, 5                        # the design we actually ran

C = np.linspace(4, 200, 460)
R = np.linspace(1.4, 20, 420)
CC, RR = np.meshgrid(C, R)
H = np.sqrt(a / CC + b / RR + c / (CC * RR))

fig, ax = plt.subplots(figsize=(3.4, 2.75))
levels = [0.010, 0.014, 0.018, 0.022, 0.026, 0.032, 0.040, 0.055]
cf = ax.contourf(CC, RR, H, levels=levels, cmap="Blues", alpha=0.60,
                 extend="both")
cs = ax.contour(CC, RR, H, levels=levels, colors="#555555", linewidths=0.4)
ax.clabel(cs, fmt="%.3f", fontsize=5.3, inline=True, inline_spacing=4)

# target precision contour
ax.contour(CC, RR, H, levels=[delta], colors=[WARN], linewidths=1.6)
ax.text(133, 16.4, "target $h=0.014$", fontsize=6.5, color=WARN, rotation=-20)

# region with no finite solution at this target
ax.axhspan(1.4, floor, facecolor="none", hatch="///", edgecolor=WARN,
           linewidth=0.0, alpha=0.45, zorder=2)
ax.axhline(floor, color=WARN, lw=0.9, ls=(0, (2.2, 1.6)), zorder=3)

# above ten runs the inverse map is stable across repeated fits
ax.axhline(10, color=INK, lw=0.8, ls=(0, (1.2, 1.6)), zorder=3)
ax.text(197, 10.4, "inverse planning reliable above here", fontsize=5.9,
        color=INK, ha="right", va="bottom", zorder=6)

# the measured design envelope, drawn clear of the axis limits
ax.add_patch(Rectangle((4, 1.4), C_MEAS - 4, R_MEAS - 1.4,
                       facecolor="none", edgecolor=INK, linewidth=1.3,
                       linestyle=(0, (3.2, 2.0)), zorder=5))
ax.text(6.0, 3.55, "measured", fontsize=6.2, color=INK, va="bottom",
        ha="left", zorder=9,
        bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none", alpha=0.95))
ax.plot(C_MEAS, R_MEAS, "o", color="white", ms=8.5, mec=INK, mew=1.6, zorder=8)
ax.annotate("our design: 29 components, 5 runs\n"
            "observed $h=0.0269$, fitted 0.0264",
            xy=(30.5, 5.4), xytext=(56, 13.2), fontsize=6.4, color=INK,
            linespacing=1.4, zorder=9,
            bbox=dict(boxstyle="round,pad=0.34", fc="white", ec="#9a9a9a",
                      lw=0.6),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8,
                            mutation_scale=8,
                            connectionstyle="arc3,rad=0.22"))

ax.text(193, 1.72, "no finite solution for $h=0.014$", fontsize=5.9,
        color=WARN, ha="right", va="bottom", zorder=9,
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="none", alpha=1.0))

ax.set_xlabel("independent test components", fontsize=7.5)
ax.set_ylabel("training runs per arm", fontsize=7.5)
ax.set_xlim(4, 200); ax.set_ylim(1.4, 20)
ax.tick_params(length=2.4, width=0.6, labelsize=7)

cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.048, aspect=18)
cb.set_label("predicted 95 % interval half width\n(smaller is more precise)",
             fontsize=6.4, linespacing=1.3)
cb.ax.tick_params(labelsize=5.7, width=0.5)
cb.outline.set_linewidth(0.5)

ax.text(4, 20.6, "dashed box: the design we measured.  outside it: extrapolation.",
        fontsize=6.2, color="#4a4a4a")

for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_resolution.{ext}", dpi=300, bbox_inches="tight",
                facecolor="white")
print("wrote fig_resolution")
h = (a / C_MEAS + b / R_MEAS + c / (C_MEAS * R_MEAS)) ** 0.5
print(f"  fitted h at ({C_MEAS},{R_MEAS}) = {h:.4f}   observed 0.0269")
print(f"  fitted boundary b/delta^2     = {floor:.2f} runs")
