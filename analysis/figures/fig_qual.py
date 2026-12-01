"""Qualitative figure: one manipulated clip, twenty crops, ten trained models.

Within a row the twenty crops of one clip disagree.
Across rows the clip mean crosses the decision threshold.
All values read from the committed prediction CSVs.
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

REPO = "../../results/predictions_v8"   # relative to this file
FIGS = "."   # fig_qual.py needs an FF++ crop; see analysis/figures/README.md
OUT = "."
VID, MANIP = "098", "FaceSwap"
ARMS = [("Xception", "ffpp_c40_vid_xception"),
        ("Xception + FAD", "ffpp_c40_vid_xception_fad")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.linewidth": 0.7,
})
INK, WARN, COOL = "#1a1a1a", "#b3492d", "#36699c"


def series(prefix, seed):
    f = f"{prefix}_seed{seed}_test.csv" if seed == 0 \
        else f"{prefix}_seed{seed}_split0_test.csv"
    rows = [r for r in csv.DictReader(open(os.path.join(REPO, f)))
            if r["video_id"] == VID and r["manipulation"] == MANIP]
    rows.sort(key=lambda r: int(r["frame_idx"]))
    return [float(r["prob_fake"]) for r in rows]


blocks = []
for aname, pref in ARMS:
    m = np.array([series(pref, s) for s in range(5)])
    assert m.shape == (5, 20), m.shape
    blocks.append((aname, m))

fig = plt.figure(figsize=(7.0, 2.12))
gs = fig.add_gridspec(2, 3, width_ratios=[0.60, 3.00, 0.78],
                      hspace=0.46, wspace=0.07)

# ---- left: the manipulated crop under analysis --------------------------
axi = fig.add_subplot(gs[:, 0]); axi.axis("off")
sub = axi.inset_axes([0.0, 0.345, 0.60, 0.42])
sub.imshow(imread(os.path.join(FIGS, "crop_098_FaceSwap.png")))
sub.set_xticks([]); sub.set_yticks([])
for sp in sub.spines.values():
    sp.set_edgecolor(WARN); sp.set_linewidth(1.2)
# clip identity is stated in the caption; no label here, the column is narrow

im = None
for k, (aname, m) in enumerate(blocks):
    # ---- heatmap of the 20 crop scores ----------------------------------
    ax = fig.add_subplot(gs[k, 1])
    im = ax.imshow(m, aspect="auto", cmap="RdYlBu_r", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_title(aname, fontsize=7.6, fontweight="bold", loc="left", pad=3)
    ax.set_yticks(range(5))
    ax.set_yticklabels([f"seed {s}" for s in range(5)], fontsize=6.4)
    ax.tick_params(length=2, width=0.6)
    for sp in ax.spines.values(): sp.set_linewidth(0.6)
    if k == 1:
        ax.set_xticks(np.arange(0, 20, 2))
        ax.set_xticklabels([str(i) for i in range(0, 20, 2)], fontsize=6.2)
        ax.set_xlabel("crop index within the clip", fontsize=7.3, labelpad=2)
    else:
        ax.set_xticks([])

    # ---- right: clip mean as a dot against the 0.5 threshold ------------
    axr = fig.add_subplot(gs[k, 2])
    means = m.mean(axis=1)
    ys = np.arange(5)
    for y, mu in zip(ys, means):
        axr.plot([0.0, 1.0], [y, y], color="#dcdcdc", lw=0.6, zorder=1)
        axr.plot([mu], [y], "o", ms=4.6, zorder=4, mec="white", mew=0.6,
                 color=WARN if mu > 0.5 else COOL)
        axr.text(1.06, y, f"{mu:.2f}", fontsize=6.0, va="center",
                 color=WARN if mu > 0.5 else COOL)
    axr.axvline(0.5, color=INK, lw=0.9, ls=(0, (2.2, 1.8)), zorder=3)
    axr.set_xlim(-0.03, 1.33); axr.set_ylim(4.6, -0.6)
    axr.set_yticks([])
    if k == 0:
        axr.set_title("clip mean p(fake)", fontsize=7.0, loc="left", pad=3)
    if k == 1:
        axr.set_xticks([0, 0.5, 1.0])
        axr.set_xticklabels(["0", "0.5", "1"], fontsize=6.2)
    else:
        axr.set_xticks([])
    for sp in ("top", "right", "left"): axr.spines[sp].set_visible(False)
    axr.tick_params(axis="y", length=0); axr.tick_params(length=2, width=0.6)
    axr.spines["bottom"].set_linewidth(0.6)

cb = fig.colorbar(im, ax=fig.axes[1:], pad=0.012, fraction=0.030, aspect=22)
cb.set_label("p(fake) for one crop", fontsize=6.6)
cb.ax.tick_params(labelsize=5.8, width=0.5)
cb.outline.set_linewidth(0.5)

for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_qual.{ext}", dpi=300, bbox_inches="tight",
                facecolor="white")
print("wrote fig_qual")
for aname, m in blocks:
    mu = m.mean(axis=1)
    print(f"  {aname:15s} means {np.round(mu,3)}  -> "
          f"{sum(v<=0.5 for v in mu)}/5 called real")
print(f"  widest within-clip span: {min(b[1].min() for b in blocks):.2f} "
      f"to {max(b[1].max() for b in blocks):.2f}")
