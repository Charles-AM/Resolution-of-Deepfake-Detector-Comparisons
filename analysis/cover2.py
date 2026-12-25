"""Exploratory empirical calibration, round 2.
  (a) tail imbalance and full width distribution, per-simulation values stored
  (b) WITHOUT-replacement component sampling (clean finite-population model)
  (c) inner-replicate sensitivity
"""
_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys, glob, json, time
import numpy as np
sys.path.insert(0, str(_ROOT))
from src.crossed_boot import load_matched, auc

R0 = str(_ROOT / "results" / "predictions_v8") + "/"
a = [p for p in sorted(glob.glob(R0 + "ffpp_c40_vid_xception_seed*_test.csv")) if "fad" not in p]
b = sorted(glob.glob(R0 + "ffpp_c40_vid_xception_fad_seed*_test.csv"))
labels, A, B, groups, seeds = load_matched(a, b, aggregate=True, unit="component")
index_of = {}
for i, g in enumerate(groups):
    index_of.setdefault(g, []).append(i)
keys = list(index_of); idx_of = [np.array(index_of[k]) for k in keys]
NC, NR = len(keys), A.shape[0]
THETA = float(np.mean([auc(labels, B[s]) - auc(labels, A[s]) for s in range(NR)]))

def inner(comp_pick, run_pick, n_inner, rng):
    C, R = len(comp_pick), len(run_pick)
    vals = np.empty(n_inner); k = 0
    for _ in range(n_inner):
        cp = comp_pick[rng.integers(0, C, C)]
        idx = np.concatenate([idx_of[j] for j in cp])
        y = labels[idx]
        if y.min() == y.max():
            continue
        rp = run_pick[rng.integers(0, R, R)]
        vals[k] = np.mean([auc(y, B[s][idx]) - auc(y, A[s][idx]) for s in rp]); k += 1
    v = vals[:k]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def cell(C, R, n_sim, n_inner, replace, tag, rseed):
    t0 = time.time(); rng = np.random.default_rng(rseed)
    los, his = [], []
    for _ in range(n_sim):
        cp = (rng.integers(0, NC, C) if replace
              else rng.choice(NC, size=C, replace=False))
        rp = rng.integers(0, NR, R)
        lo, hi = inner(cp, rp, n_inner, rng)
        los.append(lo); his.append(hi)
    lo = np.array(los); hi = np.array(his)
    inside = (lo <= THETA) & (THETA <= hi)
    below = int((hi < THETA).sum())      # interval entirely BELOW theta
    above = int((lo > THETA).sum())      # interval entirely ABOVE theta
    hw = (hi - lo) / 2
    n = len(lo); p = inside.mean()
    rec = dict(tag=tag, C=C, R=R, replace=replace, n_sim=n, n_inner=n_inner,
               coverage=float(p), miss_below=below, miss_above=above,
               hw_mean=float(hw.mean()),
               hw_pct={q: float(np.percentile(hw, q)) for q in (10, 25, 50, 75, 90)})
    print(f"{tag:26s} cov {p*100:5.1f}%  misses below/above {below:>3d}/{above:<3d}  "
          f"hw med {np.median(hw):.4f} [p10 {np.percentile(hw,10):.4f}, p90 {np.percentile(hw,90):.4f}]  "
          f"[{time.time()-t0:.0f}s]", flush=True)
    return rec

out = []
print(f"theta = {THETA:+.5f}   (29 components, 5 runs)\n", flush=True)
print("-- A. bootstrap-world (components drawn WITH replacement) --", flush=True)
out.append(cell(29, 5, 500, 1000, True, "with-repl C=29 R=5", 11))
print("\n-- B. finite-population (C distinct components, all 5 runs kept) --", flush=True)
for C in (10, 15, 20):
    out.append(cell(C, 5, 500, 1000, False, f"no-repl C={C} R=5", 20 + C))
print("\n-- C. inner-replicate sensitivity at C=29 R=5, with replacement --", flush=True)
out.append(cell(29, 5, 400, 250, True, "inner=250", 31))
out.append(cell(29, 5, 150, 4000, True, "inner=4000", 32))
json.dump({"theta": THETA, "cells": out}, open("coverage2.json", "w"), indent=1)
print("\ndone", flush=True)
