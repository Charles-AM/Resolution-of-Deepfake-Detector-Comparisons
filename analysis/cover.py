"""A1 coverage simulation: does the crossed percentile bootstrap achieve 95%
coverage at 29 components and 5 runs?

DGP (stated, not assumed-away): the observed 29 components x 5 runs are treated
as the population; theta is the full-data crossed point estimate. A simulated
study draws C components and R runs with replacement from that population; the
crossed bootstrap is then run WITHIN the study and we ask whether its 95%
interval contains theta.
"""
_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys, glob, time, json
import numpy as np
sys.path.insert(0, str(_ROOT))
from src.crossed_boot import load_matched, auc

R0 = str(_ROOT / "results" / "predictions_v8") + "/"
a = [p for p in sorted(glob.glob(R0 + "ffpp_c40_vid_xception_seed*_test.csv")) if "fad" not in p]
b = sorted(glob.glob(R0 + "ffpp_c40_vid_xception_fad_seed*_test.csv"))
labels, A, B, groups, seeds = load_matched(a, b, aggregate=True, unit="component")
index_of = {}
for i, g in enumerate(groups):
    index_of.setdefault(g, []).append(np.int64(i))
keys = list(index_of); idx_of = [np.array(index_of[k]) for k in keys]
NC, NR = len(keys), A.shape[0]
all_idx = np.arange(len(labels))
THETA = float(np.mean([auc(labels, B[s]) - auc(labels, A[s]) for s in range(NR)]))
print(f"population: {NC} components, {NR} runs,  theta = {THETA:+.5f}")

def study_interval(comp_pick, run_pick, n_inner, rng):
    """crossed bootstrap WITHIN a simulated study"""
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
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


CELLS = [(29, 5), (29, 3), (20, 5), (10, 5)]
N_SIM, N_INNER = 500, 1000
out = {}
for C, R in CELLS:
    t0 = time.time(); rng = np.random.default_rng(1000 + C * 10 + R)
    cov = 0; pts = []; hws = []
    for _ in range(N_SIM):
        comp_pick = rng.integers(0, NC, C)
        run_pick = rng.integers(0, NR, R)
        idx = np.concatenate([idx_of[j] for j in comp_pick])
        y = labels[idx]
        if y.min() == y.max():
            continue
        pts.append(np.mean([auc(y, B[s][idx]) - auc(y, A[s][idx]) for s in run_pick]))
        lo, hi = study_interval(comp_pick, run_pick, N_INNER, rng)
        hws.append((hi - lo) / 2)
        cov += (lo <= THETA <= hi)
    n = len(hws); p = cov / n
    se = (p * (1 - p) / n) ** 0.5
    out[f"C{C}_R{R}"] = dict(coverage=p, se=se, n=n, bias=float(np.mean(pts) - THETA),
                             mean_halfwidth=float(np.mean(hws)))
    print(f"C={C:>2d} R={R}:  coverage {p*100:5.1f}%  +/-{se*100:.1f}   "
          f"bias {np.mean(pts)-THETA:+.5f}   mean hw {np.mean(hws):.4f}   "
          f"[{time.time()-t0:.0f}s]", flush=True)
json.dump({"theta": THETA, "n_sim": N_SIM, "n_inner": N_INNER, "cells": out},
          open("coverage.json", "w"), indent=1)
print("done")
