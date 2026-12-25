"""Resolution surface: predicted crossed half-width as a function of
C (test components) and R (training runs), fitted and validated on V8."""
_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys, glob, json
import numpy as np
sys.path.insert(0, str(_ROOT))
from src.crossed_boot import load_matched, auc

R0 = str(_ROOT / "results" / "predictions_v8") + "/"
a = [p for p in sorted(glob.glob(R0 + "ffpp_c40_vid_xception_seed*_test.csv")) if "fad" not in p]
b = sorted(glob.glob(R0 + "ffpp_c40_vid_xception_fad_seed*_test.csv"))
labels, A, B, groups, seeds = load_matched(a, b, aggregate=True, unit="component")
assert len(labels) == 150 and len(set(groups)) == 29 and len(seeds) == 5

index_of = {}
for i, g in enumerate(groups):
    index_of.setdefault(g, []).append(i)
keys = list(index_of)
NC, NR = len(keys), A.shape[0]

def halfwidth(C, R, n_boot=4000, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    vals = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.integers(0, NC, C)
        idx = np.concatenate([index_of[keys[j]] for j in pick])
        y = labels[idx]
        if y.min() == y.max():
            vals[t] = np.nan; continue
        rs = rng.integers(0, NR, R)
        vals[t] = np.mean([auc(y, B[s][idx]) - auc(y, A[s][idx]) for s in rs])
    v = vals[~np.isnan(vals)]
    return (np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2

Cs = [6, 10, 14, 18, 22, 26, 29]
Rs = [2, 3, 4, 5]
grid = {}
print("empirical crossed half-widths")
print("  C \\ R " + "".join(f"{r:>9d}" for r in Rs))
for C in Cs:
    row = []
    for R in Rs:
        h = halfwidth(C, R, 4000, 100 + C * 10 + R)
        grid[(C, R)] = h; row.append(h)
    print(f"  {C:>4d}  " + "".join(f"{v:9.4f}" for v in row))

X = np.array([[1/C, 1/R, 1/(C*R)] for (C, R) in grid])
y = np.array([h**2 for h in grid.values()])
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"\nfit  h^2 = {coef[0]:.6f}/C + {coef[1]:.6f}/R + {coef[2]:.6f}/(C*R)")

errs = []
for i, cell in enumerate(grid):
    m = np.ones(len(y), bool); m[i] = False
    c, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    pred = np.sqrt(max(X[i] @ c, 1e-12))
    errs.append(abs(pred - np.sqrt(y[i])) / np.sqrt(y[i]))
errs = np.array(errs)
print(f"leave-one-out validation: median abs error {np.median(errs)*100:.1f}%  "
      f"max {errs.max()*100:.1f}%  (n={len(errs)} cells)")

def predict(C, R): return float(np.sqrt(coef[0]/C + coef[1]/R + coef[2]/(C*R)))
print(f"\ncheck at the published design C=29 R=5: predicted {predict(29,5):.4f}  observed 0.0269")
json.dump({"coef": coef.tolist(), "grid": {f"{c}_{r}": v for (c, r), v in grid.items()},
           "loo_median_pct": float(np.median(errs)*100)}, open("surface.json", "w"), indent=1)
