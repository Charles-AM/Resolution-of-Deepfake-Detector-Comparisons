"""Transportability + cross-execution repeatability of the resolution-surface form.
Fits h^2 = a/C + b/R + c/(C*R) separately per comparison; cross-predicts."""
_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys, glob, json, time, itertools
import numpy as np
sys.path.insert(0, str(_ROOT))
from src.crossed_boot import load_matched, auc
RES = str(_ROOT / "results") + "/"

def files(d, arm):
    out = []
    for s in range(5):
        suf = "_test.csv" if s == 0 else "_split0_test.csv"
        out.append(f"{RES}{d}/ffpp_c40_vid_{arm}_seed{s}{suf}")
    return out

SETUPS = {
 "FAD":       (files("predictions_v8", "xception"),  files("predictions_v8", "xception_fad"), None),
 "NPR-c1":    (files("predictions_npr", "xception"), files("predictions_npr", "xception_npr"), None),
 "NPR-c2":    (files("predictions_npr2","xception"), files("predictions_npr2","xception_npr"), None),
 "NPR-c1 s1-4":(files("predictions_npr","xception"), files("predictions_npr","xception_npr"), [1,2,3,4]),
 "NPR-c2 s1-4":(files("predictions_npr2","xception"),files("predictions_npr2","xception_npr"), [1,2,3,4]),
}
Cs = [6, 10, 14, 18, 22, 26, 29]

def build(a_paths, b_paths, subset):
    labels, A, B, groups, seeds = load_matched(a_paths, b_paths, aggregate=True, unit="component")
    if subset is not None:
        A, B = A[subset], B[subset]
    io = {}
    for i, g in enumerate(groups): io.setdefault(g, []).append(i)
    return labels, A, B, [np.array(v) for v in io.values()]

def hw(labels, A, B, idx_of, C, R, n_boot, rng_seed, run_pool=None):
    rng = np.random.default_rng(rng_seed); NC = len(idx_of)
    pool = np.arange(A.shape[0]) if run_pool is None else np.array(run_pool)
    v = np.empty(n_boot); k = 0
    for _ in range(n_boot):
        idx = np.concatenate([idx_of[j] for j in rng.integers(0, NC, C)])
        y = labels[idx]
        if y.min() == y.max(): continue
        rp = pool[rng.integers(0, len(pool), R)]
        v[k] = np.mean([auc(y, B[s][idx]) - auc(y, A[s][idx]) for s in rp]); k += 1
    v = v[:k]
    return (np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2

def fit(grid):
    X = np.array([[1/C, 1/R, 1/(C*R)] for (C, R) in grid])
    y = np.array([h**2 for h in grid.values()])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    errs = []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        c, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        errs.append(abs(np.sqrt(max(X[i] @ c, 1e-12)) - np.sqrt(y[i])) / np.sqrt(y[i]))
    return coef, float(np.median(errs)), float(np.max(errs))

grids, coefs = {}, {}
for name, (ap, bp, sub) in SETUPS.items():
    t0 = time.time()
    labels, A, B, idx_of = build(ap, bp, sub)
    Rs = [2, 3, 4] if sub is not None else [2, 3, 4, 5]
    g = {(C, R): hw(labels, A, B, idx_of, C, R, 4000, 7000 + C*10 + R) for C in Cs for R in Rs}
    grids[name] = g
    co, med, mx = fit(g); coefs[name] = co
    print(f"{name:13s} a={co[0]:.6f} b={co[1]:.6f} c={co[2]:.6f}   "
          f"LOO med {med*100:4.1f}% max {mx*100:4.1f}%   [{time.time()-t0:.0f}s]", flush=True)

def xpred(src, dst):
    co = coefs[src]; e = []
    for (C, R), obs in grids[dst].items():
        p = np.sqrt(max(co[0]/C + co[1]/R + co[2]/(C*R), 1e-12))
        e.append(abs(p - obs) / obs)
    return float(np.median(e)) * 100, float(np.max(e)) * 100

print("\ncross-prediction (coefficients from SRC applied to DST grid)", flush=True)
for src, dst in [("NPR-c1","NPR-c2"), ("NPR-c2","NPR-c1"), ("FAD","NPR-c1"),
                 ("FAD","NPR-c2"), ("NPR-c1","FAD")]:
    m, M = xpred(src, dst)
    print(f"  {src:9s} -> {dst:9s}  median {m:5.1f}%  max {M:5.1f}%", flush=True)

print("\ncollapsed-run stratification: half-width by whether seed 0 is in the run subset", flush=True)
for name in ("NPR-c1", "NPR-c2"):
    ap, bp, _ = SETUPS[name]
    labels, A, B, idx_of = build(ap, bp, None)
    for R in (2, 3, 4):
        wi, wo = [], []
        for sub in itertools.combinations(range(5), R):
            h = hw(labels, A, B, idx_of, 29, R, 1500, 9000 + R, run_pool=list(sub))
            (wi if 0 in sub else wo).append(h)
        print(f"  {name} R={R}: with seed0 n={len(wi)} median {np.median(wi):.4f} | "
              f"without n={len(wo)} median {np.median(wo):.4f}", flush=True)
json.dump({"coefs": {k: v.tolist() for k, v in coefs.items()}}, open("transport.json","w"), indent=1)
print("\ndone", flush=True)
