"""Numerical-stability analysis of the resolution map (FAD).
Forward prediction vs inverse design requirement, over repeated grid bootstraps."""
_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys, numpy as np, json, time
from scipy.optimize import nnls
sys.path.insert(0, str(_ROOT))
exec(open(_ROOT / "analysis" / "transport.py").read().split("grids, coefs = {}")[0])
Cs=[6,10,14,18,22,26,29]; Rs=[2,3,4,5]; DELTA=0.014
labels,A,B,idx_of = build(files("predictions_v8","xception"),
                          files("predictions_v8","xception_fad"), None)
def one_fit(gseed, n_boot):
    g={(C,R):hw(labels,A,B,idx_of,C,R,n_boot,gseed*100000+C*10+R) for C in Cs for R in Rs}
    X=np.array([[1/C,1/R,1/(C*R)] for (C,R) in g]); y=np.array([v**2 for v in g.values()])
    return nnls(X,y)[0]
def fwd(co,C,R): return float(np.sqrt(max(co[0]/C+co[1]/R+co[2]/(C*R),1e-12)))
def inv(co,R,d=DELTA):
    rem=d*d-co[1]/R
    return None if rem<=0 else (co[0]+co[2]/R)/rem
def summarise(vals, lab, fmt="{:,.0f}"):
    fin=[v for v in vals if v is not None]
    frac=100*(1-len(fin)/len(vals))
    if not fin: return f"  {lab:>6s}  no finite solution in any fit"
    q1,md,q3=np.percentile(fin,[25,50,75])
    extra=f"   unresolvable in {frac:.0f}% of fits" if frac else ""
    return (f"  {lab:>6s}  median {fmt.format(md):>8s}  IQR [{fmt.format(q1)}, {fmt.format(q3)}]{extra}")

for NB, NG in ((4000, 20), (16000, 6)):
    t0=time.time()
    co=[one_fit(s, NB) for s in range(1, NG+1)]
    print(f"\n=== {NG} grid fits at {NB:,} replicates  [{time.time()-t0:.0f}s] ===", flush=True)
    print("FORWARD  predicted half-width")
    for C,R in ((29,5),(29,3),(100,10),(200,20)):
        v=[fwd(c,C,R) for c in co]
        q1,md,q3=np.percentile(v,[25,50,75])
        tag="   (observed 0.0269)" if (C,R)==(29,5) else ""
        print(f"  C={C:3d} R={R:2d}  median {md:.4f}  IQR [{q1:.4f}, {q3:.4f}]  "
              f"spread {100*(q3-q1)/md:4.1f}%{tag}")
    print("INVERSE  components needed for h <= 0.014")
    for R in (3,5,10,20,50):
        print(summarise([inv(c,R) for c in co], f"R={R}"))
    floor=[c[1]/DELTA**2 for c in co]
    q1,md,q3=np.percentile(floor,[25,50,75])
    print(f"  model-implied minimum runs for a finite solution: "
          f"median {md:.1f}  IQR [{q1:.1f}, {q3:.1f}]")
