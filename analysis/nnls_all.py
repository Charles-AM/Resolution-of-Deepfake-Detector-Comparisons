_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys, numpy as np, json
from scipy.optimize import nnls
sys.path.insert(0, str(_ROOT))
exec(open(_ROOT / "analysis" / "transport.py").read().split("grids, coefs = {}")[0])
Cs=[6,10,14,18,22,26,29]
SET={"FAD":("predictions_v8","xception_fad",None,[2,3,4,5]),
     "NPR-c1":("predictions_npr","xception_npr",None,[2,3,4,5]),
     "NPR-c2":("predictions_npr2","xception_npr",None,[2,3,4,5]),
     "NPR-c1 s1-4":("predictions_npr","xception_npr",[1,2,3,4],[2,3,4]),
     "NPR-c2 s1-4":("predictions_npr2","xception_npr",[1,2,3,4],[2,3,4])}
un=lambda X,y: np.linalg.lstsq(X,y,rcond=None)[0]
nn=lambda X,y: nnls(X,y)[0]
def loo(X,y,solver):
    e=[]
    for i in range(len(y)):
        m=np.ones(len(y),bool); m[i]=False
        c=solver(X[m],y[m]); e.append(abs(np.sqrt(max(X[i]@c,1e-12))-np.sqrt(y[i]))/np.sqrt(y[i]))
    return np.median(e)*100, np.max(e)*100
G,CU,CN={},{},{}
print("CHECK 1 - interpolation error under non-negativity")
for name,(d,arm,sub,Rs) in SET.items():
    labels,A,B,idx_of=build(files(d,"xception"),files(d,arm),sub)
    g={(C,R):hw(labels,A,B,idx_of,C,R,4000,7000+C*10+R) for C in Cs for R in Rs}
    X=np.array([[1/C,1/R,1/(C*R)] for (C,R) in g]); y=np.array([v**2 for v in g.values()])
    G[name]=g; CU[name]=un(X,y); CN[name]=nn(X,y)
    mu,xu=loo(X,y,un); mn,xn=loo(X,y,nn)
    flip = "  <-- negative b clipped" if CU[name][1] < 0 else ""
    print(f"  {name:12s} uncon LOO {mu:4.1f}/{xu:4.1f}%   nnls LOO {mn:4.1f}/{xn:4.1f}%"
          f"   b {CU[name][1]:+.6f} -> {CN[name][1]:+.6f}{flip}")
def xp(src,dst,co):
    e=[abs(np.sqrt(max(co[src][0]/C+co[src][1]/R+co[src][2]/(C*R),1e-12))-o)/o
       for (C,R),o in G[dst].items()]
    return np.median(e)*100
print("\nCHECK 2 - cross-execution prediction")
for s,d in (("NPR-c1","NPR-c2"),("NPR-c2","NPR-c1"),("FAD","NPR-c1")):
    print(f"  {s:7s} -> {d:7s}  uncon {xp(s,d,CU):5.1f}%   nnls {xp(s,d,CN):5.1f}%")
print("\nCHECK 3 - FAD half-width at the real design (observed 0.0269)")
for lab,co in (("uncon",CU["FAD"]),("nnls",CN["FAD"])):
    print(f"  {lab}: {np.sqrt(co[0]/29+co[1]/5+co[2]/145):.4f}")
print("\nCHECK 4 - FAD components needed for h<=0.014")
for lab,co in (("uncon",CU["FAD"]),("nnls",CN["FAD"])):
    out=[]
    for R in (5,10,20,50):
        rem=0.014**2-co[1]/R
        out.append("n/a" if rem<=0 else f"{(co[0]+co[2]/R)/rem:,.0f}")
    print(f"  {lab}: R=5 {out[0]:>8s}  R=10 {out[1]:>7s}  R=20 {out[2]:>6s}  R=50 {out[3]:>5s}")
json.dump({k:{"uncon":CU[k].tolist(),"nnls":CN[k].tolist()} for k in SET},
          open("nnls_all.json","w"), indent=1)
