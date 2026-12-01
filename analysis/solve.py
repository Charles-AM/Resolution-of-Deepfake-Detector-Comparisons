import json, numpy as np
s = json.load(open("surface.json")); a, b, c = s["coef"]
def h(C, R): return float(np.sqrt(a/C + b/R + c/(C*R)))
def need_C(target, R):
    rem = target**2 - b/R
    return None if rem <= 0 else (a + c/R)/rem
print("fitted  h^2 = %.6f/C + %.6f/R + %.6f/(C*R)" % (a, b, c))
print("\nvariance shares at the published design C=29 R=5:")
tot = a/29 + b/5 + c/145
for nm, v in (("components (a/C)", a/29), ("runs (b/R)", b/5), ("interaction c/(C*R)", c/145)):
    print(f"   {nm:24s} {v:.3e}   {100*v/tot:5.1f}%")
print(f"   additive-only half-width would be {np.sqrt(a/29+b/5):.4f} vs actual {np.sqrt(tot):.4f}"
      f"  -> underestimates by {100*(1-np.sqrt(a/29+b/5)/np.sqrt(tot)):.0f}%")
print("\npredicted half-width h(C,R)")
Rs = [3, 5, 10, 20, 50]
Cs = [29, 50, 100, 200, 400, 500]
print("   C \\ R " + "".join(f"{r:>8d}" for r in Rs))
for C in Cs:
    print(f"   {C:>4d}  " + "".join(f"{h(C,r):8.4f}" for r in Rs))
print("\ncomponents needed to make the half-width smaller than a target effect")
for target, nm in ((0.014, "F3-Net +0.014"), (0.0092, "our own |effect| 0.0092"), (0.0010, "DeepfakeBench +0.0010")):
    out = []
    for R in Rs:
        nC = need_C(target, R)
        out.append("infeasible" if nC is None else f"{nC:,.0f}")
    print(f"   {nm:26s} " + "".join(f"{v:>14s}" for v in out))
print("   (FaceForensics++ holds 500 source-target components in total)")
