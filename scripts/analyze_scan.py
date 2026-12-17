import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); P, c = d["period_h"], d["chi2"]; n = int(d["npts"])
Ptrue = 7.3456
red = c / (n - 9)
o = np.argsort(c)
print(f"{len(P)} periods, elapsed {float(d['elapsed_s'])/60:.1f} min")
print("best 8:"); [print(f"  P={P[i]:.6f} h  chi2_red={red[i]:.3f}") for i in o[:8]]
def near(p, tol=0.002):
    m = np.abs(P / p - 1) < tol
    return red[m].min() if m.any() else np.nan
for lab, p in [("true", Ptrue), ("half", Ptrue/2), ("double", 2*Ptrue), ("1.5x", 1.5*Ptrue)]:
    print(f"  min chi2_red near {lab:6s} P={p:8.4f}: {near(p):.3f}")
# best solution away from the true period (outside +-1%)
far = np.abs(P / Ptrue - 1) > 0.01
i2 = np.flatnonzero(far)[np.argmin(c[far])]
print(f"best outside +-1% of true: P={P[i2]:.5f} chi2_red={red[i2]:.3f}; ratio to best {c[i2]/c.min():.2f}")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(P, red, lw=0.4, color="0.3")
for p, col in [(Ptrue, "C3"), (Ptrue/2, "C0"), (2*Ptrue, "C2")]:
    ax.axvline(p, color=col, lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("period (h)"); ax.set_ylabel("reduced chi-square")
ax.set_title("Ellipsoid period scan of synthetic sparse survey (true P 7.3456 h red, half blue, double green)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=130)
