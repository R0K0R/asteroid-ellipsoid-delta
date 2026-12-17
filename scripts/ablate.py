import numpy as np, sys
from ellinv import learn
recs, _ = learn.load_records(sys.argv[1])
POLE = {"pole_n_clusters", "pole_spread", "beta_spread", "mirror_ratio", "sense_ambiguous"}
SCAN = {"P_ell","logP_ell","beta_ell","abs_beta_ell","a_over_b","b_over_c","chi2_red","uniq_ratio","n_competing","chi2_median_over_min","A0","D","k","alias_24h"} | POLE
for tol in (15, 30):
    names, X, y, aux = learn.to_arrays(recs, tol)
    for tag, drop in (("all features", set()), ("without pole features", POLE), ("data features only", SCAN)):
        keep = [i for i, n in enumerate(names) if n not in drop]
        res, _ = learn.cross_validate([names[i] for i in keep], X[:, keep], y, aux)
        i45 = int(np.argmin(np.abs(np.array(res["fracs"]) - 0.45)))
        print(f"tol {tol:2d}  {tag:22s} AUC {res['model_auc']:.3f}  missed@45% {res['model_missed'][i45]:.3f}  beta MAE corr {res['beta_mae_corrected']:.2f}", flush=True)
