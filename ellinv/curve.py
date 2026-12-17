"""Learning curve of the Δ model: GBT Δ-distribution metrics against training-set size.

For each size n, a random subset of n asteroids is cross-validated (5-fold) exactly as in
delta.py; reported: decision AUC / missed@45% at several pole tolerances (histogram head),
Δβ and Δ(a/b) MAE after correction, and 80 % interval coverage.

    python -m ellinv.curve runs/full_merged --sizes 1000 3000 10000 0
"""
import argparse
import json
import os

import numpy as np


def main(argv=None):
    from .delta import TARGETS, cv_gbt, evaluate, load
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--convex-axes", default="data/convex_axes.csv")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000, 0], help="0 = all")
    ap.add_argument("--seeds", type=int, default=2, help="random subsets per size (except all)")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    full = load(a.dataset, a.convex_axes)
    N = len(full["X"])
    rows = []
    for n in a.sizes:
        for s in range(1 if n in (0, N) else a.seeds):
            idx = np.arange(N) if n in (0, N) else np.sort(np.random.default_rng(100 + s).choice(N, n, replace=False))
            ds = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == N else v) for k, v in full.items()}
            ds["recs"] = [full["recs"][i] for i in idx]
            Q, rc, rf, H = cv_gbt(ds, n_jobs=a.n_jobs)
            res = evaluate(ds, Q, rc, rf, baseline=False, H=H)
            row = dict(n=len(idx), seed=s, n_partial=int(ds["partial"].sum()))
            for k, v in res["decision"].items():
                row[f"auc_{k}"] = v["hist_auc"]; row[f"missed45_{k}"] = v["hist_missed45"]
            for t in ("dbeta", "dab", "dlogP"):
                v = res["targets"][t]
                row[f"{t}_mae"] = v["mae_corrected"]; row[f"{t}_mae_raw"] = v["mae_raw"]
                row[f"{t}_cov80"] = v["calibrated_coverage"]["80"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = a.out or a.dataset
    json.dump(rows, open(os.path.join(out, "_learning_curve.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
