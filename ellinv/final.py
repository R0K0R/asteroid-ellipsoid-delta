"""Final Δ model evaluation and the arrays behind the poster figures.

Final model (chosen by the ablations of 2026-11-29):
  * decision  P(dpole_eff < τ) = mean of the GBT and the mlp histogram heads, all features
              (base + stage2 + convex-lite);
  * correction / uncertainty  GBT quantiles of every Δ component.
Baselines on the same folds: GBT on the base features only, and the best single-feature
rule chosen on each training fold (learn.RULE_FEATURES, slide 7).

Writes <out>/final_eval.npz (per-asteroid out-of-fold outputs) and final_eval.json
(summary). Plots: ellinv/poster_figs.py.

    python -m ellinv.final runs/full_merged --mlp-pred runs/full_merged/models_final/_delta_nn_mlp_final.npz
"""
import argparse
import json
import os

import numpy as np

TAUS = np.array([5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 40.0, 45.0, 60.0])


def rule_scores(ds, y_ok, k=5, seed=0):
    """Best single feature (and sign) chosen by AUC on the unique solutions of each training fold."""
    from .delta import folds
    from .learn import best_rule
    X, names, full = ds["X"], ds["names"], ~ds["partial"]
    s = np.zeros(len(y_ok)); chosen = []
    for tr, te in folds(ds["D"], k, seed):
        tr = tr[full[tr]]
        auc, f, sg = best_rule(X[tr], y_ok[tr], names)
        v = X[te, names.index(f)]
        s[te] = sg * np.where(np.isfinite(v), v, np.nanmedian(X[tr, names.index(f)]))
        chosen.append((f, sg, round(float(auc), 3)))
    return s, chosen


def main(argv=None):
    from sklearn.metrics import roc_auc_score
    from .delta import P_TAU, TARGETS, cv_gbt, evaluate, hist_cdf, load
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--convex-axes", default="data/convex_axes.csv")
    ap.add_argument("--mlp-pred", required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.dataset, "models_final")
    os.makedirs(out, exist_ok=True)
    ds = load(a.dataset, a.convex_axes)
    base_cols = [i for i, k in enumerate(ds["names"]) if not k.startswith("s2_")]
    base = dict(ds, X=ds["X"][:, base_cols], names=[ds["names"][i] for i in base_cols])
    Qa, rca, rfa, Ha = cv_gbt(ds, n_jobs=a.n_jobs)
    Qb, rcb, rfb, Hb = cv_gbt(base, n_jobs=a.n_jobs)
    z = np.load(a.mlp_pred)
    pos = {int(n): i for i, n in enumerate(z["numbers"])}
    Hm = np.array([z["H"][pos[int(n)]] for n in ds["numbers"]])
    Hf = 0.5 * (Ha + Hm)
    D, full = ds["D"], ~ds["partial"]
    same = np.abs(D[:, 0]) < P_TAU
    dpe = np.nan_to_num(D[:, TARGETS.index("dpole_eff")], nan=180.0)
    P = {k: np.stack([hist_cdf(H, t) for t in TAUS], 1) for k, H in
         (("final", Hf), ("gbt_all", Ha), ("gbt_base", Hb), ("mlp_all", Hm))}
    Y = np.stack([same & (dpe < t) for t in TAUS], 1)
    R, rules = [], []
    for j, t in enumerate(TAUS):
        s, ch = rule_scores(base, Y[:, j])
        R.append(s); rules.append(ch)
    R = np.stack(R, 1)
    summ = dict(n=int(len(D)), n_full=int(full.sum()), taus=TAUS.tolist(), rules=rules, auc={})
    for k in list(P) + ["rule"]:
        S = R if k == "rule" else P[k]
        summ["auc"][k] = [float(roc_auc_score(Y[full, j], S[full, j])) for j in range(len(TAUS))]
    summ["eval_final_corrections"] = evaluate(ds, Qa, rca, rfa, baseline=False, H=Hf)["targets"]
    np.savez_compressed(os.path.join(out, "final_eval.npz"), numbers=ds["numbers"], full=full, D=D, Y=Y,
                        taus=TAUS, rule=R, Q_gbt_all=Qa, fold=rfa, **{f"P_{k}": v for k, v in P.items()},
                        beta_ell=np.array([r["ell"]["beta"] for r in ds["recs"]]),
                        ab_ell=np.array([r["ell"]["a_over_b"] for r in ds["recs"]]))
    json.dump(summ, open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    for k, v in summ["auc"].items():
        print(f"{k:9s} " + "  ".join(f"{t:g}°:{x:.3f}" for t, x in zip(TAUS, v)))
    print("rules chosen at 15°/30°:", rules[list(TAUS).index(15.0)], rules[list(TAUS).index(30.0)])


if __name__ == "__main__":
    main()
