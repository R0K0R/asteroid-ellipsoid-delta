"""Δ model: predict the convex-minus-ellipsoid difference from features (proposal slides 4-7).

Outputs
  * p_ok(x): calibrated probability that the ellipsoid result is enough, i.e. the
    ellipsoid period equals the convex one (|ΔP/P| < 5e-4) and the pole lies within
    tol_deg of a convex pole (mirror-aware by default);
  * Δ-learning regressions with quantiles (10/50/90 %) for Δβ and log10|ΔP/P|, so the
    corrected estimate is θ_ell + Δ̂ with an uncertainty band.

Evaluation (slide 7), by K-fold cross-validation
  * savings curve: skip the convex search for the objects with the highest p_ok;
    for each skipped fraction, the fraction of skipped objects whose ellipsoid result
    was not ok ("missed error");
  * the same curve for simple one-feature rules (n_points, uniqueness ratio, span,
    a/b) with the best direction chosen on the training folds;
  * for β: RMSE of β_ell and of β_ell + Δ̂β against the convex β.
"""
import argparse
import glob
import json
import os

import numpy as np

RULE_FEATURES = ("n_points", "uniq_ratio", "span_yr", "a_over_b", "n_apparitions")


def load_records(path):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(path, "*.json")))
            if not os.path.basename(p).startswith("_")]
    ok = [r for r in recs if r.get("status") == "ok"]
    from .dataset import labels
    for r in ok:                    # recompute so label-definition changes apply to old records
        if "conv" in r and "period_h" in r.get("ell", {}):
            r["labels"] = labels(r["conv"], r["ell"])
    return ok, len(recs) - len(ok)


def to_arrays(recs, tol_deg=30.0, mirror=True):
    names = sorted(recs[0]["features"])
    X = np.array([[r["features"].get(k, np.nan) for k in names] for r in recs], float)
    lab = [r["labels"] for r in recs]
    dist = np.array([l["pole_dist_mirror" if mirror else "pole_dist"] for l in lab])
    same = np.array([l["P_class"] == "same" for l in lab])
    y_ok = same & (dist < tol_deg)
    dbeta = np.array([l["dbeta"] for l in lab])
    ldp = np.log10(np.abs([l["dP_rel"] for l in lab]) + 1e-8)
    beta_ell = np.array([r["ell"]["beta"] for r in recs])
    flip = np.array([bool(l.get("sense_flip", False)) for l in lab])
    return names, X, y_ok, dict(dbeta=dbeta, log_dP=ldp, beta_ell=beta_ell, dist=dist, same=same, flip=flip)


def _clf():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    base = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                          l2_regularization=1.0, min_samples_leaf=10)
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def _reg(q):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=3, learning_rate=0.05,
                                         max_iter=300, l2_regularization=1.0, min_samples_leaf=10)


def savings_curve(score, y_ok, fracs):
    """Skip the convex search for the top-`frac` scores; return missed-error rate per frac."""
    order = np.argsort(-score)
    out = []
    for f in fracs:
        k = int(round(f * len(score)))
        out.append(float(np.mean(~y_ok[order[:k]])) if k else 0.0)
    return np.array(out)


def best_rule(Xtr, ytr, names):
    """Single feature and sign maximising AUC on the training fold."""
    from sklearn.metrics import roc_auc_score
    best = (0.5, None, 1)
    for k in RULE_FEATURES:
        if k not in names:
            continue
        v = Xtr[:, names.index(k)]
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        if len(np.unique(ytr)) < 2:
            continue
        for sgn in (1, -1):
            auc = roc_auc_score(ytr, sgn * v)
            if auc > best[0]:
                best = (auc, k, sgn)
    return best


def cross_validate(names, X, y_ok, aux, k=5, seed=0):
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    n = len(y_ok)
    p = np.full(n, np.nan)
    rule_score = np.full(n, np.nan)
    rules = []
    q = {qq: np.full(n, np.nan) for qq in (0.1, 0.5, 0.9)}
    p_flip = np.full(n, np.nan)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y_ok):
        clf = _clf().fit(X[tr], y_ok[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        auc, feat, sgn = best_rule(X[tr], y_ok[tr], names)
        rules.append((feat, sgn, auc))
        if feat is not None:
            v = X[te, names.index(feat)]
            rule_score[te] = sgn * np.where(np.isfinite(v), v, np.nanmedian(X[tr, names.index(feat)]))
        # spin-sense reversal (ellipsoid pole in the opposite hemisphere), among same-period objects
        sm = tr[aux["same"][tr]]
        if aux["flip"][sm].sum() >= 3:
            p_flip[te] = _clf().fit(X[sm], aux["flip"][sm]).predict_proba(X[te])[:, 1]
        # Δ-learning for β on objects whose period agrees, with conformalized quantile
        # regression (Romano et al. 2019): fit quantiles on 75 % of the training fold,
        # widen the 10-90 % band by the calibration-set conformity score on the rest.
        m = tr[aux["same"][tr]]
        rng = np.random.default_rng(seed)
        m = rng.permutation(m)
        ncal = max(10, len(m) // 4)
        fit_i, cal_i = m[ncal:], m[:ncal]
        models = {qq: _reg(qq).fit(X[fit_i], aux["dbeta"][fit_i]) for qq in (0.1, 0.5, 0.9)}
        lo_c, hi_c = models[0.1].predict(X[cal_i]), models[0.9].predict(X[cal_i])
        score = np.maximum(lo_c - aux["dbeta"][cal_i], aux["dbeta"][cal_i] - hi_c)
        level = min(1.0, np.ceil((ncal + 1) * 0.8) / ncal)
        Q = float(np.quantile(score, level))
        q[0.5][te] = models[0.5].predict(X[te])
        q[0.1][te] = models[0.1].predict(X[te]) - Q
        q[0.9][te] = models[0.9].predict(X[te]) + Q
    fracs = np.linspace(0.05, 1.0, 20)
    res = dict(n=int(n), base_rate_ok=float(np.mean(y_ok)), fracs=fracs.tolist(),
               model_auc=float(roc_auc_score(y_ok, p)) if len(np.unique(y_ok)) > 1 else None,
               model_brier=float(brier_score_loss(y_ok, p)),
               rule_auc=float(roc_auc_score(y_ok, rule_score)) if np.isfinite(rule_score).all() and len(np.unique(y_ok)) > 1 else None,
               rules_chosen=[(f, s, round(a, 3)) for f, s, a in rules],
               model_missed=savings_curve(p, y_ok, fracs).tolist(),
               rule_missed=savings_curve(np.nan_to_num(rule_score, nan=-1e9), y_ok, fracs).tolist(),
               random_missed=[float(1 - np.mean(y_ok))] * len(fracs))
    s = aux["same"]
    beta_conv = aux["beta_ell"] + aux["dbeta"]
    corr = aux["beta_ell"] + q[0.5]
    res["beta_rmse_ellipsoid"] = float(np.sqrt(np.mean((aux["beta_ell"][s] - beta_conv[s]) ** 2)))
    res["beta_rmse_corrected"] = float(np.sqrt(np.mean((corr[s] - beta_conv[s]) ** 2)))
    inside = (aux["dbeta"] >= q[0.1]) & (aux["dbeta"] <= q[0.9])
    res["dbeta_80pct_interval_coverage"] = float(np.mean(inside[s]))
    res["dbeta_80pct_interval_median_width"] = float(np.median((q[0.9] - q[0.1])[s]))
    res["beta_mae_ellipsoid"] = float(np.mean(np.abs(aux["dbeta"][s])))
    res["beta_mae_corrected"] = float(np.mean(np.abs(aux["dbeta"][s] - q[0.5][s])))
    res["n_sense_flip"] = int(aux["flip"][s].sum())
    ok_f = s & np.isfinite(p_flip)
    res["sense_flip_auc"] = (float(roc_auc_score(aux["flip"][ok_f], p_flip[ok_f]))
                             if len(np.unique(aux["flip"][ok_f])) > 1 else None)
    return res, p


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = np.array(res["fracs"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(f, res["model_missed"], "o-", label=f"Δ model (AUC {res['model_auc']:.2f})" if res["model_auc"] else "Δ model")
    ax.plot(f, res["rule_missed"], "s--", label=f"best single-feature rule (AUC {res['rule_auc']:.2f})" if res["rule_auc"] else "rule")
    ax.plot(f, res["random_missed"], ":", color="0.5", label="random order")
    ax.set_xlabel("fraction of convex searches skipped")
    ax.set_ylabel("fraction of skipped objects whose ellipsoid result was wrong")
    ax.set_title(f"Savings versus missed errors ({res['n']} asteroids, 5-fold CV)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="runs/dataset")
    ap.add_argument("--tol-deg", type=float, default=30.0)
    ap.add_argument("--no-mirror", action="store_true", help="do not accept the mirror pole")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    recs, nfail = load_records(a.dataset)
    names, X, y, aux = to_arrays(recs, a.tol_deg, mirror=not a.no_mirror)
    print(f"{len(recs)} asteroids ({nfail} failed), ellipsoid ok for {y.mean():.1%} "
          f"(P same {aux['same'].mean():.1%}, tol {a.tol_deg}°)")
    res, p = cross_validate(names, X, y, aux)
    res.update(tol_deg=a.tol_deg, mirror=not a.no_mirror, n_failed=nfail, features=names)
    for k in ("model_auc", "model_brier", "rule_auc", "beta_rmse_ellipsoid", "beta_rmse_corrected",
              "dbeta_80pct_interval_coverage", "dbeta_80pct_interval_median_width",
              "beta_mae_ellipsoid", "beta_mae_corrected", "n_sense_flip", "sense_flip_auc"):
        print(f"  {k}: {res[k]}")
    for f, m, r in zip(res["fracs"][::4], res["model_missed"][::4], res["rule_missed"][::4]):
        print(f"  skip {f:.0%}: missed model {m:.1%} rule {r:.1%}")
    out = a.out or a.dataset
    json.dump(res, open(os.path.join(out, "_cv_results.json"), "w"), indent=1)
    plot(res, os.path.join(out, "_savings_curve.png"))
    print("  wrote", os.path.join(out, "_cv_results.json"))


if __name__ == "__main__":
    main()
