"""Δ model (proposal slides 4-7): predict the distribution of Δ(x) = θ_convex(x) − θ_ellipsoid(x).

The main output is a calibrated predictive distribution of each Δ component, so that
"the ellipsoid result is enough" can be decided afterwards for ANY tolerance τ:

    P(|Δ| < τ | x) = F(τ | x) − F(−τ | x)

without retraining. The point estimate (median) is the Δ-learning correction,
θ_corrected = θ_ellipsoid + median Δ̂.

Δ components (the convex DH2026 solution is the reference, never the true asteroid):
  dlogP         ln(P_convex / P_ellipsoid)
  dlam, dbeta   pole longitude (wrapped to ±180°) and latitude, to the nearest listed convex pole
  dpole         angular distance to the nearest listed convex pole (deg, ≥ 0)
  dpole_mirror  same, also accepting λ+180° of each convex pole
  dab           a/b of the convex model (dynamically equivalent ellipsoid) − a/b of the ellipsoid
  dpole_eff     dpole_mirror if the period agrees (|ΔP/P| < 5e-4), else 180°: its CDF at τ is
                directly P(ellipsoid enough at pole tolerance τ), with no independence assumption
                between period and pole errors (period aliases are discrete, so the period
                tolerance is fixed)
Partial DH2026 solutions only define dlogP and dbeta (latitude); the others are masked.

Each component is represented by QUANTS quantiles (monotone after sorting) and a
recalibration map of the predicted CDF fitted on a held-out calibration split
(Kuleshov et al. 2018), so the derived probabilities are calibrated.

    python -m ellinv.delta runs/full --convex-axes data/convex_axes.csv
    python -m ellinv.delta runs/full --nn-pred runs/full/_delta_nn_settf.npz   # ensemble
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

QUANTS = np.r_[0.02, np.arange(0.05, 0.951, 0.05), 0.98]          # 21 levels
TARGETS = ("dlogP", "dlam", "dbeta", "dpole", "dpole_mirror", "dab", "dpole_eff")
# scale used to normalise each target for the network loss
SCALE = dict(dlogP=0.1, dlam=60.0, dbeta=30.0, dpole=30.0, dpole_mirror=30.0, dab=0.3, dpole_eff=30.0)
# tolerances at which the derived decision is evaluated (pole in deg, a/b absolute)
POLE_TAUS = (10.0, 15.0, 20.0, 30.0, 45.0)
P_TAU = 5e-4                                                        # |ΔP/P| for "same period"
# histogram head for dpole_eff: bin edges (deg); the last bin (180) = period mismatch
EDGES = np.array([0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 40.0, 45.0, 60.0, 90.0, 179.999, 180.0])


# ---------------------------------------------------------------- targets
def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def delta_targets(rec, ab_conv=None):
    """Δ components of one record (NaN where undefined)."""
    from .dataset import angle_deg
    conv, ell = rec.get("conv"), rec["ell"]
    out = {k: np.nan for k in TARGETS}
    if not conv:
        return out
    out["dlogP"] = float(np.log(conv["P"] / ell["period_h"]))
    if conv.get("partial"):
        out["dbeta"] = float(conv["poles"][0][1] - ell["beta"])
        return out
    d = [angle_deg(ell["lam"], ell["beta"], lc, bc) for lc, bc in conv["poles"]]
    k = int(np.argmin(d))
    lc, bc = conv["poles"][k]
    out.update(dlam=float(_wrap(lc - ell["lam"])), dbeta=float(bc - ell["beta"]), dpole=float(d[k]),
               dpole_mirror=float(min(min(d), min(angle_deg(ell["lam"], ell["beta"], l + 180.0, b)
                                                  for l, b in conv["poles"]))))
    if ab_conv is not None and np.isfinite(ab_conv):
        out["dab"] = float(ab_conv - ell["a_over_b"])
    out["dpole_eff"] = out["dpole_mirror"] if abs(conv["P"] / ell["period_h"] - 1.0) < P_TAU else 180.0
    return out


def load(path, convex_axes=None, need_aux=False, stage2=True):
    """Records (status ok, with a DH2026 solution) -> features X, Δ targets D (n, T).
    stage2: merge <path>/feat2/<n>.json (ellinv.stage2 / ellinv.lite) into the features."""
    ax = {}
    if convex_axes and os.path.exists(convex_axes):
        for r in csv.DictReader(open(convex_axes)):
            if r["partial"] == "0":
                ax.setdefault(int(r["number"]), []).append(float(r["a_over_b"]))
    recs = []
    for p in sorted(glob.glob(os.path.join(path, "[0-9]*.json"))):
        r = json.load(open(p))
        if r.get("status") != "ok" or not r.get("conv") or "period_h" not in r.get("ell", {}):
            continue
        if need_aux:
            a = os.path.join(path, "aux", f"{r['number']}.npz")
            if not os.path.exists(a):
                continue
            r["aux"] = a
        if stage2:
            f2 = os.path.join(path, "feat2", f"{r['number']}.json")
            if os.path.exists(f2):
                r["features"].update(json.load(open(f2))["features"])
        recs.append(r)
    names = sorted(set().union(*(r["features"] for r in recs)))
    X = np.array([[r["features"].get(k, np.nan) for k in names] for r in recs], np.float64)
    X[~np.isfinite(X)] = np.nan
    for j, k in enumerate(names):        # valid ranges (a few early stage2 rows had overflowed values)
        if k.startswith("s2_cor_"):
            X[:, j] = np.clip(X[:, j], -1.0, 1.0)
        elif k == "s2_fisher_logcond":
            X[:, j] = np.clip(X[:, j], 0.0, 20.0)
    X = np.clip(X, -1e30, 1e30).astype(np.float32)
    D = np.array([[delta_targets(r, np.mean(ax[r["number"]]) if r["number"] in ax else None)[t] for t in TARGETS]
                  for r in recs], np.float64)
    partial = np.array([bool(r["conv"].get("partial")) for r in recs])
    return dict(recs=recs, names=names, X=X, D=D, partial=partial,
                numbers=np.array([r["number"] for r in recs]))


def strat_key(D):
    """Stratification label for the folds: period agrees and mirror pole within 30°."""
    return (np.abs(D[:, 0]) < P_TAU) & (np.nan_to_num(D[:, 4], nan=180.0) < 30.0)


# ---------------------------------------------------------------- distribution utilities
def sort_q(Q):
    """Monotone quantiles (rearrangement)."""
    return np.sort(Q, axis=-1)


def cdf(Q, x, quants=QUANTS):
    """Predicted CDF at x from quantiles Q (..., nq) by piecewise-linear interpolation,
    flat tails beyond the outer quantiles (clipped to [quants[0]/2, 1 - (1-quants[-1])/2])."""
    Q = np.asarray(Q, float)
    x = np.broadcast_to(np.asarray(x, float), Q.shape[:-1])[..., None]
    lo, hi = quants[0] / 2.0, 1.0 - (1.0 - quants[-1]) / 2.0
    nq = Q.shape[-1]
    j = np.clip((Q <= x).sum(-1), 1, nq - 1)              # right-continuous at ties (point masses)
    q0 = np.take_along_axis(Q, (j - 1)[..., None], -1)[..., 0]
    q1 = np.take_along_axis(Q, j[..., None], -1)[..., 0]
    xs = x[..., 0]
    gap = q1 - q0
    w = np.where(gap > 0, (xs - q0) / np.where(gap > 0, gap, 1.0), 1.0)
    out = quants[j - 1] + np.clip(w, 0.0, 1.0) * (quants[j] - quants[j - 1])
    out = np.where(xs < Q[..., 0], lo, out)
    out = np.where(xs >= Q[..., -1], hi, out)
    return out


class Recal:
    """Isotonic map from predicted CDF values to observed frequencies (one per target).
    It cannot recover resolution beyond the outer quantiles (2 % and 98 %), so a grossly
    overconfident model (true spread > ~2x predicted) stays miscalibrated in the tails."""

    def __init__(self):
        self.iso = None

    def fit(self, Q, y):
        from sklearn.isotonic import IsotonicRegression
        m = np.isfinite(y)
        u = cdf(Q[m], y[m])
        grid = np.linspace(0, 1, 201)
        emp = np.array([np.mean(u <= g) for g in grid])
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(grid, emp)
        return self

    def __call__(self, p):
        return p if self.iso is None else self.iso.predict(np.ravel(p)).reshape(np.shape(p))


def prob_within(Q, tau, recal=None, two_sided=True):
    """P(|Δ| < tau) (two-sided) or P(Δ < tau) (one-sided, for distances ≥ 0)."""
    r = recal or (lambda p: p)
    hi = r(cdf(Q, tau))
    return np.clip(hi - r(cdf(Q, -tau)), 0.0, 1.0) if two_sided else np.clip(hi, 0.0, 1.0)


def p_enough(Qall, pole_tau, recals=None, p_tau=P_TAU, pole="dpole_mirror"):
    """Derived decision: P(ellipsoid enough at pole tolerance pole_tau).
    Default (period tolerance P_TAU, mirror-aware pole): the CDF of dpole_eff, exact.
    Otherwise: P(|ΔlogP| < p_tau) × P(pole distance < pole_tau) (assumes independence)."""
    recals = recals or {}
    if p_tau == P_TAU and pole == "dpole_mirror":
        i = TARGETS.index("dpole_eff")
        return prob_within(Qall[:, i], pole_tau, recals.get("dpole_eff"), two_sided=False)
    iP, iD = TARGETS.index("dlogP"), TARGETS.index(pole)
    return (prob_within(Qall[:, iP], p_tau, recals.get("dlogP")) *
            prob_within(Qall[:, iD], pole_tau, recals.get(pole), two_sided=False))


def hist_label(d):
    """Bin index of dpole_eff (len(EDGES) - 1 bins, last one = period mismatch)."""
    return np.clip(np.searchsorted(EDGES, d, side="right") - 1, 0, len(EDGES) - 2)


def hist_cdf(H, tau):
    """P(dpole_eff < tau) from bin probabilities H (n, nbins), linear within a bin."""
    c = np.concatenate([np.zeros((len(H), 1)), np.cumsum(H, 1)], 1)       # CDF at the edges
    j = np.clip(np.searchsorted(EDGES, tau, side="right") - 1, 0, len(EDGES) - 2)
    w = (tau - EDGES[j]) / (EDGES[j + 1] - EDGES[j])
    return np.clip(c[:, j] + w * (c[:, j + 1] - c[:, j]), 0.0, 1.0)


def _hgbc():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400, l2_regularization=1.0,
                                          min_samples_leaf=20, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, random_state=0)


def gbt_hist(X, d, tr, te):
    """Bin probabilities of dpole_eff (len(te), nbins); bins absent from tr get 0."""
    y = hist_label(d)
    m = tr[np.isfinite(d[tr])]
    clf = _hgbc().fit(X[m], y[m])
    H = np.zeros((len(te), len(EDGES) - 1))
    H[:, clf.classes_] = clf.predict_proba(X[te])
    return H


def pinball(Q, y, quants=QUANTS):
    m = np.isfinite(y)
    e = y[m, None] - Q[m]
    return float(np.mean(np.maximum(quants * e, (quants - 1) * e)))


# ---------------------------------------------------------------- GBT quantile model
def _qreg(q):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="quantile", quantile=float(q), max_depth=4, learning_rate=0.05,
                                         max_iter=400, l2_regularization=1.0, min_samples_leaf=20,
                                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                                         random_state=0)


def _fit_predict(X, y, tr, te, q):
    m = tr[np.isfinite(y[tr])]
    return _qreg(q).fit(X[m], y[m]).predict(X[te])


def gbt_quantiles(X, D, tr, te, n_jobs=8):
    """Quantile predictions (len(te), T, nq) from models trained on tr."""
    from joblib import Parallel, delayed
    jobs = [(t, j) for t in range(D.shape[1]) for j in range(len(QUANTS))]
    preds = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(X, D[:, t], tr, te, QUANTS[j]) for t, j in jobs)
    Q = np.empty((len(te), D.shape[1], len(QUANTS)))
    for (t, j), p in zip(jobs, preds):
        Q[:, t, j] = p
    return sort_q(Q)


def folds(D, k=5, seed=0):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(D)), strat_key(D)))


def calib_split(tr, seed, frac=0.2):
    r = np.random.default_rng(seed).permutation(tr)
    n = max(20, int(frac * len(tr)))
    return r[n:], r[:n]


def cv_gbt(ds, k=5, seed=0, n_jobs=8):
    """Out-of-fold quantiles Q (n, T, nq) and per-fold recalibration maps fitted on a
    calibration split of each training fold."""
    X, D = ds["X"], ds["D"]
    Q = np.full((len(X), D.shape[1], len(QUANTS)), np.nan)
    H = np.zeros((len(X), len(EDGES) - 1))
    recal_fold = np.zeros(len(X), int)
    recals = []
    ie = TARGETS.index("dpole_eff")
    for f, (tr, te) in enumerate(folds(D, k, seed)):
        fit, cal = calib_split(tr, seed + f)
        Qc_te = gbt_quantiles(X, D, fit, np.r_[cal, te], n_jobs)
        Qc, Q[te] = Qc_te[:len(cal)], Qc_te[len(cal):]
        recals.append({t: Recal().fit(Qc[:, i], D[cal, i]) for i, t in enumerate(TARGETS)})
        H[te] = gbt_hist(X, D[:, ie], tr, te)
        recal_fold[te] = f
        print(f"  gbt fold {f + 1}/{k}", flush=True)
    return Q, recals, recal_fold, H


# ---------------------------------------------------------------- evaluation
def evaluate(ds, Q, recals, recal_fold, k=5, seed=0, baseline=True, H=None):
    """Metrics of the Δ distribution and of the derived decision at several tolerances."""
    from sklearn.metrics import roc_auc_score
    from .learn import _clf, savings_curve
    D, X = ds["D"], ds["X"]
    n = len(D)
    res = dict(n=int(n), n_partial=int(ds["partial"].sum()), targets={}, decision={})
    for i, t in enumerate(TARGETS):
        y = D[:, i]
        m = np.isfinite(y)
        if m.sum() < 20:
            continue
        u = np.full(n, np.nan)
        for f in range(k):
            s = m & (recal_fold == f)
            u[s] = recals[f][t](cdf(Q[s, i], y[s]))
        med = Q[:, i, len(QUANTS) // 2]
        cov = {}
        for lvl in (0.5, 0.8, 0.9):
            cov[f"{int(lvl * 100)}"] = float(np.mean((u[m] >= (1 - lvl) / 2) & (u[m] <= 1 - (1 - lvl) / 2)))
        res["targets"][t] = dict(
            n=int(m.sum()), pinball=pinball(Q[:, i], y),
            mae_raw=float(np.mean(np.abs(y[m]))) if not t.startswith("dpole") else float(np.mean(y[m])),
            mae_corrected=float(np.mean(np.abs(y[m] - med[m]))) if not t.startswith("dpole") else None,
            calibrated_coverage=cov)
    full = ~ds["partial"]
    fr = np.linspace(0.05, 1.0, 20)
    k45 = int(np.argmin(np.abs(fr - 0.45)))
    iP, iD = TARGETS.index("dlogP"), TARGETS.index("dpole_mirror")
    same = np.abs(D[:, iP]) < P_TAU
    for tau in POLE_TAUS:
        y_ok = (same & (np.nan_to_num(D[:, iD], nan=180.0) < tau))[full]
        p = np.zeros(n)
        for f in range(k):
            s = recal_fold == f
            p[s] = p_enough(Q[s], tau, recals[f])
        p = p[full]
        row = dict(base_rate=float(y_ok.mean()), auc=float(roc_auc_score(y_ok, p)),
                   missed45=float(savings_curve(p, y_ok, fr)[k45]),
                   brier=float(np.mean((p - y_ok) ** 2)), mean_p=float(p.mean()))
        if H is not None:
            ph = hist_cdf(H, tau)[full]
            row.update(hist_auc=float(roc_auc_score(y_ok, ph)), hist_missed45=float(savings_curve(ph, y_ok, fr)[k45]),
                       hist_brier=float(np.mean((ph - y_ok) ** 2)), hist_mean_p=float(ph.mean()))
        if baseline:        # a classifier trained for this one tolerance (the old approach)
            pc = np.zeros(full.sum())
            Xf, idx = X[full], np.flatnonzero(full)
            pos = {g: i for i, g in enumerate(idx)}
            for tr, te in folds(D, k, seed):
                trf = np.array([pos[g] for g in tr if g in pos]); tef = np.array([pos[g] for g in te if g in pos])
                pc[tef] = _clf().fit(Xf[trf], y_ok[trf]).predict_proba(Xf[tef])[:, 1]
            row.update(clf_auc=float(roc_auc_score(y_ok, pc)), clf_missed45=float(savings_curve(pc, y_ok, fr)[k45]))
        res["decision"][f"pole<{tau:g}"] = row
    return res


def report(res, tag):
    print(f"[{tag}] {res['n']} asteroids ({res['n_partial']} partial)")
    for t, v in res["targets"].items():
        c = v["calibrated_coverage"]
        corr = f"  MAE {v['mae_raw']:.4g} -> {v['mae_corrected']:.4g}" if v["mae_corrected"] is not None else \
               f"  mean {v['mae_raw']:.3g}"
        print(f"  {t:13s} n={v['n']:6d} pinball {v['pinball']:.4g}{corr}  coverage 50/80/90: "
              f"{c['50']:.2f}/{c['80']:.2f}/{c['90']:.2f}")
    for k, v in res["decision"].items():
        b = f"   | per-τ classifier AUC {v['clf_auc']:.3f} missed@45% {v['clf_missed45']:.3f}" if "clf_auc" in v else ""
        if "hist_auc" in v:
            b = (f"   | hist AUC {v['hist_auc']:.3f} missed@45% {v['hist_missed45']:.3f} (mean p {v['hist_mean_p']:.2f}, "
                 f"Brier {v['hist_brier']:.3f})") + b
        print(f"  {k:9s} ok {v['base_rate']:.2f}  Δ-derived AUC {v['auc']:.3f} missed@45% {v['missed45']:.3f} "
              f"(mean p {v['mean_p']:.2f}, Brier {v['brier']:.3f}){b}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--convex-axes", default="data/convex_axes.csv")
    ap.add_argument("--nn-pred", default=None, help="also evaluate a network's quantiles and the average")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--no-stage2", action="store_true", help="ignore the stage2 features")
    ap.add_argument("--only-s2", nargs="*", default=None,
                    help="keep the base features and only these stage2 groups (prefixes after s2_, "
                         "e.g. sig cor fisher boot jack map res lite refit)")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    ds = load(a.dataset, a.convex_axes, stage2=not a.no_stage2)
    if a.only_s2 is not None:
        keep = [i for i, k in enumerate(ds["names"])
                if not k.startswith("s2_") or any(k.startswith(f"s2_{g}") for g in a.only_s2)]
        ds["X"], ds["names"] = ds["X"][:, keep], [ds["names"][i] for i in keep]
    print(f"{len(ds['names'])} features", flush=True)
    Q, recals, rf, H = cv_gbt(ds, n_jobs=a.n_jobs)
    out = a.out or a.dataset
    np.savez(os.path.join(out, "_delta_gbt.npz"), Q=Q, H=H, numbers=ds["numbers"], fold=rf)
    res = {"gbt": evaluate(ds, Q, recals, rf, baseline=not a.no_baseline, H=H)}
    report(res["gbt"], "gbt")
    if a.nn_pred:
        z = np.load(a.nn_pred)
        pos = {int(n): i for i, n in enumerate(z["numbers"])}
        keep = np.array([int(n) in pos for n in ds["numbers"]])
        sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in ds.items()}
        sub["recs"] = [r for r, kk in zip(ds["recs"], keep) if kk]
        idx = [pos[int(n)] for n in sub["numbers"]]
        Qn = sort_q(z["Q"][idx])
        Hn = z["H"][idx] if "H" in z else None
        for tag, Qx, Hx in (("nn", Qn, Hn), ("avg", sort_q(0.5 * (Qn + Q[keep])),
                                             None if Hn is None else 0.5 * (Hn + H[keep]))):
            rc = []
            for f in range(5):      # recalibrate on the other folds' out-of-fold predictions
                o = rf[keep] != f
                rc.append({t: Recal().fit(Qx[o, i], sub["D"][o, i]) for i, t in enumerate(TARGETS)})
            res[tag] = evaluate(sub, Qx, rc, rf[keep], baseline=False, H=Hx)
            report(res[tag], tag)
    res["elapsed_s"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "_delta_results.json"), "w"), indent=1)
    print(f"wrote {os.path.join(out, '_delta_results.json')} ({res['elapsed_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
