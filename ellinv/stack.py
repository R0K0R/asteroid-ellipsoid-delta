"""SUPERSEDED by delta.py (Δ-distribution outputs; `python -m ellinv.delta ... --nn-pred` averages
GBT and network quantiles). Kept for the old fixed-threshold results only; it expects the
old classifier heads of nn.py and no longer runs with the current one.

Combining the summary-feature GBT with the observation-level networks.

(a) ensemble   average of out-of-fold probabilities: GBT (learn.py) and a network
               (nn.py predictions file), aligned by asteroid number.
(b) stacking   GBT trained on [summary features + network predictions], nested so no
               asteroid's network prediction comes from a model that saw it:
               for each outer fold, the network's predictions for the outer-training
               asteroids come from an inner 5-fold CV inside that training set, and the
               predictions for the outer-test asteroids from a network trained on the whole
               outer-training set.

    python -m ellinv.stack runs/set1000_v2 --nn-pred runs/set1000_v2/models/_nn_settf_pred.npz
"""
import argparse
import json
import os

import numpy as np

HEADS = ("ok15", "ok30", "same", "flip")


def _metrics(p, y):
    from sklearn.metrics import roc_auc_score
    from .learn import savings_curve
    fr = np.linspace(0.05, 1.0, 20)
    m = savings_curve(p, y, fr)
    k45 = int(np.argmin(np.abs(fr - 0.45)))
    return dict(auc=float(roc_auc_score(y, p)), missed45=float(m[k45]), missed=m.tolist())


def gbt_oof(X, y, seed=0, k=5):
    from sklearn.model_selection import StratifiedKFold
    from .learn import _clf
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        p[te] = _clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def nested_stack(arch, ds, data, heads_y, seed=0, k=5, inner=5, device="cuda", **train_kw):
    """Outer CV of a GBT on [features + network head probabilities] (nested, see module doc)."""
    from sklearn.model_selection import StratifiedKFold
    from .learn import _clf
    from .nn import train_fold
    X = ds["X"]
    n = len(X)
    out = {h: np.zeros(n) for h in heads_y}

    def net_pred(tr, te, s):
        r2 = np.random.default_rng(s).permutation(tr)
        nva = max(20, int(0.15 * len(tr)))
        c, _ = train_fold(arch, data, r2[nva:], r2[:nva], te, device=device, seed=s, **train_kw)
        return c                                           # (len(te), 4) probabilities

    for fo, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, ds["y"]["ok30"])):
        z_tr = np.zeros((len(tr), 4))
        for tri, tei in StratifiedKFold(inner, shuffle=True, random_state=seed + 1).split(tr, ds["y"]["ok30"][tr]):
            z_tr[tei] = net_pred(tr[tri], tr[tei], seed + 10 * fo + 1)
        z_te = net_pred(tr, te, seed + 10 * fo + 2)
        Xtr = np.column_stack([X[tr], z_tr]); Xte = np.column_stack([X[te], z_te])
        for h, y in heads_y.items():
            out[h][te] = _clf().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        print(f"  outer fold {fo + 1}/{k} done", flush=True)
    return out


def main(argv=None):
    from .nn import SURVEY_IDS, build_tensors, load_dataset   # noqa: F401
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--nn-pred", required=True, help="out-of-fold predictions of a network (nn.py)")
    ap.add_argument("--arch", default="settf", help="network used for nested stacking")
    ap.add_argument("--convex-axes", default="data/convex_axes.csv")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--no-stack", action="store_true", help="only the ensemble (fast)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ds = load_dataset(a.dataset, a.convex_axes)
    nums = np.array([r["number"] for r in ds["recs"]])
    pred = np.load(a.nn_pred)
    pos = {int(n): i for i, n in enumerate(pred["numbers"])}
    Pnn = np.array([pred["P"][pos[int(n)]] for n in nums])
    X = np.nan_to_num(ds["X"], nan=np.nan)
    res = {}
    for j, h in enumerate(("ok15", "ok30")):
        y = ds["y"][h]
        pg = gbt_oof(ds["X"], y)
        res[h] = dict(gbt=_metrics(pg, y), nn=_metrics(Pnn[:, j], y),
                      ensemble=_metrics(0.5 * (pg + Pnn[:, j]), y),
                      rank_ensemble=_metrics(0.5 * (np.argsort(np.argsort(pg)) + np.argsort(np.argsort(Pnn[:, j]))) / len(y), y))
    if not a.no_stack:
        tok, sid, mask, pgm = build_tensors(ds, np.random.default_rng(0))
        Y = np.stack([ds["y"][h] for h in HEADS], 1).astype(np.float32)
        data = (ds["X"], tok, sid, mask, pgm, Y, ds["dbeta"], ds["dab"], ds["y"]["same"])
        st = nested_stack(a.arch, ds, data, {h: ds["y"][h] for h in ("ok15", "ok30")}, aug=a.aug)
        for h in ("ok15", "ok30"):
            res[h]["stack"] = _metrics(st[h], ds["y"][h])
    for h in ("ok15", "ok30"):
        print(h, "  ".join(f"{k}: AUC {v['auc']:.3f} missed@45% {v['missed45']:.3f}" for k, v in res[h].items()), flush=True)
    out = a.out or a.dataset
    json.dump(res, open(os.path.join(out, "_stack_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
