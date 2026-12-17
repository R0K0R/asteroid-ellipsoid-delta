"""Δ-model plumbing on fake records with a planted signal (no inversion needed)."""
import json

import numpy as np

from ellinv import dataset, learn


def test_labels_mirror_and_period_classes():
    conv = dict(P=8.0, poles=[(100.0, 40.0)])
    same = dataset.labels(conv, dict(period_h=8.001, lam=280.0, beta=40.0))
    assert same["P_class"] == "same" and same["pole_dist"] > 90 and same["pole_dist_mirror"] < 1e-6
    assert dataset.labels(conv, dict(period_h=16.0, lam=100, beta=40))["P_class"] == "double"
    assert dataset.labels(conv, dict(period_h=4.0, lam=100, beta=40))["P_class"] == "half"
    assert dataset.labels(conv, dict(period_h=9.3, lam=100, beta=40))["P_class"] == "other"
    assert dataset.labels(conv, dict(period_h=8.02, lam=100, beta=40))["P_class"] == "near"
    assert dataset.labels(conv, dict(period_h=8.0, lam=100, beta=-50))["sense_flip"]
    assert not dataset.labels(conv, dict(period_h=8.0, lam=100, beta=10))["sense_flip"]


def test_read_dh2026_two_poles(tmp_path):
    hdr = "ast P lambda beta " + " ".join(f"c{i}" for i in range(23))
    row1 = "5000 4.478623 28.8 -40.3 " + " ".join(["0.1"] * 23)
    row2 = "213.0 -27.0 " + " ".join(["0.1"] * 23)
    p = tmp_path / "s.txt"
    p.write_text("\n".join([hdr, row1, row2]) + "\n")
    cat = dataset.read_dh2026(p)
    assert cat[5000]["P"] == 4.478623 and cat[5000]["poles"] == [(28.8, -40.3), (213.0, -27.0)]


def test_cross_validation_finds_planted_signal(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(200):
        npts = float(rng.uniform(100, 2000))
        ok = rng.random() < 1 / (1 + np.exp(-(npts - 800) / 150))      # more data -> agreement
        beta_e = float(rng.uniform(-80, 80))
        rec = dict(number=i, status="ok",
                   features=dict(n_points=npts, uniq_ratio=float(rng.normal(1.1, 0.05)),
                                 span_yr=float(rng.uniform(3, 10)), a_over_b=float(rng.uniform(1, 2)),
                                 n_apparitions=3, noise=float(rng.normal()), beta_ell=beta_e),
                   ell=dict(beta=beta_e),
                   labels=dict(P_class="same" if ok else "other", pole_dist=5.0, pole_dist_mirror=5.0,
                               dbeta=0.3 * beta_e + float(rng.normal(0, 3)), dP_rel=1e-5))
        (tmp_path / f"{i}.json").write_text(json.dumps(rec))
    recs, nfail = learn.load_records(tmp_path)
    names, X, y, aux = learn.to_arrays(recs)
    res, _ = learn.cross_validate(names, X, y, aux)
    assert res["model_auc"] > 0.75 and res["rule_auc"] > 0.75
    assert res["rules_chosen"][0][0] == "n_points"
    assert res["beta_rmse_corrected"] < 0.6 * res["beta_rmse_ellipsoid"]     # Δ-learning helps
