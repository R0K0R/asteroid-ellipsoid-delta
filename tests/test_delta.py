import numpy as np
import pytest
from ellinv import delta


def test_cdf_uniform_and_point_mass():
    Q = delta.QUANTS[None, :] * 10.0                      # quantiles of U(0, 10)
    assert delta.cdf(Q, np.array([5.0]))[0] == pytest.approx(0.5)
    assert delta.cdf(Q, np.array([2.5]))[0] == pytest.approx(0.25)
    assert delta.cdf(Q, np.array([-1.0]))[0] == pytest.approx(0.01)
    assert delta.cdf(Q, np.array([11.0]))[0] == pytest.approx(0.99)
    Z = np.zeros((1, len(delta.QUANTS)))                  # point mass at 0
    assert delta.prob_within(Z, 1e-3)[0] > 0.95


def test_prob_within_normal():
    from scipy.stats import norm
    Q = norm.ppf(delta.QUANTS)[None, :] * 2.0
    p = delta.prob_within(Q, 2.0)[0]
    assert p == pytest.approx(0.683, abs=0.02)


def test_recal_fixes_overconfident():
    rng = np.random.default_rng(0)
    from scipy.stats import norm
    y = rng.normal(0, 1.5, 4000)
    Q = np.tile(norm.ppf(delta.QUANTS) * 1.0, (4000, 1))   # predicted sd 1, true sd 1.5 (beyond ~2x the outer quantiles saturate)
    r = delta.Recal().fit(Q, y)
    u = r(delta.cdf(Q, y))
    assert np.mean((u > 0.1) & (u < 0.9)) == pytest.approx(0.8, abs=0.03)


def test_targets():
    rec = dict(conv=dict(P=6.0, poles=[(10.0, 40.0), (190.0, 35.0)]),
               ell=dict(period_h=6.0, lam=185.0, beta=30.0, a_over_b=1.3))
    d = delta.delta_targets(rec, 1.5)
    assert d["dlogP"] == pytest.approx(0.0)
    assert d["dlam"] == pytest.approx(5.0) and d["dbeta"] == pytest.approx(5.0)
    assert d["dab"] == pytest.approx(0.2)
    assert d["dpole_mirror"] <= d["dpole"]


def test_hist_cdf():
    H = np.zeros((1, len(delta.EDGES) - 1)); H[0, 3] = 0.5; H[0, -1] = 0.5   # half in 7.5-10, half period-fail
    assert delta.hist_cdf(H, 7.5)[0] == pytest.approx(0.0)
    assert delta.hist_cdf(H, 8.75)[0] == pytest.approx(0.25)
    assert delta.hist_cdf(H, 30.0)[0] == pytest.approx(0.5)
    assert delta.hist_label(np.array([0.0, 9.0, 180.0]))[2] == len(delta.EDGES) - 2
