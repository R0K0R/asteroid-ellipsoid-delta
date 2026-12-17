import numpy as np
import pytest

from ellinv.batch import fold, lm_batch, residual_batch
from ellinv.fit import _batch_starts, batch_result, fit_at_period, scan_periods_batch
from ellinv.geometry import pole_vector
from ellinv.synth import synthetic_survey

TRUTH = dict(lam=120.0, beta=45.0, period_h=7.3456, phi0=30.0, a_over_b=1.5, b_over_c=1.2,
             A0=0.5, D=0.1, k=-0.5)


@pytest.fixture(scope="module")
def lcs():
    return synthetic_survey(TRUTH, n_points=300, sigma_mag=0.03, seed=3)


def pole_err(lam, beta):
    return np.degrees(np.arccos(np.clip(pole_vector(lam, beta) @ pole_vector(TRUTH["lam"], TRUTH["beta"]), -1, 1)))


def test_scipy_reference_recovers_truth(lcs):
    r = fit_at_period(lcs, TRUTH["period_h"])
    assert r.chi2_red < 1.3
    assert pole_err(r.lam, r.beta) < 3.0
    assert r.a_over_b == pytest.approx(1.5, abs=0.05)
    assert r.b_over_c == pytest.approx(1.2, abs=0.05)


def test_batch_matches_scipy_at_fixed_period(lcs):
    ref = fit_at_period(lcs, TRUTH["period_h"])
    x0 = _batch_starts(10, (0.0, 90.0))
    x0[:, 8] = TRUTH["period_h"]
    x, chi2 = lm_batch(x0, lcs)                    # period fixed
    assert chi2.min() == pytest.approx(ref.chi2, rel=1e-3)


def test_fold_preserves_chi2(lcs):
    x = _batch_starts(4, (0.0,))
    x[:, 8] = TRUTH["period_h"]
    x[:, 1] += 100.0                               # push beta past the pole
    r1 = residual_batch(x, lcs)
    r2 = residual_batch(fold(x), lcs)
    np.testing.assert_allclose((r1**2).sum(1), (r2**2).sum(1), rtol=1e-9)


def test_scan_finds_true_period(lcs):
    out = scan_periods_batch(lcs, 7.340, 7.350, n_poles=6, n_iter=25)
    j = out["chi2"].argmin()
    r = batch_result(out["x"][j], out["chi2"][j], out["npts"])
    assert r.period_h == pytest.approx(TRUTH["period_h"], abs=2e-5)
    assert pole_err(r.lam, r.beta) < 3.0
    assert r.chi2_red < 1.3


def test_analytic_jacobian_matches_central_difference(lcs):
    from ellinv.batch import residual_jac
    x = _batch_starts(4, (0.0,)); x[:, 8] = 7.3; x[:, 3] = np.log(0.2); x[:, 4] = np.log(0.4)
    _, J = residual_jac(x, lcs)
    h = [1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-8]
    for j in range(9):
        xp, xm = x.copy(), x.copy(); xp[:, j] += h[j]; xm[:, j] -= h[j]
        fd = (residual_batch(xp, lcs) - residual_batch(xm, lcs)) / (2 * h[j])
        assert np.abs(J[:, j] - fd).max() < 1e-5 * np.abs(fd).max()


def test_uniqueness_and_bootstrap(lcs):
    from ellinv.fit import best_of_scan, bootstrap_stability, uniqueness
    kw = dict(pmin_h=7.340, pmax_h=7.350, n_poles=6, n_iter=25)
    sc = scan_periods_batch(lcs, **kw)
    u = uniqueness(sc, exclude_rel=1e-4)
    assert u["unique"] and u["best_P"] == pytest.approx(TRUTH["period_h"], abs=2e-5)
    bs = bootstrap_stability(lcs, best_of_scan(sc), n_boot=2, scan_kw=kw)
    assert bs["n_same"] == 2 and bs["stable"]


def test_float32_path_matches_float64(lcs):
    """The GPU code path (float32, phase reduced in float64) run on numpy."""
    from ellinv.batch import Device
    x0 = _batch_starts(10, (0.0,))
    x0[:, 8] = TRUTH["period_h"]
    P = x0[:, 8]
    x64, c64 = lm_batch(x0, lcs, P - 1e-4, P + 1e-4, n_iter=30)
    x32, c32 = lm_batch(x0, lcs, P - 1e-4, P + 1e-4, n_iter=30, dev=Device(np, np.float32))
    assert c32.min() == pytest.approx(c64.min(), rel=1e-3)
    i, j = c64.argmin(), c32.argmin()
    assert x32[j, 8] == pytest.approx(x64[i, 8], abs=2e-6)
    assert pole_err(x32[j, 0], x32[j, 1]) < 3.0


def test_two_stage_scan_matches_full(lcs):
    kw = dict(pmin_h=7.30, pmax_h=7.40, n_poles=6, n_iter=25)
    full = scan_periods_batch(lcs, **kw)
    two = scan_periods_batch(lcs, two_stage=True, keep_frac=0.05, **kw)
    jf, jt = full["chi2"].argmin(), two["chi2"].argmin()
    assert two["period_h"][jt] == pytest.approx(full["period_h"][jf], abs=2e-5)
    assert two["chi2"][jt] == pytest.approx(full["chi2"][jf], rel=1e-3)


def test_pole_features_on_clean_synthetic(lcs):
    from ellinv.dataset import pole_features
    f = pole_features(lcs, TRUTH["period_h"])
    assert f["pole_n_clusters"] >= 1 and f["sense_ambiguous"] in (0, 1)
    assert f["mirror_ratio"] >= 0.99            # the refit near the mirror cannot beat the minimum by much
    assert f["beta_spread"] < 30.0              # clean data: accepted solutions agree on latitude
