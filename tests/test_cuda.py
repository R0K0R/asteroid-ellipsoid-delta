"""Fused CUDA kernel vs the reference numpy implementation (skipped without a GPU)."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:                                   # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from ellinv import cuda
from ellinv.batch import lm_batch, residual_jac
from ellinv.fit import _batch_starts, best_of_scan, scan_periods_batch
from ellinv.synth import synthetic_survey

T1 = dict(lam=120.0, beta=45.0, period_h=7.3456, phi0=30.0, a_over_b=1.5, b_over_c=1.2, A0=0.5, D=0.1, k=-0.5)
T2 = dict(lam=300.0, beta=-60.0, period_h=5.123, phi0=10.0, a_over_b=1.3, b_over_c=1.1, A0=0.3, D=0.15, k=-0.4)


@pytest.fixture(scope="module")
def two():
    return [synthetic_survey(T1, n_points=300, sigma_mag=0.03, seed=3, n_blocks=3),
            synthetic_survey(T2, n_points=450, sigma_mag=0.05, seed=7, n_blocks=5)]


def test_normal_equations_match_reference(two):
    packed = cuda.Packed(two)
    for a, lcs in enumerate(two):
        x = _batch_starts(8, (0.0, 90.0))
        x[:, 8] = (T1, T2)[a]["period_h"] * 1.0003
        x[:, 3] = np.log(0.2); x[:, 4] = np.log(0.4)
        r, J = residual_jac(x, lcs)                         # float64 numpy reference
        JTJ_ref = np.einsum("bpn,bqn->bpq", J, J)
        g_ref = np.einsum("bpn,bn->bp", J, r)
        acc = cp.asnumpy(cuda.accumulate(packed, x, np.full(len(x), a)))
        JTJ, g, chi2 = (cp.asnumpy(v) for v in cuda._unpack_normal(cp.asarray(acc), cp))
        np.testing.assert_allclose(chi2, (r**2).sum(1), rtol=2e-3)
        scale = np.abs(JTJ_ref).max(axis=(1, 2))[:, None, None]
        assert np.max(np.abs(JTJ - JTJ_ref) / scale) < 2e-3
        assert np.max(np.abs(g - g_ref) / np.abs(g_ref).max(1, keepdims=True)) < 5e-3
        chi_only = cp.asnumpy(cuda.accumulate(packed, x, np.full(len(x), a), want_jac=False))[:, 54]
        np.testing.assert_allclose(chi_only, chi2, rtol=1e-5)
        one = cp.asnumpy(cuda.accumulate(packed, x, np.full(len(x), a), want_jac="jac1"))   # single pass
        J1, g1, _ = (cp.asnumpy(v) for v in cuda._unpack_normal(cp.asarray(one), cp))
        assert np.max(np.abs(J1 - JTJ_ref) / scale) < 5e-3
        assert np.max(np.abs(g1 - g_ref) / np.abs(g_ref).max(1, keepdims=True)) < 2e-2


def test_lm_fused_matches_lm_batch(two):
    packed = cuda.Packed(two)
    lcs = two[0]
    x0 = _batch_starts(10, (0.0,)); x0[:, 8] = T1["period_h"]
    P = x0[:, 8]
    xr, cr = lm_batch(x0, lcs, P - 1e-4, P + 1e-4, n_iter=30)
    xf, cf = cuda.lm_fused(packed, x0, np.zeros(len(x0), int), P - 1e-4, P + 1e-4, n_iter=30)
    assert cf.min() == pytest.approx(cr.min(), rel=2e-3)
    assert xf[cf.argmin(), 8] == pytest.approx(xr[cr.argmin(), 8], abs=2e-6)


def test_scan_many_recovers_both(two):
    scans = cuda.scan_many(two, 3.0, 10.0)
    for sc, T, lcs in zip(scans, (T1, T2), two):
        b = best_of_scan(sc)
        assert b.period_h == pytest.approx(T["period_h"], rel=2e-5)
        assert b.chi2_red < 1.5


def test_screen_true_period_and_pole_is_good(two):
    """At the true period, the best grid pole's coarse chi^2 should be near noise level and
    far below the chi^2 at a random wrong period."""
    packed = cuda.Packed(two)
    chi_t, _ = cuda.screen(packed, np.array([0]), np.array([T1["period_h"]]), n_poles=32, n_iter=4)
    chi_w, _ = cuda.screen(packed, np.array([0]), np.array([T1["period_h"] * 1.137]), n_poles=32, n_iter=4)
    _, _, chi_full, _ = cuda.screen(packed, np.array([0]), np.array([T1["period_h"]]), n_poles=32, n_iter=4, full=True)
    assert chi_full.min() == pytest.approx(chi_t.min())
    n = len(two[0].t)
    assert chi_t.min() < 3.0 * n
    assert chi_w.min() > 2.0 * chi_t.min()


def test_scan_many_screen_recovers_both(two):
    scans = cuda.scan_many(two, 3.0, 10.0, coarse="screen")
    for sc, T in zip(scans, (T1, T2)):
        b = best_of_scan(sc)
        assert b.period_h == pytest.approx(T["period_h"], rel=2e-5)
        assert b.chi2_red < 1.5


def test_pole_features_gpu_matches_cpu(two):
    from ellinv.dataset import pole_features
    gpu = cuda.pole_features_many(two, np.array([T1["period_h"], T2["period_h"]]))
    for lcs, T, g in zip(two, (T1, T2), gpu):
        c = pole_features(lcs, T["period_h"])
        assert g["pole_n_clusters"] == c["pole_n_clusters"] and g["sense_ambiguous"] == c["sense_ambiguous"]
        assert g["mirror_ratio"] == pytest.approx(c["mirror_ratio"], rel=1e-2)
        assert g["beta_spread"] == pytest.approx(c["beta_spread"], abs=2.0)
