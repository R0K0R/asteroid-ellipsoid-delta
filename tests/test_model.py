import numpy as np
import pytest

from ellinv.geometry import ecl_to_body, pole_vector
from ellinv.model import ellipsoid_brightness


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def mesh_brightness(e, s, a, b, c, n_lat=600, n_lon=1200):
    """Facet sum of area * mu over lit and visible facets (S = mu law), fine UV mesh."""
    th = np.linspace(0, np.pi, n_lat + 1)
    ph = np.linspace(0, 2 * np.pi, n_lon + 1)
    T, P = np.meshgrid(th, ph, indexing="ij")
    X = np.stack([a * np.sin(T) * np.cos(P), b * np.sin(T) * np.sin(P), c * np.cos(T)], -1)
    p00, p10, p01, p11 = X[:-1, :-1], X[1:, :-1], X[:-1, 1:], X[1:, 1:]
    total = 0.0
    for A, B, C in ((p00, p10, p11), (p00, p11, p01)):
        nA = 0.5 * np.cross(B - A, C - A)          # area-weighted normal
        cen = (A + B + C) / 3.0
        nA *= np.sign(np.einsum("...i,...i", nA, cen))[..., None]  # outward
        mu, mu0 = nA @ e, nA @ s
        total += np.sum(np.where((mu > 0) & (mu0 > 0), mu, 0.0))
    return total


def test_pole_maps_to_z():
    for lam, beta in [(0, 90), (35, -12), (200, 45), (310, -80)]:
        z = ecl_to_body(pole_vector(lam, beta)[None], np.array([0.0]), lam, beta, 7.0, 33.0, 0.0)
        np.testing.assert_allclose(z[0], [0, 0, 1], atol=1e-12)


def test_rotation_period():
    v = np.array([[1.0, 0.0, 0.0]])
    r1 = ecl_to_body(v, np.array([0.0]), 10, 30, 6.0, 20, 0.0)
    r2 = ecl_to_body(v, np.array([6.0 / 24.0]), 10, 30, 6.0, 20, 0.0)
    np.testing.assert_allclose(r1, r2, atol=1e-12)


def test_sphere_phase_law():
    alphas = np.radians([0, 10, 45, 90, 150])
    e = np.tile([1.0, 0, 0], (len(alphas), 1))
    s = np.stack([np.cos(alphas), np.sin(alphas), 0 * alphas], -1)
    np.testing.assert_allclose(ellipsoid_brightness(e, s, 1, 1, 1),
                               0.5 * np.pi * (1 + np.cos(alphas)), rtol=1e-12)


def test_zero_phase_is_full_projected_area():
    rng = np.random.default_rng(1)
    e = unit(rng.normal(size=(20, 3)))
    a, b, c = 2.0, 1.4, 1.0
    full = np.pi * a * b * c * np.sqrt((e**2 / np.array([a, b, c])**2).sum(1))
    np.testing.assert_allclose(ellipsoid_brightness(e, e, a, b, c), full, rtol=1e-12)


@pytest.mark.parametrize("a,b,c", [(2.0, 1.4, 1.0), (1.3, 1.1, 1.0), (3.5, 1.2, 1.0)])
def test_matches_polyhedron(a, b, c):
    rng = np.random.default_rng(int(10 * a))
    for _ in range(4):
        e = unit(rng.normal(size=3))
        s = unit(e + rng.normal(scale=0.8, size=3))   # phase angles up to ~90 deg
        L = ellipsoid_brightness(e[None], s[None], a, b, c)[0]
        assert L == pytest.approx(mesh_brightness(e, s, a, b, c), rel=2e-3)
