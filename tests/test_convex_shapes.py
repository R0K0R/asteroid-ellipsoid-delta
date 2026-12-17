import numpy as np
import pytest

from ellinv.convex_shapes import axis_ratios, inertia


def ellipsoid_mesh(a, b, c, n=60):
    th = np.linspace(0, np.pi, n + 1); ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    pts = [(0, 0, c)]
    for t in th[1:-1]:
        for p in ph:
            pts.append((a * np.sin(t) * np.cos(p), b * np.sin(t) * np.sin(p), c * np.cos(t)))
    pts.append((0, 0, -c))
    v = np.array(pts); m = 2 * n; f = []
    for j in range(m):
        f.append((0, 1 + j, 1 + (j + 1) % m))
    for r in range(n - 2):
        for j in range(m):
            p0 = 1 + r * m + j; p1 = 1 + r * m + (j + 1) % m
            q0 = p0 + m; q1 = p1 + m
            f += [(p0, q0, q1), (p0, q1, p1)]
    last = len(v) - 1; base = 1 + (n - 2) * m
    for j in range(m):
        f.append((last, base + (j + 1) % m, base + j))
    f = np.array(f)
    # orient outward
    cen = v[f].mean(1); nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = np.einsum("ij,ij->i", cen, nrm) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f


def test_ellipsoid_axis_ratios_and_volume():
    a, b, c = 2.0, 1.4, 1.0
    v, f = ellipsoid_mesh(a, b, c)
    V, _ = inertia(v, f)
    assert V == pytest.approx(4 / 3 * np.pi * a * b * c, rel=5e-3)
    ab, bc = axis_ratios(v, f)
    assert ab == pytest.approx(a / b, rel=5e-3) and bc == pytest.approx(b / c, rel=5e-3)


def test_translation_invariant():
    v, f = ellipsoid_mesh(1.8, 1.2, 1.0, n=30)
    assert axis_ratios(v + np.array([0.3, -0.2, 0.5]), f) == pytest.approx(axis_ratios(v, f), rel=1e-9)
