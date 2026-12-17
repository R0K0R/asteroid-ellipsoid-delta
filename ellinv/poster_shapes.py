"""Shaded renders of the shapes in poster figure 1 (transparent PNGs, placed by the LibreOffice macro).

    nix-shell --run "python -m ellinv.poster_shapes"

Writes figures/poster_lo/shape_{ellipsoid,convex,deformed}.png. The ellipsoid uses the 9327
ellipsoid solution (a/b 1.95, b/c 1.26); the convex model is DH2026 model_9327_1.tri (body frame,
z = spin axis); the deformed body is a qualitative ellipsoid with low-order bumps.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures/poster_lo"
LIGHT = np.array([-0.55, -0.8, 0.6])
ELEV, TILT = 10.0, 0.17


def read_tri(path):
    tok = open(path).read().split()
    nv, nf = int(tok[0]), int(tok[1])
    v = np.array(tok[2:2 + 3 * nv], float).reshape(nv, 3)
    f = np.array(tok[2 + 3 * nv:2 + 3 * nv + 3 * nf], int).reshape(nf, 3) - 1
    return v, f


def ellipsoid(a, b, c, bumps=False, nl=120, nm=240):
    th = np.linspace(0, np.pi, nl + 1)[:, None]
    ph = np.linspace(0, 2 * np.pi, nm, endpoint=False)[None, :]
    r = np.ones_like(th * ph)
    if bumps:
        s = np.sin(th)
        r = 1 + 0.11 * s ** 2 * np.cos(3 * ph + 0.5) + 0.08 * s ** 2 * np.sin(2 * ph + 1.2) \
            + 0.04 * s ** 3 * np.cos(4 * ph + 0.3)
    v = np.stack([a * r * np.sin(th) * np.cos(ph), b * r * np.sin(th) * np.sin(ph),
                  c * r * np.cos(th) * np.ones_like(ph)], -1).reshape(-1, 3)
    f = []
    for i in range(nl):
        for j in range(nm):
            p0, p1 = i * nm + j, i * nm + (j + 1) % nm
            q0, q1 = (i + 1) * nm + j, (i + 1) * nm + (j + 1) % nm
            f += [[p0, q0, q1], [p0, q1, p1]]
    return v, np.array(f)


def widest_azimuth(v):
    best, az = -1, 0.0
    for a in np.arange(0, np.pi, 0.02):
        x = v[:, 0] * np.cos(a) - v[:, 1] * np.sin(a)
        if np.ptp(x) > best:
            best, az = np.ptp(x), a
    return az + 0.35


def render(v, f, path, flat_edges=False):
    """Orthographic view from -y after turning the body to its widest azimuth and tilting by ELEV;
    back faces culled, painter's order, flat Lambert shading."""
    from matplotlib.collections import PolyCollection
    az = widest_azimuth(v)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    t = np.radians(ELEV)
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    v = v @ rz.T @ rx.T
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n[np.einsum("ij,ij->i", n, tri.mean(1)) < 0] *= -1
    vis = n[:, 1] < 0
    tri, n = tri[vis], n[vis]
    order = np.argsort(-tri[:, :, 1].mean(1))
    tri, n = tri[order], n[order]
    L = LIGHT / np.linalg.norm(LIGHT)
    g = np.clip(0.3 + 0.66 * np.clip(n @ L, 0, None), 0, 1)
    col = np.stack([g, g, g], 1)
    fig = plt.figure(figsize=(8, 8), dpi=400)
    ax = fig.add_axes([0, 0, 1, 1])
    ec = col
    ax.add_collection(PolyCollection(tri[:, :, [0, 2]], facecolors=col, edgecolors=ec,
                                     linewidths=0.25 if flat_edges else 0.4, antialiased=True))
    m = np.abs(v).max() * 1.02
    ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_aspect("equal"); ax.set_axis_off()
    fig.savefig(path, transparent=True)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    render(*ellipsoid(1.95 * 1.26, 1.26, 1.0), f"{OUT}/shape_ellipsoid.png")
    render(*ellipsoid(1.95 * 1.26, 1.26, 1.0, bumps=True), f"{OUT}/shape_deformed.png")
    render(*read_tri("figures/poster_data/model_9327_1.tri"), f"{OUT}/shape_convex.png", flat_edges=True)


if __name__ == "__main__":
    main()
