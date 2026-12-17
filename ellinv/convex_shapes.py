"""Axis ratios of the DH2026 convex shape models (Zenodo shape_models*.tar.gz).

Each `model_<number>_<k>.tri` file has "n_vertices n_facets", the vertex coordinates,
then 1-based vertex indices per triangular facet (anticlockwise seen from outside).
The inertia tensor of the homogeneous polyhedron is the sum over tetrahedra
(origin, v0, v1, v2); a/b and b/c follow from its principal moments I1 <= I2 <= I3 as in
Cibulková et al. 2016 (dynamically equivalent ellipsoid):

    a/b = sqrt((I3 - I1 + I2) / (I3 + I1 - I2)),  b/c = sqrt((I1 - I2 + I3) / (I1 + I2 - I3))

    python -m ellinv.convex_shapes shape_models.tar.gz shape_models_partial.tar.gz -o convex_axes.csv
"""
import csv
import re
import sys
import tarfile

import numpy as np


def read_tri(text):
    tok = text.split()
    nv, nf = int(tok[0]), int(tok[1])
    v = np.array(tok[2:2 + 3 * nv], float).reshape(nv, 3)
    f = np.array(tok[2 + 3 * nv:2 + 3 * nv + 3 * nf], int).reshape(nf, 3) - 1
    return v, f


def inertia(v, f):
    """Volume and inertia tensor (about the centre of mass) of a closed polyhedron."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))           # 6 x signed tetra volume
    V = vol6.sum() / 6.0
    com = ((a + b + c) * vol6[:, None]).sum(0) / (24.0 * V)
    # covariance integral of each tetrahedron (origin, a, b, c): vol/20 (sum x x^T + s s^T)
    s = a + b + c
    C = (np.einsum("i,ij,ik->jk", vol6, a, a) + np.einsum("i,ij,ik->jk", vol6, b, b)
         + np.einsum("i,ij,ik->jk", vol6, c, c) + np.einsum("i,ij,ik->jk", vol6, s, s)) / 120.0
    C -= V * np.outer(com, com)
    I = np.trace(C) * np.eye(3) - C
    return V, I


def axis_ratios(v, f):
    _, I = inertia(v, f)
    I1, I2, I3 = np.sort(np.linalg.eigvalsh(I))
    ab = np.sqrt((I3 - I1 + I2) / (I3 + I1 - I2))
    bc = np.sqrt((I1 - I2 + I3) / (I1 + I2 - I3))
    return float(ab), float(bc)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("tars", nargs="+")
    ap.add_argument("-o", "--out", default="convex_axes.csv")
    a = ap.parse_args(argv)
    pat = re.compile(r"model_(\d+)_(\d+)\.tri$")
    with open(a.out, "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["number", "model", "partial", "a_over_b", "b_over_c"])
        for path in a.tars:
            partial = "partial" in path
            with tarfile.open(path) as tf:
                for m in tf:
                    g = pat.search(m.name)
                    if not g:
                        continue
                    v, f = read_tri(tf.extractfile(m).read().decode())
                    ab, bc = axis_ratios(v, f)
                    w.writerow([int(g.group(1)), int(g.group(2)), int(partial), f"{ab:.4f}", f"{bc:.4f}"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
