"""Check the ecliptic -> body rotation (incl. phi0, t0) against a published DAMIT model.

DAMIT model 102 of (2) Pallas (Hanuš et al. 2017; files in data/damit/102): its
convex shape, spin (lambda, beta, P, JD0, phi0) and the 61 dense lightcurves it was
fitted to. With our rotation convention and DAMIT's scattering law
S = mu mu0 (1/(mu + mu0) + c) the model must reproduce the lightcurves; a wrong
phi0 or rotation sense must not.
"""
import os

import numpy as np
import pytest

from ellinv.data import read_damit_lc
from ellinv.geometry import ecl_to_body

D = os.path.join(os.path.dirname(__file__), "..", "data", "damit", "102")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(D, "shape.obj")), reason="DAMIT files missing")


def load_model():
    v, f = [], []
    for line in open(os.path.join(D, "shape.obj")):
        p = line.split()
        if p and p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p and p[0] == "f":
            f.append([int(x.split("/")[0]) - 1 for x in p[1:4]])
    v, f = np.array(v), np.array(f)
    n = 0.5 * np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])   # area-weighted normals
    sp = open(os.path.join(D, "spin.txt")).read().split()
    lam, beta, P, jd0, phi0, c = (float(x) for x in sp[:6])
    return n, dict(lam=lam, beta=beta, P=P, jd0=jd0, phi0=phi0, c=c)


def facet_brightness(nA, e, s, c):
    area = np.linalg.norm(nA, axis=1)
    nh = nA / area[:, None]
    mu, mu0 = e @ nh.T, s @ nh.T
    ok = (mu > 0) & (mu0 > 0)
    S = np.where(ok, mu * mu0 * (1.0 / np.where(ok, mu + mu0, 1.0) + c), 0.0)
    return S @ area


def lc_rms(lcs, nA, sp, phi0_offset=0.0, sense=1.0):
    P = sense * sp["P"]
    e = ecl_to_body(lcs.e_ecl, lcs.t, sp["lam"], sp["beta"], P, sp["phi0"] + phi0_offset, sp["jd0"])
    s = ecl_to_body(lcs.s_ecl, lcs.t, sp["lam"], sp["beta"], P, sp["phi0"] + phi0_offset, sp["jd0"])
    m = facet_brightness(nA, e, s, sp["c"])
    rel = []
    for j in range(lcs.nblock):
        k = lcs.block == j
        sc = np.sum(m[k] * lcs.flux[k]) / np.sum(m[k] ** 2)
        rel.append(sc * m[k] / lcs.flux[k] - 1.0)
    return float(np.sqrt(np.mean(np.concatenate(rel) ** 2)))


def test_rotation_convention_reproduces_damit_lightcurves():
    nA, sp = load_model()
    lcs = read_damit_lc(os.path.join(D, "lc.txt"))
    good = lc_rms(lcs, nA, sp)
    assert good < 0.025                                   # about 0.02 mag
    # the phi0 sweep is minimal at DAMIT's own phi0 ...
    offs = np.arange(-180.0, 180.0, 2.5)
    rms = np.array([lc_rms(lcs, nA, sp, off) for off in offs])
    assert abs(offs[np.argmin(rms)]) <= 2.5
    # ... and clearly worse far from it or with the opposite rotation sense
    assert rms[np.abs(offs) >= 45.0].min() > 1.5 * good
    assert lc_rms(lcs, nA, sp, 0.0, sense=-1.0) > 1.5 * good
