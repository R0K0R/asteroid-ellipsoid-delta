"""Synthetic sparse survey geometry for tests and demos (circular coplanar-ish orbits)."""
import numpy as np

from .data import LightcurveSet
from .model import predict


def survey_geometry(n_points, years=6.0, a_au=2.7, inc_deg=10.0, node_deg=40.0,
                    min_elong_deg=100.0, seed=0, t_start=2458000.5):
    """Random epochs with the asteroid far enough from the Sun to be observed.

    Returns JD, asteroid->Sun and asteroid->Earth ecliptic vectors (AU).
    Light-time is ignored (the epochs are taken as already corrected).
    """
    rng = np.random.default_rng(seed)
    t_all = t_start + np.sort(rng.uniform(0.0, years * 365.25, 40 * n_points))
    n_e, n_a = 2 * np.pi / 365.25, 2 * np.pi / (365.25 * a_au**1.5)
    earth = np.stack([np.cos(n_e * (t_all - t_start)), np.sin(n_e * (t_all - t_start)),
                      np.zeros_like(t_all)], -1)
    u = n_a * (t_all - t_start) + 1.0
    inc, node = np.radians(inc_deg), np.radians(node_deg)
    x, y = a_au * np.cos(u), a_au * np.sin(u)
    ast = np.stack([x * np.cos(node) - y * np.cos(inc) * np.sin(node),
                    x * np.sin(node) + y * np.cos(inc) * np.cos(node),
                    y * np.sin(inc)], -1)
    to_sun, to_earth = -ast, earth - ast
    geo = -to_earth
    elong = np.degrees(np.arccos(np.einsum("ij,ij->i", geo, -earth) /
                                 (np.linalg.norm(geo, axis=1) * np.linalg.norm(earth, axis=1))))
    ok = np.flatnonzero(elong > min_elong_deg)
    pick = np.sort(rng.choice(ok, size=min(n_points, len(ok)), replace=False))
    return t_all[pick], to_sun[pick], to_earth[pick]


def synthetic_survey(truth, n_points=300, n_blocks=3, sigma_mag=0.05, seed=0, **geo_kw):
    """Sparse photometry of an ellipsoid with random per-block offsets and Gaussian noise."""
    rng = np.random.default_rng(seed + 1)
    t, sun, obs = survey_geometry(n_points, seed=seed, **geo_kw)
    block = rng.integers(0, n_blocks, len(t))
    lcs = LightcurveSet.from_arrays(t, np.ones_like(t), block, sun, obs, sigma_mag)
    model = predict(lcs, **truth)
    offsets = 10 ** (-0.4 * rng.normal(0, 0.3, n_blocks))
    noise = 10 ** (-0.4 * rng.normal(0, sigma_mag, len(t)))
    lcs.flux = model * offsets[block] * noise
    return lcs
