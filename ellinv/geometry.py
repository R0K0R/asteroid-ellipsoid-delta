"""Ecliptic-to-body-frame rotation in the Kaasalainen/DAMIT convention.

r_body = R_z(phi) R_y(90deg - beta) R_z(lambda) r_ecl, with passive rotations and
phi = phi0 + 2*pi*(t - t0)/P. The spin axis (lambda, beta) maps to +z.
"""
import numpy as np

DEG = np.pi / 180.0


def pole_vector(lam_deg, beta_deg):
    lam, beta = lam_deg * DEG, beta_deg * DEG
    return np.array([np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)])


def _rz(angle):
    """Passive rotation about z; angle may be an array (returns (..., 3, 3))."""
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([np.stack([c, s, z], -1), np.stack([-s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _ry(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def ecl_to_body(vec_ecl, t, lam_deg, beta_deg, period_h, phi0_deg, t0):
    """Rotate ecliptic vectors (N, 3) observed at JD times t (N,) into the body frame."""
    fixed = _ry((90.0 - beta_deg) * DEG) @ _rz(lam_deg * DEG)
    v = vec_ecl @ fixed.T  # spin frame, pole along z
    phi = phi0_deg * DEG + 2.0 * np.pi * (np.asarray(t) - t0) * 24.0 / period_h
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)
