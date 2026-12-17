"""Analytic brightness of a geometrically scattering triaxial ellipsoid.

Derivation. Write the ellipsoid as x = M y with M = diag(a, b, c) and |y| = 1.
The outward normal at x is parallel to A x with A = M^-2, so the point is visible
(lit) when y . M^-1 e > 0 (y . M^-1 s > 0): on the unit sphere the visible and lit
regions are hemispheres about e' = M^-1 e and s' = M^-1 s. The vector area element
maps as n dA = det(M) M^-T n_y dA_y, hence the projected area seen from e is

    L = abc |e'| * Int_{lit & visible on sphere} (n_y . e'/|e'|) dA_y
      = abc |e'| * (pi/2) (1 + cos alpha'),   cos alpha' = e'.s' / (|e'||s'|),

using the unit-sphere result (pi/2)(1 + cos alpha) for the projected lit area at
phase angle alpha. Equivalently L = (pi abc / 2) (sqrt(eAe sAs) + eAs) / sqrt(sAs).
"Geometric scattering" here means the scattered intensity is proportional to the
projected area, i.e. the facet law S = mu for mu > 0 and mu0 > 0.
"""
import numpy as np

from .geometry import ecl_to_body


def ellipsoid_brightness(e_body, s_body, a, b, c=1.0):
    """Projected lit-and-visible area. e_body, s_body: (N, 3) unit vectors to observer and Sun."""
    w = np.array([1.0 / a**2, 1.0 / b**2, 1.0 / c**2])
    eAe = np.einsum("ij,j,ij->i", e_body, w, e_body)
    sAs = np.einsum("ij,j,ij->i", s_body, w, s_body)
    eAs = np.einsum("ij,j,ij->i", e_body, w, s_body)
    return 0.5 * np.pi * a * b * c * (np.sqrt(eAe * sAs) + eAs) / np.sqrt(sAs)


def phase_function(alpha_rad, A0, D, k):
    """Kaasalainen et al. (2001) linear-exponential phase function."""
    return A0 * np.exp(-alpha_rad / D) + k * alpha_rad + 1.0


def predict(lcs, lam, beta, period_h, phi0, a_over_b, b_over_c, A0=0.0, D=0.1, k=0.0):
    """Model intensity (up to a per-block scale) for every point of a LightcurveSet."""
    b = b_over_c
    a = a_over_b * b
    e = ecl_to_body(lcs.e_ecl, lcs.t, lam, beta, period_h, phi0, lcs.t0)
    s = ecl_to_body(lcs.s_ecl, lcs.t, lam, beta, period_h, phi0, lcs.t0)
    return ellipsoid_brightness(e, s, a, b) * phase_function(lcs.alpha, A0, D, k)
