"""Triaxial-ellipsoid lightcurve inversion for sparse asteroid photometry.

Shape: geometrically scattering triaxial ellipsoid with semiaxes a >= b >= c = 1,
rotating about its shortest (z) axis. Disk-integrated brightness is the projected
area of the part of the surface that is both lit and visible, which has a closed
form (the result used by Ostro & Connelly 1984; derived in ``model.py``).
"""
from .geometry import ecl_to_body, pole_vector
from .model import ellipsoid_brightness, phase_function, predict
from .data import LightcurveSet, read_damit_lc
from .fit import fit_at_period, scan_periods, FitResult

__all__ = [
    "ecl_to_body", "pole_vector", "ellipsoid_brightness", "phase_function", "predict",
    "LightcurveSet", "read_damit_lc", "fit_at_period", "scan_periods", "FitResult",
]
