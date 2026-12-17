"""Photometry container and a reader for DAMIT ``lc.txt`` files.

DAMIT lc.txt: first line = number of lightcurves; each lightcurve starts with
"N_points calibrated_flag" and then N lines of
"JD(light-time corrected) intensity  x_sun y_sun z_sun  x_earth y_earth z_earth"
(asteroid-centric ecliptic vectors in AU). Relative (flag 0) and calibrated (1)
curves are both treated here as blocks with a free scale, as DH2026 does for
survey photometry from different observatories.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class LightcurveSet:
    t: np.ndarray        # JD, light-time corrected
    flux: np.ndarray     # relative intensity
    block: np.ndarray    # integer block index per point
    e_ecl: np.ndarray    # (N, 3) unit vectors asteroid -> observer, ecliptic J2000
    s_ecl: np.ndarray    # (N, 3) unit vectors asteroid -> Sun
    sigma: np.ndarray    # relative flux uncertainty per point (≈ 0.921 * sigma_mag)

    def __post_init__(self):
        self.e_ecl = self.e_ecl / np.linalg.norm(self.e_ecl, axis=1, keepdims=True)
        self.s_ecl = self.s_ecl / np.linalg.norm(self.s_ecl, axis=1, keepdims=True)
        self.alpha = np.arccos(np.clip(np.einsum("ij,ij->i", self.e_ecl, self.s_ecl), -1, 1))
        self.t0 = float(self.t.min())
        self.nblock = int(self.block.max()) + 1

    @property
    def span_h(self):
        return (self.t.max() - self.t.min()) * 24.0

    @classmethod
    def from_arrays(cls, t, flux, block, sun_vec, obs_vec, sigma_mag=0.05):
        t = np.asarray(t, float)
        sigma = np.broadcast_to(np.asarray(sigma_mag, float) * 0.4 * np.log(10.0), t.shape).copy()
        return cls(t, np.asarray(flux, float), np.asarray(block, int),
                   np.asarray(obs_vec, float), np.asarray(sun_vec, float), sigma)


def read_damit_lc(path, sigma_mag=0.02):
    tok = open(path).read().split()
    pos, nlc = 1, int(tok[0])
    cols, blocks = [], []
    for j in range(nlc):
        n = int(tok[pos]); pos += 2
        arr = np.array(tok[pos:pos + 8 * n], float).reshape(n, 8)
        pos += 8 * n
        cols.append(arr); blocks.append(np.full(n, j))
    a = np.vstack(cols)
    return LightcurveSet.from_arrays(a[:, 0], a[:, 1], np.concatenate(blocks),
                                     sun_vec=a[:, 2:5], obs_vec=a[:, 5:8], sigma_mag=sigma_mag)
