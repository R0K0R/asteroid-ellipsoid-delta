"""Batched Levenberg-Marquardt: many (period, starting point) problems solved at once.

scipy's least_squares spends most of its time in per-call Python overhead for
problems this small (9 parameters, hundreds of points). Here every trial period x
starting point is one row of a batch and the model is evaluated for the whole
batch at once. The Jacobian is analytic (``model_jac``), including the derivative
of the per-block scale (variable projection); a batched forward difference is kept
as ``jac="fd"`` for checking.

The same code runs on numpy (CPU) or cupy (GPU): pass ``Device(xp=cupy,
dtype=cupy.float32)``. In float32 mode the rotation phase is computed in float64
and reduced mod 2*pi before the cast (it reaches ~1e5 rad over a decade), the
model and Jacobian are float32, and the 9x9 normal equations are solved in
float64. Consumer GPUs run float64 at 1/32-1/64 speed, hence float32.

Parameters are unconstrained internally:
  x = [lam, beta, phi0, u, v, q, lnD, k, P]
  b/c = 1 + exp(u), a/b = 1 + exp(v), A0 = exp(q), D = exp(lnD); P in hours,
  free within [p_lo, p_hi] of its grid interval as in the Kaasalainen period scan.
u, v, q, lnD, k are clipped to sane ranges; beta outside [-90, 90] is folded back.
"""
from dataclasses import dataclass

import numpy as np

DEG = np.pi / 180.0
CLIP = {3: (-8.0, 1.6), 4: (-8.0, 1.6), 5: (-8.0, 1.1), 6: (np.log(0.005), 0.0), 7: (-3.0, 3.0)}
NPAR = 9


@dataclass
class Device:
    xp: object = np
    dtype: object = np.float64


CPU = Device()


def gpu_device(dtype="float32"):
    import cupy
    return Device(xp=cupy, dtype=getattr(cupy, dtype))


class _Data:
    """Photometry arrays on the chosen device and in the chosen dtype."""

    def __init__(self, lcs, dev):
        xp, dt = dev.xp, dev.dtype
        self.xp, self.dtype = xp, dt
        hours = (lcs.t - lcs.t0) * 24.0
        self.tt64 = xp.asarray(hours, dtype=xp.float64)
        self.tt = xp.asarray(hours, dtype=dt)
        self.e = xp.asarray(lcs.e_ecl, dtype=dt)
        self.s = xp.asarray(lcs.s_ecl, dtype=dt)
        self.alpha = xp.asarray(lcs.alpha, dtype=dt)
        self.flux = xp.asarray(lcs.flux, dtype=dt)
        sig = lcs.sigma * lcs.flux
        self.sig = xp.asarray(sig, dtype=dt)
        self.w = xp.asarray(1.0 / sig**2, dtype=dt)
        oh = np.zeros((len(lcs.t), lcs.nblock))
        oh[np.arange(len(lcs.t)), lcs.block] = 1.0
        self.onehot = xp.asarray(oh, dtype=dt)
        self.span_h = float(lcs.span_h)
        self.n = len(lcs.t)


def as_data(lcs, dev=CPU):
    return lcs if isinstance(lcs, _Data) else _Data(lcs, dev)


def _clip(x, xp=np):
    x = x.copy()
    for j, (lo, hi) in CLIP.items():
        x[..., j] = xp.clip(x[..., j], lo, hi)
    return x


def _phase(d, phi0, P):
    """Rotation phase (B, N): float64, reduced mod 2 pi, cast to the work dtype."""
    xp = d.xp
    phi = (phi0.astype(xp.float64)[:, None] * DEG
           + 2.0 * np.pi * d.tt64[None, :] / P.astype(xp.float64)[:, None])
    return xp.remainder(phi, 2.0 * np.pi).astype(d.dtype)


def _body_parts(vec, d, lam, beta, P, phi0):
    """Body-frame vector and derivatives w.r.t. lam, beta (per degree) and phi (per rad)."""
    xp = d.xp
    cl, sl = xp.cos(lam * DEG)[:, None], xp.sin(lam * DEG)[:, None]
    th = (90.0 - beta) * DEG
    ct, st = xp.cos(th)[:, None], xp.sin(th)[:, None]
    x, y, z = vec[:, 0], vec[:, 1], vec[:, 2]
    x1, y1 = cl * x + sl * y, -sl * x + cl * y
    x2, z2 = ct * x1 - st * z, st * x1 + ct * z
    phi = _phase(d, phi0, P)
    c, s = xp.cos(phi), xp.sin(phi)
    X, Y, Z = c * x2 + s * y1, -s * x2 + c * y1, z2
    d_phi = (Y, -X, xp.zeros_like(Z))
    d_lam = tuple(DEG * v for v in (c * ct * y1 - s * x1, -s * ct * y1 - c * x1, st * y1))
    d_beta = tuple(-DEG * v for v in (-c * z2, s * z2, x2))
    dphi_dP = -2.0 * np.pi * d.tt[None, :] / (P[:, None] ** 2)
    return (X, Y, Z), d_lam, d_beta, d_phi, dphi_dP


def _shape_phase(x, d):
    xp = d.xp
    eu, ev = xp.exp(x[:, 3]), xp.exp(x[:, 4])
    b = 1.0 + eu
    a = b * (1.0 + ev)
    return eu, ev, a, b, xp.exp(x[:, 5]), xp.exp(x[:, 6]), x[:, 7]


def model_batch(x, lcs, dev=CPU):
    """Intensity (B, N) for parameters x (B, 9)."""
    d = as_data(lcs, dev)
    xp = d.xp
    x = _clip(xp.asarray(x, dtype=d.dtype), xp)
    eu, ev, a, b, A0, D, k = _shape_phase(x, d)
    wa, wb = (1.0 / a**2)[:, None], (1.0 / b**2)[:, None]
    e = _body_parts(d.e, d, x[:, 0], x[:, 1], x[:, 8], x[:, 2])[0]
    s = _body_parts(d.s, d, x[:, 0], x[:, 1], x[:, 8], x[:, 2])[0]
    E = wa * e[0] ** 2 + wb * e[1] ** 2 + e[2] ** 2
    S = wa * s[0] ** 2 + wb * s[1] ** 2 + s[2] ** 2
    Xc = wa * e[0] * s[0] + wb * e[1] * s[1] + e[2] * s[2]
    L = 0.5 * np.pi * (a * b)[:, None] * (xp.sqrt(E * S) + Xc) / xp.sqrt(S)
    al = d.alpha[None, :]
    return L * (A0[:, None] * xp.exp(-al / D[:, None]) + k[:, None] * al + 1.0)


def model_jac(x, lcs, dev=CPU):
    """Model (B, N) and its derivatives (B, 9, N) w.r.t. the internal parameters."""
    d = as_data(lcs, dev)
    xp = d.xp
    xr = xp.asarray(x, dtype=d.dtype)
    x = _clip(xr, xp)
    lam, beta, phi0, P = x[:, 0], x[:, 1], x[:, 2], x[:, 8]
    eu, ev, a, b, A0, D, k = _shape_phase(x, d)
    wa, wb = (1.0 / a**2)[:, None], (1.0 / b**2)[:, None]
    e, e_l, e_b, e_p, dphi_dP = _body_parts(d.e, d, lam, beta, P, phi0)
    s, s_l, s_b, s_p, _ = _body_parts(d.s, d, lam, beta, P, phi0)
    E = wa * e[0] ** 2 + wb * e[1] ** 2 + e[2] ** 2
    S = wa * s[0] ** 2 + wb * s[1] ** 2 + s[2] ** 2
    Xc = wa * e[0] * s[0] + wb * e[1] * s[1] + e[2] * s[2]
    K = (0.5 * np.pi * a * b)[:, None]
    R, sqS = xp.sqrt(E * S), xp.sqrt(S)
    L = K * (R + Xc) / sqS
    LE = K * sqS / (2.0 * R)
    LX = K / sqS
    LS = K * (E / (2.0 * R * sqS) - (R + Xc) / (2.0 * S * sqS))
    W = (wa, wb, 1.0)

    def dL_rot(de, ds):
        dE = 2.0 * sum(W[i] * e[i] * de[i] for i in range(3))
        dS = 2.0 * sum(W[i] * s[i] * ds[i] for i in range(3))
        dX = sum(W[i] * (de[i] * s[i] + e[i] * ds[i]) for i in range(3))
        return LE * dE + LS * dS + LX * dX

    al = d.alpha[None, :]
    g = xp.exp(-al / D[:, None])
    f = A0[:, None] * g + k[:, None] * al + 1.0
    dL_phi = dL_rot(e_p, s_p)
    dL_wa = LE * e[0] ** 2 + LS * s[0] ** 2 + LX * e[0] * s[0]
    dL_wb = LE * e[1] ** 2 + LS * s[1] ** 2 + LX * e[1] * s[1]
    dL_a = L / a[:, None] - 2.0 * dL_wa / a[:, None] ** 3
    dL_b = L / b[:, None] - 2.0 * dL_wb / b[:, None] ** 3
    J = xp.empty((x.shape[0], NPAR, d.n), dtype=d.dtype)
    J[:, 0] = dL_rot(e_l, s_l) * f
    J[:, 1] = dL_rot(e_b, s_b) * f
    J[:, 2] = dL_phi * DEG * f
    J[:, 3] = (dL_a * ((1.0 + ev) * eu)[:, None] + dL_b * eu[:, None]) * f
    J[:, 4] = dL_a * (b * ev)[:, None] * f
    J[:, 5] = L * A0[:, None] * g
    J[:, 6] = L * A0[:, None] * g * al / D[:, None]
    J[:, 7] = L * al
    J[:, 8] = dL_phi * dphi_dP * f
    for j, (lo, hi) in CLIP.items():                       # zero gradient where clipped
        J[:, j] *= ((xr[:, j] >= lo) & (xr[:, j] <= hi))[:, None]
    return L * f, J


def _profile(m, d):
    num = (m * (d.w * d.flux)) @ d.onehot
    den = (m * m * d.w) @ d.onehot
    den = d.xp.where(den > 0, den, 1.0)
    return num / den, den


def residual_batch(x, lcs, dev=CPU):
    """Residuals (B, N) with the per-block scale profiled out."""
    d = as_data(lcs, dev)
    m = model_batch(x, d)
    sc, _ = _profile(m, d)
    return (m * (sc @ d.onehot.T) - d.flux) / d.sig


def residual_jac(x, lcs, dev=CPU):
    """Residuals (B, N) and Jacobian (B, 9, N) with the per-block scale profiled out."""
    d = as_data(lcs, dev)
    m, dm = model_jac(x, d)
    sc, den = _profile(m, d)
    dnum = (dm * (d.w * d.flux)) @ d.onehot
    dden = 2.0 * ((dm * (m * d.w)[:, None, :]) @ d.onehot)
    dsc = (dnum - sc[:, None, :] * dden) / den[:, None, :]
    scp = sc @ d.onehot.T
    r = (m * scp - d.flux) / d.sig
    J = (dm * scp[:, None, :] + (dsc @ d.onehot.T) * m[:, None, :]) / d.sig
    return r, J


def lm_batch(x0, lcs, p_lo=None, p_hi=None, n_iter=60, tol=1e-6, jac="analytic", dev=CPU):
    """Run LM on every row of x0 (B, 9). Period x[:, 8] stays within [p_lo, p_hi]
    (fixed if p_lo is None). Inputs/outputs are numpy; the work happens on dev.
    Returns x (folded, float64) and chi2."""
    d = as_data(lcs, dev)
    xp = d.xp
    B = x0.shape[0]
    x = _clip(xp.asarray(x0, dtype=xp.float64), xp)      # parameters stay float64
    free_p = p_lo is not None
    if free_p:
        p_lo, p_hi = xp.asarray(p_lo, dtype=xp.float64), xp.asarray(p_hi, dtype=xp.float64)
    npar = NPAR if free_p else NPAR - 1
    mu = xp.full(B, 1e-2)
    r = residual_batch(x, d)
    chi2 = xp.einsum("bn,bn->b", r, r).astype(xp.float64)
    active = xp.ones(B, bool)
    eye = xp.eye(npar)
    base = xp.asarray([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.0])
    for _ in range(n_iter):
        idx = xp.flatnonzero(active)
        if idx.size == 0:
            break
        xa, ra = x[idx], r[idx]
        if jac == "analytic":
            J = residual_jac(xa, d)[1][:, :npar]
        else:
            steps = xp.tile(base, (idx.size, 1))
            steps[:, 8] = 1e-3 * xa[:, 8] ** 2 / (2 * np.pi * d.span_h)
            steps = steps[:, :npar]
            xq = xp.repeat(xa[:, None, :], npar, 1)
            xq[:, :, :npar] += steps[:, :, None] * eye[None]
            rp = residual_batch(xq.reshape(-1, NPAR), d)
            J = (rp.reshape(idx.size, npar, -1) - ra[:, None, :]) / steps[:, :, None].astype(d.dtype)
        JTJ = xp.einsum("bpn,bqn->bpq", J, J).astype(xp.float64)
        g = xp.einsum("bpn,bn->bp", J, ra).astype(xp.float64)
        dg = xp.einsum("bpp->bp", JTJ) + 1e-30
        A = JTJ + mu[idx, None, None] * (dg[:, :, None] * eye[None])
        dx = -xp.linalg.solve(A, g[..., None])[..., 0]
        xn = xa.copy()
        xn[:, :npar] += dx
        xn = _clip(xn, xp)
        if free_p:
            xn[:, 8] = xp.clip(xn[:, 8], p_lo[idx], p_hi[idx])
        rn = residual_batch(xn, d)
        cn = xp.einsum("bn,bn->b", rn, rn).astype(xp.float64)
        better = cn < chi2[idx]
        gain = (chi2[idx] - cn) / xp.maximum(chi2[idx], 1e-300)
        ib = idx[better]
        x[ib], r[ib], chi2[ib] = xn[better], rn[better], cn[better]
        mu[ib] = xp.maximum(mu[ib] / 3.0, 1e-7)
        mu[idx[~better]] *= 4.0
        done = (better & (gain < tol)) | (mu[idx] > 1e8)
        active[idx[done]] = False
    x = fold(x, xp)
    if xp is not np:
        x, chi2 = xp.asnumpy(x), xp.asnumpy(chi2)
    return x, chi2


def fold(x, xp=np):
    """Map beta outside [-90, 90] to the equivalent (lam + 180, 180 - beta, phi0 + 180)."""
    x = x.copy()
    beta = ((x[:, 1] + 90.0) % 360.0) - 90.0
    flip = beta > 90.0
    x[:, 1] = xp.where(flip, 180.0 - beta, beta)
    x[:, 0] = xp.where(flip, x[:, 0] + 180.0, x[:, 0]) % 360.0
    x[:, 2] = xp.where(flip, x[:, 2] + 180.0, x[:, 2]) % 360.0
    return x
