"""Least-squares fit of the ellipsoid model and a period scan.

Each photometric block (observatory/filter or one relative lightcurve) has a free
multiplicative scale, solved analytically inside the residual function. The free
parameters are pole (lambda, beta), rotation phase phi0, two axis ratios and the
three phase-function parameters. For each trial period the fit is started from
several pole directions (DH2026 used ten) and the lowest chi^2 is kept.
"""
import multiprocessing as _mp
import sys as _sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import predict

LOG_D_MIN, LOG_D_MAX = np.log(0.005), np.log(1.0)
LOWER = np.array([-720.0, -90.0, -1e5, -8.0, -8.0, 0.0, LOG_D_MIN, -3.0])
UPPER = np.array([720.0, 90.0, 1e5, 1.6, 1.6, 3.0, LOG_D_MAX, 3.0])


@dataclass
class FitResult:
    period_h: float
    lam: float
    beta: float
    phi0: float
    a_over_b: float
    b_over_c: float
    A0: float
    D: float
    k: float
    chi2: float
    npts: int

    @property
    def chi2_red(self):
        return self.chi2 / max(self.npts - 8, 1)

    def params(self):
        return dict(lam=self.lam, beta=self.beta, phi0=self.phi0, a_over_b=self.a_over_b,
                    b_over_c=self.b_over_c, A0=self.A0, D=self.D, k=self.k)


def _unpack(x):
    lam, beta, phi0, u, v, A0, lnD, k = x
    return dict(lam=lam, beta=beta, phi0=phi0, b_over_c=1.0 + np.exp(u),
                a_over_b=1.0 + np.exp(v), A0=A0, D=np.exp(lnD), k=k)


def _pack(lam, beta, phi0, a_over_b, b_over_c, A0, D, k):
    return np.array([lam, beta, phi0, np.log(max(b_over_c - 1.0, 1e-3)),
                     np.log(max(a_over_b - 1.0, 1e-3)), A0, np.log(D), k])


def _residuals(x, lcs, period_h, fixed_phase):
    p = _unpack(x)
    if fixed_phase is not None:
        p.update(fixed_phase)
    m = predict(lcs, period_h=period_h, **p)
    sig = lcs.sigma * lcs.flux
    w = 1.0 / sig**2
    num = np.bincount(lcs.block, w * m * lcs.flux, lcs.nblock)
    den = np.bincount(lcs.block, w * m * m, lcs.nblock)
    scale = num / np.where(den > 0, den, 1.0)
    return (scale[lcs.block] * m - lcs.flux) / sig


def initial_poles(n):
    """n roughly uniform directions on the whole sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    beta = np.degrees(np.arcsin(1.0 - 2.0 * i / n))
    lam = np.degrees(np.pi * (1.0 + 5.0**0.5) * i) % 360.0
    return list(zip(lam, beta))


def fit_at_period(lcs, period_h, n_poles=10, phi0_starts=(0.0, 90.0), extra_starts=(),
                  fit_phase=True, max_nfev=200):
    """Best fit at a fixed period over a set of starting points. Returns FitResult."""
    fixed = None if fit_phase else dict(A0=0.0, D=0.1, k=0.0)
    starts = [_pack(l, b, f, 1.3, 1.1, 0.5, 0.1, -0.5)
              for l, b in initial_poles(n_poles) for f in phi0_starts]
    starts += [_pack(**s.params()) for s in extra_starts]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, LOWER + 1e-9, UPPER - 1e-9)
        r = least_squares(_residuals, x0, bounds=(LOWER, UPPER), args=(lcs, period_h, fixed),
                          method="trf", x_scale="jac", max_nfev=max_nfev)
        chi2 = float(np.sum(r.fun**2))
        if best is None or chi2 < best[0]:
            best = (chi2, r.x)
    p = _unpack(best[1])
    if fixed is not None:
        p.update(fixed)
    p["lam"] %= 360.0
    p["phi0"] %= 360.0
    return FitResult(period_h=period_h, chi2=best[0], npts=len(lcs.t), **p)


def period_grid(pmin_h, pmax_h, span_h, step_coef=0.5):
    """Trial periods with step dP = step_coef * P^2 / (2 T), uniform in frequency.

    step_coef=0.5 is our reading of the "0.5 dP" step quoted by Ďurech & Hanuš 2023
    for the ellipsoid scan, with dP = P^2/(2T) as in the DAMIT period_scan input.
    """
    df = step_coef / (2.0 * span_h)
    f = np.arange(1.0 / pmax_h, 1.0 / pmin_h + df, df)
    return np.sort(1.0 / f)


def _scan_chunk(args):
    lcs, periods, kw = args
    out, prev = [], None
    for P in periods:
        res = fit_at_period(lcs, P, extra_starts=() if prev is None else (prev,), **kw)
        out.append(res)
        prev = res
    return out


def _batch_starts(n_poles, phi0_starts):
    from .batch import NPAR
    rows = []
    for l, b in initial_poles(n_poles):
        for f in phi0_starts:
            rows.append([l, b, f, np.log(0.1), np.log(0.3), np.log(0.5), np.log(0.1), -0.5, 0.0])
    assert len(rows[0]) == NPAR
    return np.array(rows)


def _batch_chunk(args):
    from .batch import lm_batch
    lcs, periods, lo, hi, starts, n_iter = args
    S = len(starts)
    x0 = np.tile(starts, (len(periods), 1))
    x0[:, 8] = np.repeat(periods, S)
    x, chi2 = lm_batch(x0, lcs, np.repeat(lo, S), np.repeat(hi, S), n_iter=n_iter)
    chi2 = chi2.reshape(len(periods), S)
    best = chi2.argmin(1)
    xb = x.reshape(len(periods), S, -1)[np.arange(len(periods)), best]
    return xb[:, 8], chi2[np.arange(len(periods)), best], xb


def _grid(pmin_h, pmax_h, span_h, step_coef):
    periods = period_grid(pmin_h, pmax_h, span_h, step_coef)
    mid = np.sqrt(periods[1:] * periods[:-1])
    lo = np.concatenate([[periods[0]], mid])
    hi = np.concatenate([mid, [periods[-1]]])
    return periods, lo, hi


def _run_grid(lcs, periods, lo, hi, starts, n_iter, periods_per_chunk, workers, device):
    n = max(1, int(np.ceil(len(periods) / periods_per_chunk)))
    split = lambda a: np.array_split(a, n)
    if device == "gpu":
        from .batch import as_data, gpu_device
        data = as_data(lcs, gpu_device())
        out = [_batch_chunk((data, p, l, h, starts, n_iter))
               for p, l, h in zip(split(periods), split(lo), split(hi))]
    else:
        parts = [(lcs, p, l, h, starts, n_iter) for p, l, h in zip(split(periods), split(lo), split(hi))]
        if workers > 1:
            # fork (Linux) avoids re-importing __main__, so the scan also works from scripts
            ctx = _mp.get_context("fork") if _sys.platform.startswith("linux") else None
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                out = list(ex.map(_batch_chunk, parts))
        else:
            out = list(map(_batch_chunk, parts))
    return (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]),
            np.vstack([o[2] for o in out]))


def scan_periods_batch(lcs, pmin_h, pmax_h, step_coef=0.5, n_poles=10, phi0_starts=(0.0,),
                       periods_per_chunk=32, workers=1, n_iter=30, device="cpu",
                       two_stage=False, coarse_poles=4, coarse_iter=12, keep_frac=0.03):
    """Period scan. Each trial period is a starting value; the period is then free within
    its grid interval. device="gpu" runs the batches with cupy in float32 (chunks run
    sequentially, workers ignored; use a large periods_per_chunk, e.g. 1024).

    two_stage=True: a coarse pass (coarse_poles starts, coarse_iter iterations) over the
    whole grid, then the full fit only for the keep_frac grid points with the lowest
    coarse chi^2. Unrefined points keep their coarse chi^2 (an upper bound).

    Returns dict with arrays period_h (fitted), chi2, x (n, 9 internal), npts, refined.
    """
    periods, lo, hi = _grid(pmin_h, pmax_h, lcs.span_h, step_coef)
    run = lambda sel, poles, iters: _run_grid(lcs, periods[sel], lo[sel], hi[sel],
                                              _batch_starts(poles, phi0_starts), iters,
                                              periods_per_chunk, workers, device)
    allsel = np.arange(len(periods))
    if not two_stage:
        P, c, x = run(allsel, n_poles, n_iter)
        return dict(period_h=P, chi2=c, x=x, npts=len(lcs.t), refined=np.ones(len(P), bool))
    P, c, x = run(allsel, coarse_poles, coarse_iter)
    k = max(1, int(np.ceil(keep_frac * len(periods))))
    sel = np.sort(np.argsort(c)[:k])
    P2, c2, x2 = run(sel, n_poles, n_iter)
    better = c2 < c[sel]
    P[sel[better]], c[sel[better]], x[sel[better]] = P2[better], c2[better], x2[better]
    refined = np.zeros(len(P), bool)
    refined[sel] = True
    return dict(period_h=P, chi2=c, x=x, npts=len(lcs.t), refined=refined)


def batch_result(x, chi2, npts):
    """Convert one row of internal batch parameters to a FitResult."""
    from .batch import _clip
    x = _clip(np.asarray(x, float)[None])[0]
    return FitResult(period_h=float(x[8]), lam=float(x[0] % 360), beta=float(x[1]),
                     phi0=float(x[2] % 360), b_over_c=float(1 + np.exp(x[3])),
                     a_over_b=float(1 + np.exp(x[4])), A0=float(np.exp(x[5])),
                     D=float(np.exp(x[6])), k=float(x[7]), chi2=float(chi2), npts=npts)


def scan_periods(lcs, pmin_h, pmax_h, step_coef=0.5, workers=1, chunks=None, **kw):
    """Reference scan with scipy (slow); each chunk warm-starts from its previous period."""
    periods = period_grid(pmin_h, pmax_h, lcs.span_h, step_coef)
    nchunk = chunks or max(workers, 1)
    parts = [(lcs, p, kw) for p in np.array_split(periods, nchunk) if len(p)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = [r for part in ex.map(_scan_chunk, parts) for r in part]
    else:
        results = [r for part in map(_scan_chunk, parts) for r in part]
    return results


# ---------------------------------------------------------------- reliability tests
def best_of_scan(scan):
    j = int(np.argmin(scan["chi2"]))
    return batch_result(scan["x"][j], scan["chi2"][j], scan["npts"])


def uniqueness(scan, exclude_rel=0.01):
    """chi2 of the best period vs the best period outside +-exclude_rel of it.

    Returns dict(best_P, chi2_best, P_second, chi2_second, ratio, threshold, unique).
    threshold = 1 + 0.5 * sqrt(2 / nu) is the chi^2 rise we treat as significant
    (half a standard deviation of a chi^2 with nu degrees of freedom, relative);
    this is our choice, not a value quoted by DH2026.
    """
    P, c = scan["period_h"], scan["chi2"]
    j = int(np.argmin(c))
    far = np.abs(P / P[j] - 1.0) > exclude_rel
    k = np.flatnonzero(far)[np.argmin(c[far])] if far.any() else j
    nu = max(scan["npts"] - 9, 1)
    thr = 1.0 + 0.5 * np.sqrt(2.0 / nu)
    if not far.any():                       # scan window too narrow to judge
        return dict(best_P=float(P[j]), chi2_best=float(c[j]), P_second=None, chi2_second=None,
                    ratio=None, threshold=float(thr), unique=None)
    ratio = float(c[k] / c[j])
    return dict(best_P=float(P[j]), chi2_best=float(c[j]), P_second=float(P[k]),
                chi2_second=float(c[k]), ratio=ratio, threshold=float(thr), unique=bool(ratio > thr))


def bootstrap_lcs(lcs, rng):
    """Resample every block with replacement (DH2026 Sect. 3.2)."""
    from .data import LightcurveSet
    idx = np.concatenate([rng.choice(np.flatnonzero(lcs.block == j), np.sum(lcs.block == j), replace=True)
                          for j in range(lcs.nblock)])
    idx.sort()
    return LightcurveSet(lcs.t[idx], lcs.flux[idx], lcs.block[idx], lcs.e_ecl[idx], lcs.s_ecl[idx],
                         lcs.sigma[idx])


def bootstrap_stability(lcs, best, n_boot=10, seed=0, scan_kw=None, p_tol=0.01,
                        p_rsd_max=5e-4, ab_rsd_max=0.20):
    """Repeat the period scan on n_boot resampled datasets and apply the DH2026 criteria.

    DH2026: all bootstrap best periods within 1 % of the original, relative std of the
    periods < 0.05 % and relative std of a/b < 20 %. scan_kw must contain pmin_h, pmax_h.
    """
    rng = np.random.default_rng(seed)
    scan_kw = dict(scan_kw or {})
    res = []
    for _ in range(n_boot):
        sc = scan_periods_batch(bootstrap_lcs(lcs, rng), **scan_kw)
        res.append(best_of_scan(sc))
    P = np.array([r.period_h for r in res])
    ab = np.array([r.a_over_b for r in res])
    same = np.abs(P / best.period_h - 1.0) < p_tol
    out = dict(periods=P.tolist(), a_over_b=ab.tolist(), n_same=int(same.sum()),
               p_rsd=float(P.std() / P.mean()), ab_rsd=float(ab.std() / ab.mean()))
    out["stable"] = bool(same.all() and out["p_rsd"] < p_rsd_max and out["ab_rsd"] < ab_rsd_max)
    return out
