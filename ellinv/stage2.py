"""Second-stage features: how well-determined and how adequate is the ellipsoid solution.

Computed from each asteroid's saved points (aux/<n>.npz, no downloads) on the GPU:

  1. full 9-parameter solution x* rebuilt at the record's period and pole (8 starts:
     pole and mirror pole x 4 rotation phases), checked against the record's chi2;
  2. Fisher information at x*: covariance = (J^T J)^-1 * chi2_red, giving the expected
     sigma of lambda (times cos beta), beta, P, a/b, b/c, their correlations and the
     condition number;
  3. resampling stability: 10 bootstrap replicates (Poisson point weights) and one
     jackknife replicate per survey block (block weight ~0, up to 8 largest blocks),
     each refitted locally from x* and from its mirror pole; spread of the replicate
     poles / periods / a/b and how often the mirror side wins;
  4. pole chi2 map: ell_screen chi2 at the best period on 64 grid poles, summarised
     rotation-invariantly (minimum relative chi2 in 20-degree rings around the pole of
     x*, near the mirror pole, area below 2/5/10 %, number of separated minima);
  5. per-point residuals of x* (normalised), the observer/Sun aspect cosines, and
     residual-structure features (trend with aspect, with phase angle, per block).

Outputs: <dataset>/feat2/<n>.json (features, prefix s2_) and <dataset>/aux2/<n>.npz
(per-point residual tokens, in the order of aux/<n>.npz).

    python -m ellinv.stage2 runs/full_merged --batch 32
"""
import argparse
import glob
import json
import os
import time

import numpy as np

N_BOOT, N_JACK, MAP_POLES = 10, 8, 64
RINGS = np.arange(0, 181, 20)


def lcs_from_aux(path):
    from .data import LightcurveSet
    d = np.load(path)
    return LightcurveSet(d["t"].astype(np.float64), d["flux"].astype(np.float64), d["block"].astype(int),
                         d["e"].astype(np.float64), d["s"].astype(np.float64), d["sigma"].astype(np.float64))


def reweighted(lcs, c):
    """Same data with point weights c (sigma / sqrt(c)); c ~ 0 removes a point."""
    from .data import LightcurveSet
    return LightcurveSet(lcs.t, lcs.flux, lcs.block, lcs.e_ecl, lcs.s_ecl,
                         lcs.sigma / np.sqrt(np.maximum(c, 1e-6)))


def _angle(l1, b1, l2, b2):
    from .geometry import pole_vector
    l1, b1, l2, b2 = np.broadcast_arrays(*(np.asarray(v, float) for v in (l1, b1, l2, b2)))
    v1, v2 = pole_vector(l1, b1), pole_vector(l2, b2)
    out = np.degrees(np.arccos(np.clip((v1 * v2).sum(0), -1, 1)))
    return float(out) if out.ndim == 0 else out


def p_window(P, span_h):
    """Local period freedom: half the scan step 0.5 P^2 / (2T)."""
    d = 0.25 * P**2 / (2.0 * span_h)
    return P - d, P + d


def starts_for(rec, phis=(0.0, 90.0, 180.0, 270.0)):
    from .fit import _batch_starts
    e = rec["ell"]
    base = _batch_starts(1, (0.0,))[0]
    rows = []
    for lam in (e["lam"], (e["lam"] + 180.0) % 360.0):
        for f in phis:
            x = base.copy()
            x[0], x[1], x[2] = lam, e["beta"], f
            x[3], x[4] = np.log(max(e["b_over_c"] - 1.0, 1e-3)), np.log(max(e["a_over_b"] - 1.0, 1e-3))
            x[8] = e["period_h"]
            rows.append(x)
    return np.array(rows)


def refit(lcs_list, recs):
    """x* (A, 9) and chi2 (A,) from 8 starts per asteroid."""
    from .cuda import Packed, lm_fused
    packed = Packed(lcs_list)
    X0 = np.concatenate([starts_for(r) for r in recs])
    S = len(X0) // len(recs)
    aid = np.repeat(np.arange(len(recs)), S)
    lo, hi = zip(*[p_window(r["ell"]["period_h"], l.span_h) for r, l in zip(recs, lcs_list)])
    x, c = lm_fused(packed, X0, aid, np.repeat(lo, S), np.repeat(hi, S), n_iter=60)
    x, c = x.reshape(len(recs), S, -1), c.reshape(len(recs), S)
    k = c.argmin(1)
    return x[np.arange(len(recs)), k], c[np.arange(len(recs)), k], packed


def fisher(packed, xs, chi2, npts, nblk):
    import cupy as cp
    from .cuda import _unpack_normal, accumulate
    JTJ, _, _ = _unpack_normal(accumulate(packed, xs, np.arange(len(xs)), want_jac=True), cp)
    JTJ = cp.asnumpy(JTJ)
    out = []
    for a in range(len(xs)):
        H = JTJ[a]
        d = np.sqrt(np.maximum(np.diag(H), 1e-300))
        Hn = H / np.outer(d, d)
        try:
            ev = np.linalg.eigvalsh(Hn)
            cond = float(np.log10(max(ev[-1], 1e-300) / max(ev[0], 1e-300)))
            C = np.linalg.pinv(Hn, rcond=1e-10) / np.outer(d, d)
        except np.linalg.LinAlgError:
            out.append({}); continue
        dof = max(npts[a] - 9 - nblk[a], 1)
        C = C * max(chi2[a] / dof, 1e-6)
        s = np.sqrt(np.maximum(np.diag(C), 0.0))
        x = xs[a]
        ab, bc = 1.0 + np.exp(x[4]), 1.0 + np.exp(x[3])
        with np.errstate(over="ignore", invalid="ignore"):
            cor = np.nan_to_num(C / np.maximum(np.outer(s, s), 1e-300), nan=0.0, posinf=1.0, neginf=-1.0)
        lg = lambda v: float(np.log10(max(v, 1e-12)))
        out.append(dict(s2_sig_lam_cosb=lg(s[0] * np.cos(np.radians(x[1]))), s2_sig_beta=lg(s[1]),
                        s2_sig_P_rel=lg(s[8] / x[8]), s2_sig_ab=lg(s[4] * (ab - 1.0)),
                        s2_sig_bc=lg(s[3] * (bc - 1.0)), s2_sig_phi0=lg(s[2]),
                        s2_cor_lam_beta=float(cor[0, 1]), s2_cor_beta_P=float(cor[1, 8]),
                        s2_cor_beta_ab=float(cor[1, 4]), s2_cor_lam_P=float(cor[0, 8]),
                        s2_fisher_logcond=cond))
    return out


def resample_stability(lcs_list, recs, xs, seed=0):
    """Bootstrap and jackknife local refits from x* and its mirror."""
    from .cuda import Packed, lm_fused
    rng = np.random.default_rng(seed)
    reps, owner, kind = [], [], []
    for a, l in enumerate(lcs_list):
        for _ in range(N_BOOT):
            reps.append(reweighted(l, rng.poisson(1.0, len(l.t)).astype(float))); owner.append(a); kind.append(0)
        if l.nblock >= 2:
            big = np.argsort(-np.bincount(l.block, minlength=l.nblock))[:N_JACK]
            for j in big:
                reps.append(reweighted(l, np.where(l.block == j, 0.0, 1.0))); owner.append(a); kind.append(1)
    owner, kind = np.array(owner), np.array(kind)
    packed = Packed(reps)
    X0 = []
    for a in owner:
        x = xs[a].copy(); xm = x.copy(); xm[0] = (xm[0] + 180.0) % 360.0
        X0 += [x, xm]
    X0 = np.array(X0)
    aid = np.repeat(np.arange(len(reps)), 2)
    lo, hi = zip(*[p_window(xs[a][8], lcs_list[a].span_h) for a in owner])
    x, c = lm_fused(packed, X0, aid, np.repeat(lo, 2), np.repeat(hi, 2), n_iter=40)
    x, c = x.reshape(len(reps), 2, -1), c.reshape(len(reps), 2)
    out = []
    for a in range(len(lcs_list)):
        f = {}
        for kk, name in ((0, "boot"), (1, "jack")):
            m = (owner == a) & (kind == kk)
            if not m.any():
                continue
            xb = x[m][np.arange(m.sum()), c[m].argmin(1)]
            d = _angle(xb[:, 0], xb[:, 1], xs[a][0], xs[a][1])
            mirror_win = np.mean(c[m][:, 1] < c[m][:, 0])
            ratio = np.maximum(c[m].max(1), 1e-30) / np.maximum(c[m].min(1), 1e-30)
            ab = 1.0 + np.exp(xb[:, 4])
            f.update({f"s2_{name}_pole_med": float(np.median(d)), f"s2_{name}_pole_max": float(d.max()),
                      f"s2_{name}_mirror_win": float(mirror_win),
                      f"s2_{name}_mirror_ratio_med": float(np.median(ratio)),
                      f"s2_{name}_beta_std": float(xb[:, 1].std()),
                      f"s2_{name}_P_rsd": float(np.log10(max(xb[:, 8].std() / xs[a][8], 1e-12))),
                      f"s2_{name}_ab_rsd": float(ab.std() / ab.mean())})
        out.append(f)
    return out


def pole_map(packed, xs):
    """Rotation-invariant summary of the chi2 over 64 fixed poles at the best period."""
    from .cuda import pole_grid, screen
    A = len(xs)
    _, _, chi, _ = screen(packed, np.arange(A), xs[:, 8], n_poles=MAP_POLES, n_iter=4, full=True)
    glam, gbeta = pole_grid(MAP_POLES)
    from .geometry import pole_vector
    G = pole_vector(glam, gbeta).T                                     # (64, 3)
    nb = np.argsort(-(G @ G.T), 1)[:, 1:7]                             # 6 nearest grid neighbours
    out = []
    for a in range(A):
        rel = chi[a] / max(chi[a].min(), 1e-30) - 1.0
        d = _angle(glam, gbeta, xs[a][0], xs[a][1])
        dm = _angle(glam, gbeta, xs[a][0] + 180.0, xs[a][1])
        f = {}
        for r0, r1 in zip(RINGS[:-1], RINGS[1:]):
            m = (d >= r0) & (d < r1)
            f[f"s2_map_ring_{r0}_{r1}"] = float(np.log10(rel[m].min() + 1e-4)) if m.any() else np.nan
        near_m = dm < 30
        f["s2_map_mirror"] = float(np.log10(rel[near_m].min() + 1e-4)) if near_m.any() else np.nan
        far = d > 40
        f["s2_map_second"] = float(np.log10(rel[far].min() + 1e-4)) if far.any() else np.nan
        for th in (0.02, 0.05, 0.10):
            f[f"s2_map_area_{int(th * 100)}"] = float(np.mean(rel < th))
        locmin = np.array([rel[g] <= rel[nb[g]].min() for g in range(MAP_POLES)])
        f["s2_map_nmin_10"] = int(np.sum(locmin & (rel < 0.10)))
        f["s2_map_best_grid_dist"] = float(d[rel.argmin()])
        out.append(f)
    return out


def residual_tokens(lcs, x):
    """Normalised residuals of x* per point, aspect cosines, and residual-structure features."""
    from .fit import _residuals
    from .geometry import pole_vector
    xf = np.array([x[0], x[1], x[2], x[3], x[4], np.exp(x[5]), x[6], x[7]])
    r = _residuals(xf, lcs, x[8], None)
    pv = pole_vector(x[0], x[1])
    ce, cs = lcs.e_ecl @ pv, lcs.s_ecl @ pv
    n = len(r)
    f = dict(s2_res_rms=float(np.sqrt(np.mean(r**2))),
             s2_res_kurt=float(np.mean(r**4) / max(np.mean(r**2) ** 2, 1e-12)),
             s2_res_frac3=float(np.mean(np.abs(r) > 3)))

    def trend(v, nb=6):
        q = np.quantile(v, np.linspace(0, 1, nb + 1))
        idx = np.clip(np.searchsorted(q, v, side="right") - 1, 0, nb - 1)
        mu = np.array([r[idx == k].mean() if np.any(idx == k) else 0.0 for k in range(nb)])
        cnt = np.bincount(idx, minlength=nb)
        return float(np.sqrt(np.sum(cnt * mu**2) / n))           # rms of bin means, weighted
    f["s2_res_trend_aspect"] = trend(np.abs(ce))
    f["s2_res_trend_alpha"] = trend(lcs.alpha)
    f["s2_res_trend_time"] = trend(lcs.t)
    bm = [abs(r[lcs.block == j].mean()) * np.sqrt(np.sum(lcs.block == j)) for j in range(lcs.nblock)
          if np.any(lcs.block == j)]
    f["s2_res_block_max"] = float(max(bm))
    o = np.lexsort((lcs.t, lcs.block))                           # lag-1 autocorrelation within blocks
    ro, bo = r[o], lcs.block[o]
    same = bo[1:] == bo[:-1]
    f["s2_res_ac1"] = float(np.mean(ro[1:][same] * ro[:-1][same]) / max(np.mean(r**2), 1e-12)) if same.any() else 0.0
    return f, dict(res=r.astype(np.float32), cos_e=ce.astype(np.float32), cos_s=cs.astype(np.float32))


def process(numbers, recs, path, out):
    lcs = [lcs_from_aux(os.path.join(path, "aux", f"{n}.npz")) for n in numbers]
    xs, chi2, packed = refit(lcs, recs)
    npts = np.array([len(l.t) for l in lcs]); nblk = np.array([l.nblock for l in lcs])
    F = fisher(packed, xs, chi2, npts, nblk)
    R = resample_stability(lcs, recs, xs)
    M = pole_map(packed, xs)
    for a, (n, rec) in enumerate(zip(numbers, recs)):
        fr, tok = residual_tokens(lcs[a], xs[a])
        f = {**F[a], **R[a], **M[a], **fr}
        e = rec["ell"]
        f["s2_refit_chi_ratio"] = float(chi2[a] / max(npts[a] - 9 - nblk[a], 1) / max(e["chi2_red"], 1e-12))
        f["s2_refit_pole_shift"] = float(_angle(xs[a][0], xs[a][1], e["lam"], e["beta"]))
        np.savez_compressed(os.path.join(out, "aux2", f"{n}.npz"), **tok)
        json.dump(dict(number=int(n), x=xs[a].tolist(), features=f),
                  open(os.path.join(out, "feat2", f"{n}.json"), "w"), default=float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: this worker takes every n-th asteroid")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.dataset, "feat2"), exist_ok=True)
    os.makedirs(os.path.join(a.dataset, "aux2"), exist_ok=True)
    todo = []
    for p in sorted(glob.glob(os.path.join(a.dataset, "[0-9]*.json"))):
        n = int(os.path.basename(p)[:-5])
        if os.path.exists(os.path.join(a.dataset, "feat2", f"{n}.json")):
            continue
        if not os.path.exists(os.path.join(a.dataset, "aux", f"{n}.npz")):
            continue
        r = json.load(open(p))
        if r.get("status") == "ok" and "period_h" in r.get("ell", {}):
            todo.append((n, r))
    if a.limit:
        todo = todo[:a.limit]
    # group asteroids of similar size together (fewer padded threads idle per batch)
    todo.sort(key=lambda t: t[1]["features"].get("n_points", 0))
    si, sn = (int(v) for v in a.shard.split("/"))
    todo = todo[si::sn]
    t0, done = time.time(), 0
    for b0 in range(0, len(todo), a.batch):
        chunk = todo[b0:b0 + a.batch]
        try:
            process([n for n, _ in chunk], [r for _, r in chunk], a.dataset, a.dataset)
        except Exception as e:                                       # isolate a bad asteroid
            print("batch failed, retrying one by one:", type(e).__name__, str(e)[:200], flush=True)
            for n, r in chunk:
                try:
                    process([n], [r], a.dataset, a.dataset)
                except Exception as e2:
                    print(f"  {n}: {type(e2).__name__}: {str(e2)[:200]}", flush=True)
        done += len(chunk)
        el = time.time() - t0
        print(f"[{done}/{len(todo)}] {el / done:.2f} s/asteroid, ETA {(len(todo) - done) * el / done / 60:.0f} min",
              flush=True)


if __name__ == "__main__":
    main()
