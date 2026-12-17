"""Intermediate ("convex-lite") model: the ellipsoid plus a low-order convex deviation.

A convex body is represented by its Gaussian image: the facet area density over the
unit sphere of outward normals. Here

    log G(n) = log G_ell(n) + sum_k c_k B_k(n),      G_ell(n) = (abc)^2 / h(n)^4,
    h(n)^2 = a^2 n_x^2 + b^2 n_y^2 + c^2 n_z^2       (exact for the triaxial ellipsoid)

with B_k the 19 non-constant monomials of degree <= 3 in (n_x, n_y, n_z) (they span the
spherical harmonics up to l = 3), on F = 192 Fibonacci facets. Brightness

    L = f(alpha) * sum_f G(n_f) dω  S(mu_f, mu0_f),   S = mu mu0 (1/(mu + mu0) + 0.1)

(Lommel-Seeliger + 0.1 Lambert, the convex-inversion law), f(alpha) = 1 + A0 e^{-alpha/D}
+ k alpha with A0, D from the ellipsoid solution and k free, per-block scales by variable
projection. Parameters: pole, rotation phase, c (19), k; the period is fixed at the
ellipsoid period. Batched Adam on the GPU, 5 starts per asteroid (the ellipsoid solution
x* of stage2, and the mirror pole with 4 rotation phases).

Features (prefix s2_lite_): chi2 ratio lite / ellipsoid (same data, same code), pole
shift lite - ellipsoid, latitude change, whether a mirror start wins and the chi2 ratio
of the two sides, size of the shape correction.

    python -m ellinv.lite runs/full_merged          (after ellinv.stage2)
"""
import argparse
import glob
import json
import os
import time

import numpy as np

F_FACETS = 192
STEPS = 300


def facets(n=F_FACETS):
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z**2)
    ph = np.pi * (1.0 + 5.0**0.5) * i
    return np.column_stack([r * np.cos(ph), r * np.sin(ph), z])


def monomials(N):
    x, y, z = N[:, 0], N[:, 1], N[:, 2]
    cols = [x, y, z, x * x, y * y, x * y, x * z, y * z, z * z - 1.0 / 3.0,
            x**3, y**3, z**3, x * x * y, x * x * z, y * y * x, y * y * z, z * z * x, z * z * y, x * y * z]
    B = np.column_stack(cols)
    return B / B.std(0)


def _rot(torch, lam, beta, phi0, P, t, v):
    """DAMIT passive rotation of ecliptic vectors v (B, N, 3) into the body frame."""
    d = np.pi / 180.0
    cl, sl = torch.cos(lam * d)[:, None], torch.sin(lam * d)[:, None]
    th = (90.0 - beta) * d
    ct, st = torch.cos(th)[:, None], torch.sin(th)[:, None]
    x1 = cl * v[..., 0] + sl * v[..., 1]
    y1 = -sl * v[..., 0] + cl * v[..., 1]
    z1 = v[..., 2]
    x2 = ct * x1 - st * z1
    z2 = st * x1 + ct * z1
    ph = phi0[:, None] * d + 2.0 * np.pi * t * 24.0 / P[:, None]
    c, s = torch.cos(ph), torch.sin(ph)
    return torch.stack([c * x2 + s * y1, -s * x2 + c * y1, z2], -1)


def run_batch(items, device="cuda"):
    """items: list of (lcs, x*) -> per-asteroid feature dicts."""
    import torch
    A = len(items)
    S = 5
    Nmax = max(len(l.t) for l, _ in items)
    tt = np.zeros((A, Nmax)); E = np.zeros((A, Nmax, 3)); Sv = np.zeros((A, Nmax, 3))
    al = np.zeros((A, Nmax)); Fl = np.zeros((A, Nmax)); W = np.zeros((A, Nmax)); Bk = np.zeros((A, Nmax), int)
    for a, (l, _) in enumerate(items):
        n = len(l.t)
        tt[a, :n] = l.t - l.t0; E[a, :n] = l.e_ecl; Sv[a, :n] = l.s_ecl; al[a, :n] = l.alpha
        Fl[a, :n] = l.flux; W[a, :n] = 1.0 / (l.sigma * l.flux) ** 2; Bk[a, :n] = l.block
    rep = lambda arr: np.repeat(arr, S, 0)
    T = lambda arr, dt=torch.float32: torch.as_tensor(rep(arr), dtype=dt, device=device)
    tt_t, E_t, S_t, al_t, F_t, W_t = T(tt, torch.float64), T(E), T(Sv), T(al), T(Fl), T(W)
    B_t = torch.as_tensor(rep(Bk), device=device)
    NB = 16
    X = np.array([x for _, x in items])
    lam0 = np.repeat(X[:, 0], S); beta0 = np.repeat(X[:, 1], S); phi00 = np.repeat(X[:, 2], S)
    off = np.tile([0, 180, 180, 180, 180], A).astype(float)
    dphi = np.tile([0, 0, 90, 180, 270], A).astype(float)
    P = torch.as_tensor(np.repeat(X[:, 8], S), dtype=torch.float64, device=device)
    bc = 1.0 + np.exp(X[:, 3]); ab = 1.0 + np.exp(X[:, 4])
    a_ax, b_ax = np.repeat(ab * bc, S), np.repeat(bc, S)
    A0 = torch.as_tensor(np.repeat(np.exp(X[:, 5]), S), dtype=torch.float32, device=device)[:, None]
    Dd = torch.as_tensor(np.repeat(np.exp(X[:, 6]), S), dtype=torch.float32, device=device)[:, None]
    Nf = facets()
    h2 = (a_ax[:, None] ** 2 * Nf[None, :, 0] ** 2 + b_ax[:, None] ** 2 * Nf[None, :, 1] ** 2 + Nf[None, :, 2] ** 2)
    g_ell = torch.as_tensor(np.log((a_ax * b_ax)[:, None] ** 2 / h2**2) + np.log(4 * np.pi / F_FACETS),
                            dtype=torch.float32, device=device)                       # (BS, F)
    Nf_t = torch.as_tensor(Nf, dtype=torch.float32, device=device)
    Bm = torch.as_tensor(monomials(Nf), dtype=torch.float32, device=device)          # (F, 19)

    lam = torch.tensor(lam0 + off, dtype=torch.float32, device=device, requires_grad=True)
    beta = torch.tensor(beta0, dtype=torch.float32, device=device, requires_grad=True)
    phi0 = torch.tensor(phi00 + dphi, dtype=torch.float32, device=device, requires_grad=True)
    coef = torch.zeros((A * S, Bm.shape[1]), device=device, requires_grad=True)
    kk = torch.tensor(np.repeat(X[:, 7], S), dtype=torch.float32, device=device, requires_grad=True)

    def chi2(lam, beta, phi0, coef, kk, ellipsoid=False):
        e = _rot(torch, lam.double(), beta.double(), phi0.double(), P, tt_t, E_t.double()).float()
        s = _rot(torch, lam.double(), beta.double(), phi0.double(), P, tt_t, S_t.double()).float()
        if ellipsoid:                                  # geometric-scattering ellipsoid (stage2 model)
            w = torch.as_tensor(np.column_stack([1 / a_ax**2, 1 / b_ax**2, np.ones_like(a_ax)]),
                                dtype=torch.float32, device=device)[:, None, :]
            eAe, sAs, eAs = (e * e * w).sum(-1), (s * s * w).sum(-1), (e * s * w).sum(-1)
            m = (torch.sqrt(torch.clamp(eAe * sAs, min=1e-12)) + eAs) / torch.sqrt(torch.clamp(sAs, min=1e-12))
        else:
            G = torch.exp(g_ell + coef @ Bm.T)                                     # (BS, F)
            mu = torch.relu(e @ Nf_t.T); mu0 = torch.relu(s @ Nf_t.T)              # (BS, N, F)
            Sc = mu * mu0 * (1.0 / (mu + mu0 + 1e-6) + 0.1)
            m = (Sc * G[:, None, :]).sum(-1)
        m = m * (1.0 + A0 * torch.exp(-al_t / Dd) + kk[:, None] * al_t)
        num = torch.zeros((A * S, NB), device=device).scatter_add_(1, B_t, W_t * m * F_t)
        den = torch.zeros((A * S, NB), device=device).scatter_add_(1, B_t, W_t * m * m)
        sc = num / torch.clamp(den, min=1e-30)
        r = sc.gather(1, B_t) * m - F_t
        return (W_t * r * r).sum(1)

    with torch.no_grad():
        chi_ell = chi2(lam, beta, phi0, coef, kk, ellipsoid=True)[::S].cpu().numpy()
    opt = torch.optim.Adam([dict(params=[lam, beta, phi0], lr=0.5), dict(params=[coef], lr=0.02),
                            dict(params=[kk], lr=0.01)])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    best = torch.full((A * S,), float("inf"), device=device)
    keep = {k: torch.zeros_like(v) for k, v in dict(lam=lam, beta=beta, coef=coef).items()}
    for it in range(STEPS):
        opt.zero_grad()
        c = chi2(lam, beta, phi0, coef, kk)
        with torch.no_grad():                          # record the parameters that gave c
            imp = c < best
            best = torch.where(imp, c.detach(), best)
            for k, v in dict(lam=lam, beta=beta, coef=coef).items():
                keep[k][imp] = v.detach()[imp]
        loss = (c / c.detach().clamp(min=1e-30)).sum() + 1e-3 * (coef**2).sum()
        loss.backward()
        opt.step(); sched.step()
        with torch.no_grad():
            beta.clamp_(-90.0, 90.0)
    cb = best.cpu().numpy().reshape(A, S)
    lb = keep["lam"].cpu().numpy().reshape(A, S); bb = keep["beta"].cpu().numpy().reshape(A, S)
    cn = keep["coef"].cpu().numpy().reshape(A, S, -1)
    from .stage2 import _angle
    out = []
    for a in range(A):
        k = int(cb[a].argmin())
        out.append(dict(s2_lite_chi_ratio=float(cb[a, k] / max(chi_ell[a], 1e-30)),
                        s2_lite_pole_shift=float(_angle(lb[a, k], bb[a, k], X[a, 0], X[a, 1])),
                        s2_lite_dbeta=float(bb[a, k] - X[a, 1]),
                        s2_lite_mirror_win=float(k > 0),
                        s2_lite_side_ratio=float(cb[a, 1:].min() / max(cb[a, 0], 1e-30)),
                        s2_lite_shape_norm=float(np.linalg.norm(cn[a, k]))))
    return out


def main(argv=None):
    from .stage2 import lcs_from_aux
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--budget", type=int, default=200_000, help="max (problems x points) per batch")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    todo = []
    for p in sorted(glob.glob(os.path.join(a.dataset, "feat2", "[0-9]*.json"))):
        if int(os.path.basename(p)[:-5]) % int(a.shard.split("/")[1]) != int(a.shard.split("/")[0]):
            continue                                   # shard by asteroid number (stable across restarts)
        r = json.load(open(p))
        if "s2_lite_chi_ratio" in r["features"]:
            continue
        todo.append((p, r))
    if a.limit:
        todo = todo[:a.limit]
    sizes = {}
    for p, r in todo:
        sizes[p] = int(np.load(os.path.join(a.dataset, "aux", f"{r['number']}.npz"))["t"].shape[0])
    todo.sort(key=lambda t: sizes[t[0]])
    pass
    t0, done, i = time.time(), 0, 0
    while i < len(todo):
        j = i + 1
        while j < len(todo) and (j - i + 1) * 5 * sizes[todo[j][0]] <= a.budget:
            j += 1
        chunk = todo[i:j]
        try:
            items = [(lcs_from_aux(os.path.join(a.dataset, "aux", f"{r['number']}.npz")), np.array(r["x"]))
                     for _, r in chunk]
            res = run_batch(items)
            for (p, r), f in zip(chunk, res):
                r["features"].update(f)
                json.dump(r, open(p, "w"), default=float)
        except Exception as e:
            print(f"batch {i}-{j} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        done += len(chunk); i = j
        el = time.time() - t0
        print(f"[{done}/{len(todo)}] {el / done:.3f} s/asteroid, ETA {(len(todo) - done) * el / done / 60:.0f} min",
              flush=True)


if __name__ == "__main__":
    main()
