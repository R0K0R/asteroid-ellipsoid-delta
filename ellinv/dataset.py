"""Training data for the Δ model (proposal slides 4-7).

For each asteroid with a convex solution in Ďurech & Hanuš 2026 (DH2026) we run the
ellipsoid inversion on the same kind of public survey photometry and store
  * features x: properties of the data and of the ellipsoid fit, known before any
    convex search (so they can be used to decide whether to run it);
  * labels Δ = θ_convex - θ_ellipsoid: relative period difference, pole distance to
    the nearest convex pole (raw and mirror-aware), signed latitude difference.

The convex value is a reference, not the truth (proposal slide 8): Δ is a
model-to-model difference.
"""
import json
import os

import numpy as np

from .geometry import pole_vector

DEG = np.pi / 180.0
SURVEYS = ("ATLAS", "Gaia", "ZTF", "Catalina", "MtLemmon", "PS", "USNO", "TESS")


# ---------------------------------------------------------------- DH2026 catalogue
def read_dh2026(path):
    """Zenodo `spin_results` (or `_partial`) -> {number: dict(P, poles=[(lam, beta), ...])}.

    Rows with 27 fields start an asteroid; a following row with 25 fields (no number
    and period) is its second pole solution with the same period.
    """
    out, cur = {}, None
    for line in open(path):
        t = line.split()
        if not t or t[0] == "ast":
            continue
        if len(t) == 27:
            cur = int(t[0])
            out[cur] = dict(P=float(t[1]), poles=[(float(t[2]), float(t[3]))])
        elif len(t) == 25 and cur is not None:
            out[cur]["poles"].append((float(t[0]), float(t[1])))
    return out


def sample_numbers(cat, n, seed=0, p_range=(2.0, 100.0)):
    """Random sample of asteroid numbers whose convex period lies in p_range,
    stratified evenly over log10(number) so faint/small objects are represented."""
    rng = np.random.default_rng(seed)
    nums = np.array(sorted(k for k, v in cat.items() if p_range[0] <= v["P"] <= p_range[1]))
    edges = np.quantile(np.log10(nums), np.linspace(0, 1, 11))
    bins = np.clip(np.digitize(np.log10(nums), edges[1:-1]), 0, 9)
    per = int(np.ceil(n / 10))
    pick = np.concatenate([rng.choice(nums[bins == b], min(per, np.sum(bins == b)), replace=False)
                           for b in range(10)])
    return [int(x) for x in rng.permutation(pick)[:n]]


# ---------------------------------------------------------------- labels
def angle_deg(l1, b1, l2, b2):
    return float(np.degrees(np.arccos(np.clip(pole_vector(l1, b1) @ pole_vector(l2, b2), -1, 1))))


def labels(conv, ell):
    """Δ between the DH2026 convex solution `conv` and an ellipsoid FitResult-like dict.

    conv=None: the asteroid has no DH2026 solution (class "no_convex").
    conv["partial"]=True: DH2026 partial solution, only the pole latitude is meaningful,
    so pole distances are NaN and Δβ uses the latitude alone.
    """
    if conv is None:
        return dict(P_class="no_convex", dP_rel=float("nan"), sense_flip=False,
                    pole_dist=float("nan"), pole_dist_mirror=float("nan"), dbeta=float("nan"),
                    abs_beta_conv=float("nan"), n_conv_poles=0, partial=False)
    P_c, P_e = conv["P"], ell["period_h"]
    dP = (P_e - P_c) / P_c
    ratio = P_e / P_c
    if abs(dP) < 5e-4:
        pclass = "same"
    elif abs(ratio - 0.5) < 0.5 * 5e-3:
        pclass = "half"
    elif abs(ratio - 2.0) < 2.0 * 5e-3:
        pclass = "double"
    elif abs(dP) < 1e-2:          # neighbouring minimum (about one rotation count over the span)
        pclass = "near"
    else:
        pclass = "other"
    partial = bool(conv.get("partial", False))
    if partial:
        b_c = conv["poles"][0][1]
        flip = bool(np.sign(b_c) != np.sign(ell["beta"]) and abs(b_c) > 20.0 and abs(ell["beta"]) > 20.0)
        return dict(dP_rel=float(dP), P_class=pclass, sense_flip=flip, pole_dist=float("nan"),
                    pole_dist_mirror=float("nan"), dbeta=float(b_c - ell["beta"]),
                    abs_beta_conv=float(abs(b_c)), n_conv_poles=1, partial=True)
    d_raw, d_mir, dbeta = [], [], []
    for lc, bc in conv["poles"]:
        d_raw.append(angle_deg(ell["lam"], ell["beta"], lc, bc))
        d_mir.append(min(d_raw[-1], angle_deg(ell["lam"], ell["beta"], lc + 180.0, bc)))
        dbeta.append(bc - ell["beta"])
    k = int(np.argmin(d_raw))
    b_c = conv["poles"][k][1]
    # opposite spin sense: both poles clearly away from the ecliptic but in opposite hemispheres
    flip = bool(np.sign(b_c) != np.sign(ell["beta"]) and abs(b_c) > 20.0 and abs(ell["beta"]) > 20.0)
    return dict(dP_rel=float(dP), P_class=pclass, sense_flip=flip, pole_dist=float(min(d_raw)),
                pole_dist_mirror=float(min(d_mir)), dbeta=float(dbeta[k]),
                abs_beta_conv=float(abs(conv["poles"][k][1])), n_conv_poles=len(conv["poles"]),
                partial=False)


# ---------------------------------------------------------------- features
def data_features(lcs):
    """Properties of the photometry and viewing geometry (no model needed)."""
    names = getattr(lcs, "block_names", [str(i) for i in range(lcs.nblock)])
    f = dict(n_points=len(lcs.t), n_blocks=lcs.nblock, span_yr=lcs.span_h / 8766.0)
    for s in SURVEYS:
        f[f"n_{s}"] = int(sum(np.sum(lcs.block == j) for j, nm in enumerate(names) if nm.startswith(s)))
    t = np.sort(lcs.t)
    f["n_apparitions"] = int(1 + np.sum(np.diff(t) > 100.0))
    a = np.degrees(lcs.alpha)
    f.update(alpha_min=float(a.min()), alpha_max=float(a.max()), alpha_med=float(np.median(a)))
    # asteroid -> observer direction in ecliptic coordinates: aspect coverage
    e = lcs.e_ecl
    lat = np.degrees(np.arcsin(np.clip(e[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 360.0
    f.update(obs_lat_min=float(lat.min()), obs_lat_max=float(lat.max()),
             obs_lat_range=float(lat.max() - lat.min()),
             lon_bins_covered=int(len(np.unique((lon // 30).astype(int)))))
    # photometric quality: per-block robust scatter about the phase curve (mag)
    sig = lcs.sigma / (0.4 * np.log(10.0))
    f.update(sigma_med=float(np.median(sig)), sigma_min=float(sig.min()))
    f["points_per_app"] = f["n_points"] / f["n_apparitions"]
    return f


def geom_features(lcs):
    """Viewing-geometry coverage: phase-angle and observer-direction distributions."""
    a = np.degrees(lcs.alpha)
    f = {f"frac_alpha_{lo}_{hi}": float(np.mean((a >= lo) & (a < hi)))
         for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 180))}
    e = lcs.e_ecl
    lat = np.degrees(np.arcsin(np.clip(e[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 360.0
    cells = np.unique((lon // 30).astype(int) * 100 + ((lat + 90) // 15).astype(int))
    f["sky_cells_covered"] = int(len(cells))
    f["obs_dir_spread"] = float(1.0 - np.linalg.norm(e.mean(axis=0)))   # 0 = one direction
    f["obs_lat_std"] = float(lat.std())
    return f


PGRAM_BINS = 512


def periodogram_vector(scan, pmin_h=2.0, pmax_h=100.0, nbins=PGRAM_BINS):
    """Periodogram on a fixed log-period grid: log10(min chi2 in bin / global min chi2)."""
    P, c = np.asarray(scan["period_h"]), np.asarray(scan["chi2"])
    edges = np.logspace(np.log10(pmin_h), np.log10(pmax_h), nbins + 1)
    idx = np.clip(np.searchsorted(edges, P) - 1, 0, nbins - 1)
    v = np.full(nbins, np.inf)
    np.minimum.at(v, idx, c)
    v[~np.isfinite(v)] = np.nanmax(c)
    return np.log10(v / c.min()).astype(np.float32)


def save_aux(out_dir, number, lcs, scan):
    """Per-asteroid arrays for the sequence/periodogram models (aux/<number>.npz)."""
    d = os.path.join(out_dir, "aux")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f"{number}.npz"),
                        pgram=periodogram_vector(scan),
                        t=(lcs.t - lcs.t0).astype(np.float32), flux=lcs.flux.astype(np.float32),
                        sigma=lcs.sigma.astype(np.float32), block=lcs.block.astype(np.int16),
                        e=lcs.e_ecl.astype(np.float32), s=lcs.s_ecl.astype(np.float32),
                        alpha=lcs.alpha.astype(np.float32),
                        block_names=np.array(getattr(lcs, "block_names", []), dtype=str))


def scan_features(scan, best, uniq):
    """Properties of the ellipsoid fit and of its periodogram."""
    c = scan["chi2"]
    P = scan["period_h"]
    far = np.abs(P / best.period_h - 1.0) > 0.01
    near_min = int(np.sum(c[far] < 1.1 * c.min())) if far.any() else 0
    f = dict(P_ell=best.period_h, logP_ell=float(np.log10(best.period_h)),
             beta_ell=best.beta, abs_beta_ell=abs(best.beta), a_over_b=best.a_over_b, b_over_c=best.b_over_c,
             chi2_red=best.chi2_red, uniq_ratio=uniq["ratio"] if uniq["ratio"] is not None else np.nan,
             n_competing=near_min, chi2_median_over_min=float(np.median(c) / c.min()),
             A0=best.A0, D=best.D, k=best.k)
    # commensurability with Earth's rotation (ground-based aliases)
    f["alias_24h"] = float(min(abs(best.period_h * m / 24.0 - round(best.period_h * m / 24.0))
                               for m in (1, 2, 3)))
    return f


def pole_features(lcs, period_h, n_starts=20, rel=1.05):
    """Pole ambiguity at the best period: refit from n_starts poles (period fixed) and
    describe the set of solutions with chi2 < rel * min.

    pole_n_clusters   distinct pole directions among them (separated by > 20 deg)
    pole_spread       largest angle between accepted poles (deg)
    beta_spread       max - min of their latitudes (deg)
    mirror_ratio      chi2 of the best solution refit near its mirror pole (lam + 180)
                      divided by the minimum (about 1 = mirror ambiguity unresolved)
    sense_ambiguous   1 if accepted solutions exist in both hemispheres (|beta| > 20)
    """
    from .batch import lm_batch
    from .fit import _batch_starts
    x0 = _batch_starts(n_starts, (0.0,))
    x0[:, 8] = period_h
    x, c = lm_batch(x0, lcs, n_iter=40)
    i0 = int(np.argmin(c))
    acc = np.flatnonzero(c < rel * c[i0])
    poles = [(x[i, 0], x[i, 1]) for i in acc]
    clusters = []
    for l, b in poles:
        if all(angle_deg(l, b, L, B) > 20.0 for L, B in clusters):
            clusters.append((l, b))
    spread = max((angle_deg(l1, b1, l2, b2) for l1, b1 in poles for l2, b2 in poles), default=0.0)
    betas = np.array([b for _, b in poles])
    xm = x[i0:i0 + 1].copy()
    xm[0, 0] = (xm[0, 0] + 180.0) % 360.0
    _, cm = lm_batch(xm, lcs, n_iter=40)
    return dict(pole_n_clusters=len(clusters), pole_spread=float(spread),
                beta_spread=float(betas.max() - betas.min()),
                mirror_ratio=float(cm[0] / c[i0]),
                sense_ambiguous=int(bool(np.any(betas > 20)) and bool(np.any(betas < -20))))


def augment(out_dir, cache_dir):
    """Add pole_features to existing records (data come from the local cache)."""
    import glob
    from .run import load
    for path in sorted(glob.glob(os.path.join(out_dir, "[0-9]*.json"))):
        rec = json.load(open(path))
        if rec.get("status") != "ok" or "pole_spread" in rec["features"]:
            continue
        lcs, _ = load(rec["number"], cache_dir, verbose=False)
        rec["features"].update(pole_features(lcs, rec["ell"]["period_h"]))
        json.dump(rec, open(path, "w"), indent=1, default=float)


# ---------------------------------------------------------------- one asteroid
def process(number, conv, cache_dir, out_dir, scan_kw, atlas=True, gaia=True):
    """Fetch data, run the ellipsoid scan, write <out_dir>/<number>.json. Resumable."""
    from .fit import best_of_scan, uniqueness
    from .fit import scan_periods_batch
    from .run import load
    path = os.path.join(out_dir, f"{number}.json")
    if os.path.exists(path):
        return json.load(open(path))
    rec = dict(number=number, conv=conv)
    try:
        lcs, notes = load(number, cache_dir, atlas=atlas, gaia=gaia, verbose=False)
        rec["notes"] = notes
        if "gaia_error" in notes:            # archive overloaded: retry on a later pass
            return dict(number=number, status="retry", error=notes["gaia_error"])
        if len(lcs.t) < 50:
            raise ValueError(f"only {len(lcs.t)} points")
        scan = scan_periods_batch(lcs, **scan_kw)
        best = best_of_scan(scan)
        uniq = uniqueness(scan)
        rec["ell"] = dict(period_h=best.period_h, lam=best.lam, beta=best.beta,
                          a_over_b=best.a_over_b, b_over_c=best.b_over_c, chi2_red=best.chi2_red)
        rec["features"] = {**data_features(lcs), **scan_features(scan, best, uniq)}
        rec["labels"] = labels(conv, rec["ell"])
        rec["status"] = "ok"
    except Exception as e:  # keep going; failures are recorded, not fatal
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rec, open(path, "w"), indent=1, default=float)
    return rec


def _finish(number, conv, lcs, notes, scan, out_dir, pole=None):
    from .fit import best_of_scan, uniqueness
    best = best_of_scan(scan)
    uniq = uniqueness(scan)
    rec = dict(number=number, conv=conv, notes=notes, status="ok")
    rec["ell"] = dict(period_h=best.period_h, lam=best.lam, beta=best.beta,
                      a_over_b=best.a_over_b, b_over_c=best.b_over_c, chi2_red=best.chi2_red)
    rec["features"] = {**data_features(lcs), **geom_features(lcs), **scan_features(scan, best, uniq),
                       **(pole if pole is not None else pole_features(lcs, best.period_h))}
    rec["labels"] = labels(conv, rec["ell"])
    save_aux(out_dir, number, lcs, scan)
    json.dump(rec, open(os.path.join(out_dir, f"{number}.json"), "w"), indent=1, default=float)
    return rec


def fetch_one(n, cat, cache_dir, out_dir, atlas=True, gaia=True):
    """Download/assemble one asteroid. Returns ("todo", (n, lcs, notes)) or ("done", record)."""
    from .cuda import NBMAX
    from .run import load
    path = os.path.join(out_dir, f"{n}.json")
    if os.path.exists(path):
        return "skip", None
    try:
        lcs, notes = load(n, cache_dir, atlas=atlas, gaia=gaia, verbose=False)
        if "gaia_error" in notes:
            return "done", dict(number=n, status="retry", error=notes["gaia_error"])
        if len(lcs.t) < 50 or lcs.nblock > NBMAX:
            raise ValueError(f"{len(lcs.t)} points, {lcs.nblock} blocks")
        return "todo", (n, lcs, notes)
    except Exception as e:
        rec = dict(number=n, conv=cat.get(n), status="error", error=f"{type(e).__name__}: {e}"[:500])
        json.dump(rec, open(path, "w"), indent=1)
        return "done", rec


def stream_ready(nums, cat, cache_dir, out_dir, threads=16, window=512):
    """Download asteroids independently in `threads` threads, at most `window` ahead of the
    consumer, and yield results as they finish (any order). Returns a queue-backed generator
    with a get_ready(max_n) method: block until >= 1 result is ready, then return up to max_n."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(out_dir, exist_ok=True)
    q = queue.Queue()
    slots = threading.BoundedSemaphore(window)
    END = object()

    def producer():
        with ThreadPoolExecutor(max_workers=threads) as ex:
            for n in nums:
                if os.path.exists(os.path.join(out_dir, f"{n}.json")):
                    continue
                slots.acquire()
                fut = ex.submit(fetch_one, n, cat, cache_dir, out_dir)
                fut.add_done_callback(lambda f: q.put(f.result() if f.exception() is None
                                                      else ("done", dict(number=-1, status="error",
                                                                         error=str(f.exception())[:500]))))
        q.put(END)

    threading.Thread(target=producer, daemon=True).start()

    class Ready:
        finished = False

        def get(self, max_n):
            """Block until at least one item is ready (or the stream ends), then drain up to max_n."""
            out = []
            if self.finished:
                return out
            while True:
                item = q.get()
                if item is END:
                    self.finished = True
                    return out
                slots.release()
                if item[0] != "skip":
                    out.append(item)
                if len(out) >= max_n or (out and q.empty()):
                    return out
    return Ready()


def fetch_batch(numbers, cat, cache_dir, out_dir, atlas=True, gaia=True, threads=8):
    """Download and assemble the photometry of a batch (network-bound, threaded).
    Returns (todo, done) where todo = [(n, lcs, notes)] still to be scanned."""
    from concurrent.futures import ThreadPoolExecutor
    from .cuda import NBMAX
    from .run import load
    os.makedirs(out_dir, exist_ok=True)
    pending = [n for n in numbers if not os.path.exists(os.path.join(out_dir, f"{n}.json"))]
    done = [json.load(open(os.path.join(out_dir, f"{n}.json"))) for n in numbers if n not in pending]

    def fetch(n):
        try:
            return n, load(n, cache_dir, atlas=atlas, gaia=gaia, verbose=False), None
        except Exception as e:
            return n, None, e

    with ThreadPoolExecutor(max_workers=max(1, min(threads, len(pending)))) as ex:
        fetched = list(ex.map(fetch, pending))
    todo = []
    for n, res, err in fetched:
        try:
            if err is not None:
                raise err
            lcs, notes = res
            if "gaia_error" in notes:
                done.append(dict(number=n, status="retry", error=notes["gaia_error"]))
                continue
            if len(lcs.t) < 50 or lcs.nblock > NBMAX:
                raise ValueError(f"{len(lcs.t)} points, {lcs.nblock} blocks")
            todo.append((n, lcs, notes))
        except Exception as e:
            rec = dict(number=n, conv=cat.get(n), status="error", error=f"{type(e).__name__}: {e}"[:500])
            json.dump(rec, open(os.path.join(out_dir, f"{n}.json"), "w"), indent=1)
            done.append(rec)
    return todo, done


def scan_batch_gpu(todo, pmin_h, pmax_h):
    """GPU part of a batch: period scans and the pole-ambiguity refits (both batched)."""
    from .cuda import pole_features_many, scan_many
    from .fit import best_of_scan
    if not todo:
        return []
    lcs = [t[1] for t in todo]
    # coarse stage = linear-structure screening (32 grid poles x 3 GN steps): 3.5x faster than
    # the 9-parameter LM coarse stage, identical best period for 300/300 validation asteroids
    scans = scan_many(lcs, pmin_h, pmax_h, coarse="screen", screen_poles=32, screen_iter=3)
    pf = pole_features_many(lcs, np.array([best_of_scan(sc).period_h for sc in scans]))
    return list(zip(todo, scans, pf))


def finish_batch(results, cat, out_dir):
    """CPU part: features, labels, JSON and aux files (run in a thread, overlapping the GPU)."""
    return [_finish(n, cat.get(n), lcs, notes, sc, out_dir, pole=pf) for (n, lcs, notes), sc, pf in results]


def scan_batch(todo, cat, out_dir, pmin_h, pmax_h):
    return finish_batch(scan_batch_gpu(todo, pmin_h, pmax_h), cat, out_dir)


def process_batch(numbers, cat, cache_dir, out_dir, pmin_h, pmax_h, atlas=True, gaia=True):
    """Fused-CUDA path for one batch (fetch then scan). Kept for compatibility."""
    todo, done = fetch_batch(numbers, cat, cache_dir, out_dir, atlas, gaia)
    return done + scan_batch(todo, cat, out_dir, pmin_h, pmax_h)


def select_numbers(mode, full, partial, n, seed, p_range, max_number=660000):
    """Asteroid lists for the full-catalogue run.

    full      every DH2026 unique solution with P in p_range
    partial   every DH2026 partial solution (latitude only) with P in p_range
    noconvex  n random numbered asteroids (<= max_number) absent from both DH2026 tables;
              DH2026 used the first 660,000 numbered asteroids, so these are objects
              their pipeline did not solve (or did not have enough data for)
    """
    rng = np.random.default_rng(seed)
    if mode == "full":
        return sorted(k for k, v in full.items() if p_range[0] <= v["P"] <= p_range[1])
    if mode == "partial":
        return sorted(k for k, v in partial.items() if p_range[0] <= v["P"] <= p_range[1])
    known = set(full) | set(partial)
    pool = np.setdiff1d(np.arange(1, max_number + 1), np.fromiter(known, int))
    return sorted(int(x) for x in rng.choice(pool, n, replace=False))


def main(argv=None):
    import argparse
    import time
    from concurrent.futures import ThreadPoolExecutor
    ap = argparse.ArgumentParser(description="Build the Δ-model training set")
    ap.add_argument("--catalog", default="data/dh2026/spin_results.txt")
    ap.add_argument("--catalog-partial", default="data/dh2026/spin_results_partial.txt")
    ap.add_argument("--mode", choices=("sample", "full", "partial", "noconvex"), default="sample")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--numbers", type=int, nargs="*", help="explicit list instead of a sample")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th asteroid starting at i")
    ap.add_argument("--device", choices=("cpu", "gpu", "cuda"), default="cuda",
                    help="cuda = fused kernel, several asteroids per batch (default)")
    ap.add_argument("--batch", type=int, default=64, help="asteroids per fused-kernel batch")
    ap.add_argument("--reverse", action="store_true", help="process the list from the end (second worker)")
    ap.add_argument("--prefetch", type=int, default=2, help="(unused, kept for old scripts)")
    ap.add_argument("--window", type=int, default=512, help="asteroids downloaded ahead of the GPU")
    ap.add_argument("--threads", type=int, default=12, help="download threads per batch")
    ap.add_argument("--pmin", type=float, default=2.0)
    ap.add_argument("--pmax", type=float, default=100.0)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="runs/dataset")
    ap.add_argument("--full-scan", action="store_true", help="disable the two-stage (coarse+refine) scan")
    ap.add_argument("--augment", action="store_true", help="only add pole-ambiguity features to existing records")
    a = ap.parse_args(argv)
    if a.augment:
        augment(a.out, a.cache)
        return
    cat = read_dh2026(a.catalog)
    part = read_dh2026(a.catalog_partial) if os.path.exists(a.catalog_partial) else {}
    for v in part.values():
        v["partial"] = True
    if a.numbers:
        nums = a.numbers
    elif a.mode == "sample":
        nums = sample_numbers(cat, a.n, seed=a.seed, p_range=(a.pmin, a.pmax))
    else:
        nums = select_numbers(a.mode, cat, part, a.n, a.seed, (a.pmin, a.pmax))
    i, n = (int(x) for x in a.shard.split("/"))
    nums = nums[i::n]
    if a.reverse:
        nums = nums[::-1]
    lookup = {**part, **cat}                 # conv dict per number (None if absent)
    os.makedirs(a.out, exist_ok=True)
    json.dump(nums, open(os.path.join(a.out, f"_sample_{a.mode}_{i}of{n}.json"), "w"))
    kw = dict(pmin_h=a.pmin, pmax_h=a.pmax, device=a.device, two_stage=not a.full_scan,
              periods_per_chunk=1024 if a.device == "gpu" else 16)

    def report(k, rec, dt):
        lab = rec.get("labels", {})
        print(f"[{k}/{len(nums)}] {rec['number']}: {rec['status']} {lab.get('P_class', rec.get('error', ''))} "
              f"pole_dist {lab.get('pole_dist_mirror', float('nan')):.1f} ({dt:.0f}s)", flush=True)

    if a.device == "cuda":
        # GPU never waits on a particular batch: downloads stream into a ready queue (a.window
        # asteroids ahead), and each GPU batch takes whatever is ready (up to a.batch).
        ready = stream_ready(nums, lookup, a.cache, a.out, threads=a.threads, window=a.window)
        post = ThreadPoolExecutor(max_workers=1)            # writes batch k while the GPU scans k+1
        pending, done = None, 0

        def flush(p):
            nonlocal done
            for rec in p[0].result() + p[1]:
                done += 1
                report(done, rec, p[2])

        while not ready.finished:
            t = time.time()
            items = ready.get(a.batch)
            todo = [x for kind, x in items if kind == "todo"]
            recs = [x for kind, x in items if kind == "done" and x.get("number", -1) >= 0]
            res = scan_batch_gpu(todo, a.pmin, a.pmax)
            if pending is not None:
                flush(pending)
            pending = (post.submit(finish_batch, res, lookup, a.out), recs,
                       (time.time() - t) / max(len(todo) + len(recs), 1))
        if pending is not None:
            flush(pending)
        post.shutdown()
        return
    for k, num in enumerate(nums):
        t = time.time()
        rec = process(num, lookup.get(num), a.cache, a.out, kw)
        report(k + 1, rec, time.time() - t)


if __name__ == "__main__":
    main()
