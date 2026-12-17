"""End-to-end ellipsoid inversion of one numbered asteroid from public survey photometry.

    python -m ellinv.run 1000 --workers 16 --pmin 2 --pmax 100 --bootstrap 10 --out runs

Data: AstDyS rwo (DH2026 observatories; ATLAS c/o from rwo unless --no-atlas),
Gaia DR3 SSO (unless --no-gaia). Geometry: JPL Horizons. Writes
<out>/<number>/scan.npz and result.json.
"""
import argparse
import dataclasses
import json
import os
import time

import numpy as np

from . import survey
from .fit import best_of_scan, bootstrap_stability, scan_periods_batch, uniqueness


def load(number, cache_dir, atlas=True, gaia=True, tess=True, verbose=True):
    codes = dict(survey.DH2026_CODES)
    if atlas:
        codes.update(survey.ATLAS_CODES)
    phot = survey.parse_rwo(survey.fetch_rwo(number, cache_dir), codes=codes)
    notes = {}
    if gaia:
        try:
            phot = phot.concat(survey.parse_gaia(survey.fetch_gaia(number, cache_dir)))
        except Exception as e:                       # archive overloaded etc.
            notes["gaia_error"] = str(e)[:200]
            if verbose:
                print("  Gaia DR3 not used:", notes["gaia_error"])
    if tess:
        tp = survey.parse_tess(survey.fetch_tess(number, cache_dir))
        if len(tp.jd_utc):
            phot = phot.concat(tp)
    lcs = survey.build_lightcurves(number, phot, cache_dir=cache_dir, verbose=verbose)
    return lcs, notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("number", type=int)
    ap.add_argument("--pmin", type=float, default=2.0)
    ap.add_argument("--pmax", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--bootstrap-window", type=float, default=None,
                    help="scan the bootstrap samples only within best P x (1 -+ w); "
                         "default = the full [pmin, pmax] range as in DH2026")
    ap.add_argument("--chunk", type=int, default=None,
                    help="trial periods per batch (default 16 on CPU, 1024 on GPU)")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--two-stage", action="store_true", help="coarse pass + refine the best 3%%")
    ap.add_argument("--n-poles", type=int, default=10)
    ap.add_argument("--n-iter", type=int, default=30)
    ap.add_argument("--no-atlas", action="store_true")
    ap.add_argument("--no-gaia", action="store_true")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args(argv)

    t0 = time.time()
    lcs, notes = load(a.number, a.cache, atlas=not a.no_atlas, gaia=not a.no_gaia)
    print(f"{a.number}: {len(lcs.t)} points in {lcs.nblock} blocks over {lcs.span_h / 8766:.1f} yr")
    chunk = a.chunk or (1024 if a.device == "gpu" else 16)
    kw = dict(pmin_h=a.pmin, pmax_h=a.pmax, n_poles=a.n_poles, n_iter=a.n_iter, workers=a.workers,
              periods_per_chunk=chunk, device=a.device, two_stage=a.two_stage)
    scan = scan_periods_batch(lcs, **kw)
    best = best_of_scan(scan)
    uniq = uniqueness(scan)
    print(f"  best P {best.period_h:.6f} h, pole ({best.lam:.1f}, {best.beta:.1f}), "
          f"a/b {best.a_over_b:.2f}, chi2_red {best.chi2_red:.2f}, unique {uniq['unique']} "
          f"(ratio {uniq['ratio']} vs {uniq['threshold']:.3f})")
    out = dict(number=a.number, npts=len(lcs.t), blocks=lcs.block_report, notes=notes,
               args=vars(a), best=dataclasses.asdict(best), uniqueness=uniq)
    if a.bootstrap:
        bkw = dict(kw)
        if a.bootstrap_window:
            bkw.update(pmin_h=best.period_h * (1 - a.bootstrap_window),
                       pmax_h=best.period_h * (1 + a.bootstrap_window))
        out["bootstrap"] = bootstrap_stability(lcs, best, n_boot=a.bootstrap, scan_kw=bkw)
        out["bootstrap"]["window"] = a.bootstrap_window
        print("  bootstrap:", {k: v for k, v in out["bootstrap"].items() if k in ("n_same", "p_rsd", "ab_rsd", "stable")})
    out["elapsed_s"] = time.time() - t0
    d = os.path.join(a.out, str(a.number))
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "scan.npz"), **scan)
    json.dump(out, open(os.path.join(d, "result.json"), "w"), indent=1, default=float)
    print(f"  wrote {d}/result.json ({out['elapsed_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
