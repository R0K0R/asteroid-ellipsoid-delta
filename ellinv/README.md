# ellinv: triaxial-ellipsoid lightcurve inversion

This module is the cheap shape model for the "ellipsoid vs convex" project (see
`../ellipsoid_check.md`). It goes from public survey photometry to a
period/pole/axis-ratio solution with reliability flags. It follows the ellipsoid
period scan described by Ďurech & Hanuš 2023 and 2026 (DH2023, DH2026).

```
nix-shell                                   # numpy, scipy, pytest (shell.nix)
python -m ellinv.run 1000 --pmin 2 --pmax 100 --workers 20 --bootstrap 10 --bootstrap-window 0.2
python -m pytest -q                         # 18 tests
```

The run writes `runs/<number>/result.json` (best solution, uniqueness, bootstrap,
block report) and `scan.npz` (χ² and parameters for every trial period).

## Pipeline

1. **Photometry** (`survey.py`)
   - **AstDyS `.rwo`.** The DH2026 observatories are Catalina 703, Mt. Lemmon G96,
     Pan-STARRS F51/F52, ZTF I41 and USNO 786. Only magnitudes reported with two
     decimals and observed before 2024 are kept.
   - **ATLAS.** ATLAS c/o (T05, T08, M22, W68, R17) is taken from the same rwo
     files. DH2026 used the ATLAS SSC v2 instead, which was unreachable here.
     `--no-atlas` drops it.
   - **Gaia DR3.** `gaiadr3.sso_observation` is queried by TAP. It has one row per
     CCD with the transit magnitude repeated, so the rows are merged to one point
     per transit.
2. **Geometry**
   - Positions come from JPL Horizons heliocentric ecliptic-J2000 vectors on a
     1-day grid (6 h for Gaia), interpolated with a cubic spline.
   - Times are converted UTC→TDB with the leap-second table. A three-step
     light-time iteration gives the epochs and the asteroid→Sun and
     asteroid→observer vectors (geocentre, or the Gaia spacecraft).
   - Checked against the Horizons observer ephemeris. r and Δ agree to 1e-6 AU,
     and the phase angle to 0.003°.
3. **Cleaning**
   - There is one block per observatory and filter, each with a free scale, as in
     DH2026.
   - Each block is clipped at 3σ against its own phase curve, H + bα + c·exp(−α/5°)
     (cf. Hanuš et al. 2011).
   - Each block is weighted by its robust scatter. This scatter includes the
     rotational variation, so χ²_red is below 1 for real data.
   - A block needs at least 20 points (Gaia 10).
4. **Model**
   - **Shape and brightness.** A geometrically scattering triaxial ellipsoid,
     a ≥ b ≥ c = 1, rotating about its shortest axis. Brightness is the projected
     area of the lit and visible surface, with the closed form
     `L = (π abc/2)(√(eAe·sAs) + eAs)/√(sAs)` (derived in `model.py`; this is the
     result used by Ostro & Connelly 1984).
   - **Phase function.** Kaasalainen et al. 2001, `A0 e^{−α/D} + kα + 1`.
   - **Rotation.** `R_z(φ0 + 2π(t − t0)/P) R_y(90° − β) R_z(λ)`, the DAMIT
     convention. It is verified against DAMIT model 102, (2) Pallas: the
     published shape, spin and φ0 reproduce its 61 dense lightcurves to 0.020 RMS,
     and the φ0 sweep is minimal at DAMIT's φ0.
5. **Period scan** (`fit.scan_periods_batch`)
   - The trial periods are uniform in frequency, with step `0.5·P²/(2T)` (our
     reading of DH2023's "0.5 ΔP").
   - At each trial period, P is a **free** parameter within its grid interval, as
     in Kaasalainen's period scan. With P fixed, the true solution was missed
     between grid points.
   - There are 10 starting poles (Fibonacci lattice) and one φ0 start.
   - All (period × start) problems are solved together by a batched
     Levenberg–Marquardt with an **analytic Jacobian**. The Jacobian includes the
     derivative of the profiled per-block scale and matches central differences
     to about 1e-9 relative.
6. **Reliability** (`fit.uniqueness`, `fit.bootstrap_stability`)
   - **Uniqueness.** We compare the best χ² with the best χ² outside ±1 % of that
     period. The solution counts as unique if the ratio exceeds 1 + 0.5√(2/ν).
     This threshold is our choice, not DH2026's.
   - **Bootstrap (DH2026 Sect. 3.2).** Each block is resampled with replacement
     and the scan is repeated n times. The solution is stable if:
     - all best periods are within 1 % of the original,
     - std(P)/P < 0.05 %,
     - std(a/b)/(a/b) < 20 %.

     `--bootstrap-window w` restricts the bootstrap scans to P(1 ± w) to save
     time. DH2026 scanned the full range.

## Validation

| Check | Result |
|---|---|
| Closed form vs polyhedral facet sum (S = μ) | relative difference 5e-6 at 800×1600 facets |
| Sphere phase law, zero-phase area, pole → +z | exact |
| Analytic vs finite-difference Jacobian | ≤ 1e-9 relative (φ0: 1e-6, FD error) |
| Synthetic sparse survey, full 2–100 h scan (300 pts, 0.03 mag, 3 offset blocks) | P = 7.345601 h (true 7.3456), pole 0.65°, a/b and b/c within 0.01, χ²_red 1.02. Best near P/2 was 10.5, near 2P 10.3, best outside ±1 % 9.5 |
| DAMIT (2) Pallas rotation convention | 0.020 RMS vs ≥ 0.033 for φ0 off by ≥ 45° or the reversed spin |
| Real data, (1000) Piazzia, window 9.40–9.55 h | P = 9.477524 h vs DH2026 9.477488 h; pole (134.3°, −50.4°) vs DH2026 (138.7°, −55.0°) |

## Cost

- **Synthetic.** About 0.1–0.25 s per trial period per core for 300 points with
  the analytic Jacobian. A full 2–100 h scan with the older finite-difference
  Jacobian took 47.7 min on a 24-core workstation with 16 workers.
- **Real data.** Cost grows with the number of points and the time span. (1000),
  with 1,595 points over 9.1 years, has about 156k trial periods in 2–100 h.
- **Where to run.** Use a multi-core workstation or a GPU (`--workers`), not a laptop.

## Differences from DH2026 and remaining gaps

- **ATLAS** comes from the rwo files, not the SSC v2. ASAS-SN and TESS are not
  included.
- **Period range.** The default is 2–100 h. DH2026 scanned 2–10,000 h; pass
  `--pmax 10000` (cost grows with 1/P_min − 1/P_max, so this is only about 2 %
  more trial periods).
- **Block errors.** They come from phase-curve scatter. DH2026 calibrated
  observatory errors against DAMIT models.
- **Uniqueness threshold.** Ours (above); DH2026 does not state one for the
  ellipsoid scan.

## Δ model (proposal slides 4–7)

```
python -m ellinv.dataset --n 300 --device gpu --out runs/pilot300     # labels + features, resumable
python -m ellinv.learn runs/pilot300 --tol-deg 30                     # cross-validated Δ model
```

- **Labels** (`dataset.labels`) compare our ellipsoid result with DH2026's convex
  solution:
  - the period class (same within 5e-4, half, double, or other);
  - the pole distance to the nearest convex pole, raw and mirror-aware (λ + 180°);
  - the signed Δβ.
- **Features** (`dataset.data_features`, `scan_features`) are all available before
  any convex search:
  - **the data:** points per survey, span, apparitions, phase-angle range, aspect
    coverage, and block scatter;
  - **the ellipsoid fit:** P, β, a/b, b/c, χ², uniqueness ratio, number of
    competing minima, and closeness to a 24 h alias.
- **The model** (`learn.py`):
  - a calibrated gradient-boosted classifier for P(ellipsoid is enough);
  - Δ-learning quantile regressions (10/50/90 %) for Δβ;
  - 5-fold CV savings curve (convex searches skipped vs. wrong results accepted),
    compared with the best single-feature rule.
- **Sample.** Stratified over log(asteroid number) among DH2026 unique solutions
  with 2 h ≤ P ≤ 100 h.
- **Scan.** Two-stage: a coarse pass with 4 poles and 12 iterations, then a full
  refinement of the best 3 % of trial periods. On (1000) and (5000) this gives the
  same period and pole as the full scan in about one-sixth of the time, roughly
  1–2 min per asteroid on an RTX 5090.
- **Gaia.** If the Gaia archive fails, the asteroid is retried on a later pass
  instead of being kept without Gaia.

**Caveat.** Our photometry is a subset of DH2026's: ATLAS comes from the rwo files
rather than the SSC v2, and there is no ASAS-SN or TESS. For bright asteroids,
which saturate in most surveys, Δ therefore mixes the model difference with a data
difference. Example: (14) Irene has 373 points here, and its ellipsoid solution is
degenerate (b/c 3.97, uniqueness ratio 1.03, 177 competing minima). The features
flag such cases.

## Full-range results on real asteroids (GPU, 2–100 h, bootstrap ±20 %)

| Asteroid | Points | Our P (h) | DH2026 P (h) | Our pole | DH2026 pole | Unique (ratio) | Bootstrap |
|---|---|---|---|---|---|---|---|
| (1000) Piazzia | 1595 | 9.477524 | 9.477488 | (134.3, −50.4) | (138.7, −55.0) | yes (1.57) | stable, 10/10 |
| (5000) IAU | 708 (no Gaia, archive 503) | 4.478621 | 4.478623 | (210.4, −25.5) | (213.0, −27.0), 2nd pole | yes (2.34) | stable, 10/10 |

## Fused CUDA kernel (`ellinv/cuda.py`)

The CuPy path materialises the Jacobian (B × 9 × N) every LM iteration and is
memory-bound. `cuda.py` replaces it with a CuPy `RawKernel`.

- **Fusion.** One thread block per problem (asteroid × trial period × start).
  - **Pass 1** computes the model and its 9 derivatives in registers and
    accumulates the per-survey-block scale sums and their derivatives. Points are
    sorted by block, so each thread flushes to shared memory only when its block
    changes.
  - **Pass 2** recomputes the model, forms the full Jacobian row including the
    derivative of the profiled block scale, and accumulates the 45 JᵀJ entries,
    the 9 Jᵀr entries and χ².

  Only 55 numbers per problem leave the GPU. The damped 9×9 step and the
  accept/reject logic stay in vectorised CuPy.
- **Many asteroids per launch.** Photometry is concatenated with offsets
  (`cuda.Packed`), and `cuda.scan_many(lcs_list, pmin, pmax)` scans several
  asteroids together (two-stage by default).
- **Precision.** The rotation phase is computed in float64 and reduced mod 2π.
  The model and the per-thread sums are float32, and the block reductions and
  outputs are float64.
- **Validation** (`tests/test_cuda.py`, GPU only). χ², JᵀJ and Jᵀr match the
  float64 numpy reference to about 1e-3. `lm_fused` reaches the same minimum as
  `lm_batch`. One `scan_many` call recovers two synthetic asteroids.

Benchmarks on an RTX 5090 (two-stage 2–100 h scan; the GPU was shared with
another job):

| Case | CuPy path | Fused kernel |
|---|---|---|
| (1000) Piazzia, 1595 points | 139 s | 19.6 s (7.1×) |
| (5000) IAU, 733 points | 73 s | 14.3 s (5.1×) |
| 8 pilot asteroids, one batch, 6181 points | ~130 s each in the pilot | 13.7 s each |

The fused results agree with the CuPy ones: for all 8 pilot asteroids the period
agrees to 1e-6 and the pole to within 1°.

```
python -m ellinv.dataset --device cuda --batch 8 ...   # default device for the dataset builder
```

Possible next steps: launch several LM iterations without host round trips;
store the per-point geometry in half precision; tune block sizes.

## Pilot results (300 asteroids, `runs/pilot300`)

- **Sample.** 286 of 300 asteroids succeeded. The 14 failures are HTTP 503 errors
  from the data services; deleting their JSON files and re-running retries them.
- **Agreement.** The ellipsoid period matches DH2026 (within 5e-4) for 92.0 % of
  asteroids. The mirror-aware pole is within 30° for 82.9 % of all asteroids, and
  within 15° for 61.5 %.
- **Cross-validation.** 5-fold, with a calibrated gradient-boosted classifier for
  "the ellipsoid is enough".

| Tolerance | Base rate ok | Model AUC | Best single-feature rule AUC | Skipped objects that were wrong, at 45 % skipped: model / rule / random |
|---|---|---|---|---|
| 30° | 82.9 % | 0.72 | 0.55 | 6.2 % / 11.6 % / 17.1 % |
| 15° | 61.5 % | 0.70 | 0.67 | 24.0 % / 24.0 % / 38.5 % |

- **Rule chosen.** The best single-feature rule on the training folds is n_points
  or the uniqueness ratio.
- **Δβ correction.** The β RMSE falls only from 24.9° to 22.9°. The 80 % quantile
  interval covers 60–62 % of cases, so the bands are too narrow at this sample size.
- **Reading.** There is learnable structure. At the 30° tolerance the model halves
  the miss rate of the best simple rule over most of the savings range. At 15° it is
  no better than counting points. The Δβ regression needs more data. Curves are in
  `runs/pilot300/_savings_curve_tol{15,30}.png`.

## Final results (1,286 asteroids, `runs/set1000`)

- **Sample.** The pilot plus a second stratified sample (seed 1), 2 h ≤ P ≤ 100 h.
  All 1,286 succeeded.
- **Photometry per asteroid.**
  - AstDyS rwo: Catalina, Mt. Lemmon, Pan-STARRS, ZTF, USNO, and ATLAS c/o.
  - Gaia DR3 SSO, through the ARI Heidelberg TAP mirror (rows identical to ESA's
    for (1000)), with ESA as fallback.
  - TESS from TSSYS-DR1 (Pál et al. 2020, `archive.konkoly.hu/pub/tssys/dr1`) for
    the 182 asteroids in DR1. Each sector is a separate block and only flag-0
    points are kept. Our TESS–asteroid distances, heliocentric distances and phase
    angles match the DR1 file columns to 6e-6 AU and 0.0005°.
- **Effect of TESS** (the 182 asteroids, without → with TESS). Median points
  1,076 → 1,774. Period agreement 91.2 % → 92.3 %. Pole within 15°: 66.5 % → 63.2 %.
  Pole within 30°: 83.5 % → 84.1 %. These changes are within noise, consistent with
  DH2026's remark that the 30-min TESS data can spoil some solutions.
- **Agreement with DH2026.** The ellipsoid period matches for 94.0 % of asteroids.
  The mirror-aware pole is within 30° for 85.5 % and within 15° for 62.9 %.
- **Cross-validation.** 5-fold; "random" means skipping in random order.

| Tolerance | Model AUC | Best single-feature rule AUC | Wrong among skipped, skipping 25 / 45 / 65 % (model) | Same for the rule | Random |
|---|---|---|---|---|---|
| 15° | **0.77** | 0.53 | 12.1 / 17.6 / 23.3 % | 33.2 / 33.3 / 37.3 % | 37.1 % |
| 30° | **0.80** | 0.69 | 2.5 / 4.0 / 6.0 % | 8.1 / 8.3 / 9.3 % | 14.5 % |

- **Δ-learning for β** (objects whose period agrees). The mean absolute β error
  falls from 12.6° (ellipsoid) to 10.8–10.9° (ellipsoid + learned Δβ). The
  conformalized 10–90 % band covers 80.2–81.1 % of cases, with a median width of
  29°.
- **Spin-sense reversal.** The ellipsoid pole is in the opposite hemisphere for 26
  of the asteroids whose period agrees. The classifier AUC is 0.74–0.76. These
  flips produce most of the β RMSE tail.
- **Ablation** (before TESS was added; AUC at 15° / 30°):
  - all features: 0.78 / 0.80;
  - without the pole-ambiguity features: 0.77 / 0.81;
  - data features only: 0.61 / 0.68.

  The cheap model's own outputs carry most of the predictive power, as the
  Δ-learning premise assumes.
- **Reading** (proposal slide 7). At 30° tolerance, skipping the convex search for
  the 45 % of asteroids the model trusts most accepts a wrong result for 4.0 % of
  them. The best simple rule gives 8.3 %, and random skipping 14.5 %. At 15° the
  model is far better than any single-feature rule (AUC 0.77 vs 0.53).
- **Curves.** `runs/set1000/_savings_curve_tol{15,30}.png`. The no-TESS records of
  the 182 asteroids are kept in `runs/set1000_notess/`.
- **Two DH2026 data sources not obtainable** (checked 2026-11-10).
  - **ATLAS SSC v2:** `astroportal.ifa.hawaii.edu` timed out from two different networks on
    every attempt.
  - **ASAS-SN asteroid photometry** (Hanuš et al. 2021, J/A+A/654/A48): it exists
    only at CDS. `cdsarc.cds.unistra.fr` failed over HTTPS and FTP from both
    machines and from an external fetcher. The VizieR mirrors (CfA, IDIA) redirect
    to plain-HTTP endpoints that time out, and the others do not respond.

  When CDS is back, `fetch` functions for these can follow the TESS pattern in
  `survey.py`. Until then, ATLAS comes from the MPC/AstDyS rwo files, and Δ for
  bright asteroids partly reflects this data difference.
