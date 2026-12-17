"""Real survey photometry: AstDyS rwo / Gaia DR3 parsing, Horizons geometry, cleaning.

Selection follows Ďurech & Hanuš 2026 (arXiv:2610.06082, Sect. 2): MPC photometry
from the AstDyS rwo files for Catalina (703), Mt. Lemmon (G96), Pan-STARRS 1/2
(F51, F52), ZTF (I41) and USNO (786), only magnitudes reported to two decimals
and observed before 2024. Each observatory x filter is one block with a free
scale (internally calibrated, arbitrary shift between blocks). ATLAS is taken
from rwo as well if requested (DH2026 used the ATLAS SSC v2 instead), and Gaia
DR3 from the Gaia archive. Outliers are removed by 3-sigma clipping against a
per-block phase curve, as in Hanuš et al. 2011.
"""
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from .data import LightcurveSet

C_AU_PER_DAY = 173.1446326846693
USER_AGENT = "ellinv/0.1 (asteroid lightcurve inversion research)"

DH2026_CODES = {"703": "Catalina", "G96": "MtLemmon", "F51": "PS", "F52": "PS", "I41": "ZTF", "786": "USNO"}
ATLAS_CODES = {"T05": "ATLAS", "T08": "ATLAS", "M22": "ATLAS", "W68": "ATLAS", "R17": "ATLAS"}
DEFAULT_MIN_POINTS = 20
GAIA_MIN_POINTS = 10

# TAI-UTC (s) from the IERS leap-second table, start JD (UTC) of each step.
_LEAP = [(2441317.5, 10), (2441499.5, 11), (2441683.5, 12), (2442048.5, 13), (2442413.5, 14),
         (2442778.5, 15), (2443144.5, 16), (2443509.5, 17), (2443874.5, 18), (2444239.5, 19),
         (2444786.5, 20), (2445151.5, 21), (2445516.5, 22), (2446247.5, 23), (2447161.5, 24),
         (2447892.5, 25), (2448257.5, 26), (2448804.5, 27), (2449169.5, 28), (2449534.5, 29),
         (2450083.5, 30), (2450630.5, 31), (2451179.5, 32), (2453736.5, 33), (2454832.5, 34),
         (2456109.5, 35), (2457204.5, 36), (2457754.5, 37)]


def utc_to_tdb(jd_utc):
    """UTC -> TT (= TDB to < 2 ms, irrelevant here). Before 1972 uses TAI-UTC = 10 s."""
    jd_utc = np.asarray(jd_utc, float)
    starts = np.array([s for s, _ in _LEAP])
    dat = np.array([d for _, d in _LEAP], float)
    i = np.clip(np.searchsorted(starts, jd_utc, side="right") - 1, 0, None)
    return jd_utc + (dat[i] + 32.184) / 86400.0


def _jd(y, m, d):
    """Gregorian calendar date (fractional day) -> JD."""
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    jdn = d // 1 + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn - 0.5 + (d % 1)


@dataclass
class Photometry:
    jd_utc: np.ndarray
    mag: np.ndarray
    band: np.ndarray       # str
    source: np.ndarray     # str, e.g. "ZTF", "Gaia"
    observer: np.ndarray   # Horizons observer id per point: "399" (geocentre) or "-139479" (Gaia)
    meta: dict = field(default_factory=dict)

    def concat(self, other):
        return Photometry(*(np.concatenate([getattr(self, k), getattr(other, k)])
                            for k in ("jd_utc", "mag", "band", "source", "observer")),
                          meta={**self.meta, **other.meta})


# ---------------------------------------------------------------- rwo (AstDyS)
_RWO_TAIL = re.compile(r"\s([0-9A-Z]\d\d)\s+-?[\d.]+\s+\d\s+\d\s*$")


def parse_rwo(text, codes=None, before_year=2024, two_decimals=True):
    """Optical observations from an AstDyS .rwo file -> Photometry (geocentric observer).

    The magnitude field is the fixed-width column under the "Val B" header
    (e.g. "16.43G" or "16.4 V"); only rows whose value has two decimals are kept
    when two_decimals is True, following DH2026.
    """
    codes = DH2026_CODES if codes is None else codes
    lines = text.splitlines()
    hdr = next(l for l in lines if l.startswith("! Design"))
    imag = hdr.index("Val")
    jd, mag, band, src = [], [], [], []
    for l in lines:
        if not l.startswith(" ") or len(l) < imag + 6:
            continue
        m = _RWO_TAIL.search(l)
        if not m or m.group(1) not in codes:
            continue
        y, mo, d = int(l[17:22]), int(l[22:25]), float(l[25:42].split()[0])
        if before_year is not None and y >= before_year:
            continue
        mm = re.match(r"(\d+)\.(\d+)\s?([A-Za-z]?)", l[imag:imag + 7])
        if not mm or (two_decimals and len(mm.group(2)) != 2):
            continue
        jd.append(_jd(y, mo, d))
        mag.append(float(f"{mm.group(1)}.{mm.group(2)}"))
        band.append(mm.group(3) or "?")
        src.append(codes[m.group(1)])
    n = len(jd)
    return Photometry(np.array(jd), np.array(mag), np.array(band, dtype=object),
                      np.array(src, dtype=object), np.full(n, "399", dtype=object))


def _atomic_write(path, text):
    """Write via a temp file + rename so concurrent loaders never see a partial file."""
    tmp = f"{path}.{os.getpid()}.{id(text)}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


import http.client as _http
import threading as _thr
import urllib.error

_conns = _thr.local()          # per-thread persistent (keep-alive) connections, one per host


def _request(url, data, timeout):
    """One HTTP(S) request over a reused connection; follows up to 3 redirects.
    Raises urllib.error.HTTPError for status >= 400 (same behaviour as urlopen)."""
    for _ in range(4):
        u = urllib.parse.urlsplit(url)
        key = (u.scheme, u.netloc)
        pool = getattr(_conns, "pool", None)
        if pool is None:
            pool = _conns.pool = {}
        hdr = {"User-Agent": USER_AGENT, "Connection": "keep-alive", "Accept-Encoding": "identity"}
        if data is not None:
            hdr["Content-Type"] = "application/x-www-form-urlencoded"
        path = (u.path or "/") + ("?" + u.query if u.query else "")
        for attempt in range(2):           # a kept connection may have been closed by the server
            c = pool.get(key)
            if c is None:
                cls = _http.HTTPSConnection if u.scheme == "https" else _http.HTTPConnection
                c = pool[key] = cls(u.netloc, timeout=timeout)
            try:
                c.request("POST" if data is not None else "GET", path, body=data, headers=hdr)
                r = c.getresponse()
                body = r.read()
                break
            except (_http.RemoteDisconnected, _http.CannotSendRequest, _http.ResponseNotReady,
                    BrokenPipeError, ConnectionResetError) :
                c.close(); pool.pop(key, None)
                if attempt == 1:
                    raise
            except Exception:
                c.close(); pool.pop(key, None)
                raise
        if r.getheader("Connection", "").lower() == "close":
            c.close(); pool.pop(key, None)
        if r.status in (301, 302, 303, 307, 308) and r.getheader("Location"):
            url = urllib.parse.urljoin(url, r.getheader("Location"))
            if r.status == 303:
                data = None
            continue
        if r.status >= 400:
            raise urllib.error.HTTPError(url, r.status, r.reason, r.headers, None)
        return body.decode("utf-8", "replace")
    raise urllib.error.URLError("too many redirects: " + url)


def _get(url, data=None, timeout=120, retries=4):
    for k in range(retries):
        try:
            return _request(url, data, timeout)
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == retries - 1:
                raise
            time.sleep(10 * (k + 1))
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(10 * (k + 1))


def fetch_rwo(number, cache_dir):
    path = os.path.join(cache_dir, f"{number}.rwo")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        txt = _get(f"https://newton.spacedys.com/~astdys2/mpcobs/numbered/{int(number) // 1000}/{number}.rwo")
        _atomic_write(path, txt)
    return open(path).read()


# ---------------------------------------------------------------- Gaia DR3
# ARI Heidelberg mirrors gaiadr3.sso_observation (identical rows for (1000) Piazzia, checked
# 2026-11-10) and is much less loaded than the ESA archive, which returned 503/429 under load.
GAIA_TAPS = ("https://gaia.ari.uni-heidelberg.de/tap/sync", "https://gea.esac.esa.int/tap-server/tap/sync")
import threading as _threading
_GAIA_SLOTS = _threading.BoundedSemaphore(int(os.environ.get("ELLINV_GAIA_SLOTS", 2)))   # concurrent Gaia queries


def fetch_gaia(number, cache_dir):
    """Gaia DR3 SSO photometry (epoch_utc in JD - 2455197.5, per-CCD rows; see parse_gaia)."""
    path = os.path.join(cache_dir, f"{number}_gaia.csv")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        q = ("SELECT epoch_utc, g_mag, g_flux, g_flux_error FROM gaiadr3.sso_observation "
             f"WHERE number_mp = {int(number)}")
        data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
        err = None
        with _GAIA_SLOTS:
            for url in GAIA_TAPS:
                try:
                    txt = _get(url, data=data, retries=3)
                    if txt.startswith("epoch_utc"):
                        _atomic_write(path, txt)
                        break
                    err = RuntimeError("Gaia TAP error: " + txt[:200])
                except Exception as e:
                    err = e
            else:
                raise err
    return open(path).read()


def parse_gaia(text, transit_gap_days=0.01):
    """One point per transit: sso_observation has a row per CCD with the transit G magnitude
    repeated, so rows closer than transit_gap_days are merged (mean epoch, first magnitude)."""
    rows = [l.split(",") for l in text.strip().splitlines()[1:]]
    rows = [r for r in rows if r[1] not in ("", "null")]
    if not rows:
        return Photometry(*(np.array([], dtype=d) for d in (float, float, object, object, object)))
    t = np.array([float(r[0]) for r in rows]) + 2455197.5
    g = np.array([float(r[1]) for r in rows])
    o = np.argsort(t)
    t, g = t[o], g[o]
    grp = np.concatenate([[0], np.cumsum(np.diff(t) > transit_gap_days)])
    jd = np.array([t[grp == k].mean() for k in range(grp[-1] + 1)])
    g = np.array([g[grp == k][0] for k in range(grp[-1] + 1)])
    n = len(jd)
    return Photometry(jd, g, np.full(n, "G", dtype=object), np.full(n, "Gaia", dtype=object),
                      np.full(n, "-139479", dtype=object))


# ---------------------------------------------------------------- TESS (TSSYS-DR1, Pál et al. 2020)
TESS_DR1 = "https://archive.konkoly.hu/pub/tssys/dr1/lightcurves_spectra/{}.lc"
TESS_HORIZONS_ID = "-95"


def fetch_tess(number, cache_dir):
    """TESS full-frame-image photometry from TSSYS-DR1 (sectors 1-13, ~9900 asteroids).
    Returns the file text, or "" if the asteroid is not in DR1 (cached as an empty file)."""
    path = os.path.join(cache_dir, f"{number}_tess.lc")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        try:
            txt = _get(TESS_DR1.format(int(number)), retries=2)
            if "404 Not Found" in txt[:300]:
                txt = ""
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            txt = ""
        _atomic_write(path, txt)
    return open(path).read()


def parse_tess(text, sector_gap_days=5.0):
    """Good points (flag 0) of a TSSYS-DR1 light curve. Columns (README): 2 JD, 5 TESS mag,
    10 flags. Each sector (separated by > sector_gap_days) becomes its own block, as TESS
    FFI photometry is calibrated per sector. The README calls column 2 "JD of TESS
    observations"; we treat it as UTC JD (TT/TDB differ by about a minute)."""
    rows = [l.split() for l in text.splitlines() if l.strip()]
    rows = [r for r in rows if len(r) >= 13 and int(r[9]) == 0]
    if not rows:
        return Photometry(*(np.array([], dtype=d) for d in (float, float, object, object, object)))
    t = np.array([float(r[1]) for r in rows])
    m = np.array([float(r[4]) for r in rows])
    o = np.argsort(t)
    t, m = t[o], m[o]
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > sector_gap_days)])
    n = len(t)
    return Photometry(t, m, np.array([f"S{k}" for k in seg], dtype=object),
                      np.full(n, "TESS", dtype=object), np.full(n, TESS_HORIZONS_ID, dtype=object))


# ---------------------------------------------------------------- Horizons geometry
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"


def horizons_vectors(command, jd_start, jd_stop, step="1d", cache_dir=None):
    """Heliocentric ecliptic-J2000 positions (AU) on a regular TDB grid. Returns (jd, xyz)."""
    key = f"vec_{re.sub(r'[^0-9A-Za-z-]', '_', command)}_{jd_start:.1f}_{jd_stop:.1f}_{step}.json"
    path = os.path.join(cache_dir, key) if cache_dir else None
    if path and os.path.exists(path):
        d = json.load(open(path))
    else:
        params = dict(format="json", COMMAND=f"'{command}'", EPHEM_TYPE="VECTORS", CENTER="'@10'",
                      START_TIME=f"'JD{jd_start:.4f}'", STOP_TIME=f"'JD{jd_stop:.4f}'",
                      STEP_SIZE=f"'{step}'", REF_PLANE="ECLIPTIC", VEC_TABLE="1",
                      OUT_UNITS="AU-D", CSV_FORMAT="YES", VEC_CORR="NONE", TIME_TYPE="TDB")
        res = json.loads(_get(HORIZONS + "?" + urllib.parse.urlencode(params)))
        body = res["result"]
        if "$$SOE" not in body:
            raise RuntimeError("Horizons error: " + body[:500])
        rows = body.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
        vals = [[float(x) for x in (r.split(",")[0], *r.split(",")[2:5])] for r in rows]
        d = dict(jd=[v[0] for v in vals], xyz=[v[1:] for v in vals])
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            _atomic_write(path, json.dumps(d))
    return np.array(d["jd"]), np.array(d["xyz"])


def _interp(jd_grid, xyz, jd):
    from scipy.interpolate import CubicSpline
    return CubicSpline(jd_grid, xyz, axis=0)(jd)


# Fixed observer ephemeris grids (TDB JD range, step), shared by all asteroids so that each
# asteroid needs a single Horizons request (its own orbit). Earth: 1990-2025; Gaia: the DR3
# span 2014-07..2017-05; TESS: DR1 sectors 1-13, 2018-07..2019-07.
OBSERVER_GRIDS = {"399": (2447892.5, 2460676.5, "1d"),
                  "-139479": (2456835.5, 2457905.5, "6h"),     # DR3 2014-07-25..2017-05-28 + padding
                  TESS_HORIZONS_ID: (2458320.5, 2458700.5, "6h")}


def geometry(target, phot, cache_dir=None, pad_days=5.0):
    """Light-time-corrected epochs and asteroid-centric Sun/observer unit vectors."""
    t_tdb = utc_to_tdb(phot.jd_utc)
    lo, hi = t_tdb.min() - pad_days, t_tdb.max() + pad_days
    ja, ra = horizons_vectors(f"{target};", lo, hi, cache_dir=cache_dir)
    r_obs = np.empty((len(t_tdb), 3))
    for obs in np.unique(phot.observer):
        m = phot.observer == obs
        lo_o, hi_o = t_tdb[m].min() - 1.0, t_tdb[m].max() + 1.0
        g = OBSERVER_GRIDS.get(obs)
        if g and g[0] <= lo_o and hi_o <= g[1]:
            # one shared ephemeris per observer for every asteroid (cached once)
            jo, ro = horizons_vectors(obs, g[0], g[1], step=g[2], cache_dir=cache_dir)
        else:
            jo, ro = horizons_vectors(obs, lo_o, hi_o, step="1d" if obs == "399" else "6h",
                                      cache_dir=cache_dir)
        r_obs[m] = _interp(jo, ro, t_tdb[m])
    tau = np.zeros(len(t_tdb))
    for _ in range(3):                                      # light-time iteration
        r_ast = _interp(ja, ra, t_tdb - tau)
        tau = np.linalg.norm(r_obs - r_ast, axis=1) / C_AU_PER_DAY
    to_sun, to_obs = -r_ast, r_obs - r_ast
    return t_tdb - tau, to_sun, to_obs


# ---------------------------------------------------------------- assembly and cleaning
def build_lightcurves(target, phot, cache_dir=None, clip_sigma=3.0, min_points=None, verbose=True):
    """Photometry -> cleaned LightcurveSet; one block per (source, band)."""
    t, to_sun, to_obs = geometry(target, phot, cache_dir)
    r, delta = np.linalg.norm(to_sun, axis=1), np.linalg.norm(to_obs, axis=1)
    red = phot.mag - 5.0 * np.log10(r * delta)
    cosa = np.einsum("ij,ij->i", to_sun, to_obs) / (r * delta)
    alpha = np.degrees(np.arccos(np.clip(cosa, -1, 1)))
    keys = np.array([f"{s}:{b}" for s, b in zip(phot.source, phot.band)], dtype=object)
    keep = np.zeros(len(t), bool)
    sig_mag = np.zeros(len(t))
    report = {}
    for k in sorted(set(keys)):
        idx = np.flatnonzero(keys == k)
        need = min_points or (GAIA_MIN_POINTS if k.startswith("Gaia") else DEFAULT_MIN_POINTS)
        good = np.ones(idx.size, bool)
        X = np.stack([np.ones(idx.size), alpha[idx], np.exp(-alpha[idx] / 5.0)], 1)
        s = np.nan
        for _ in range(10):
            if good.sum() < need:
                break
            coef, *_ = np.linalg.lstsq(X[good], red[idx[good]], rcond=None)
            allres = red[idx] - X @ coef
            s = 1.4826 * np.median(np.abs(allres[good] - np.median(allres[good])))
            new = np.abs(allres) < clip_sigma * s
            if np.array_equal(new, good):
                break
            good = new
        if good.sum() >= need:
            keep[idx[good]] = True
            sig_mag[idx] = max(s, 0.01)
        report[k] = dict(n_raw=int(idx.size), n_kept=int(good.sum()) if good.sum() >= need else 0,
                         sigma_mag=round(float(s), 3) if good.sum() >= need else None)
    if verbose:
        for k, v in report.items():
            print(f"  block {k:14s} raw {v['n_raw']:5d} kept {v['n_kept']:5d} sigma {v['sigma_mag']}")
    names = sorted({keys[i] for i in np.flatnonzero(keep)})
    block = np.array([names.index(k) for k in keys[keep]])
    lcs = LightcurveSet.from_arrays(t[keep], 10 ** (-0.4 * red[keep]), block,
                                    to_sun[keep], to_obs[keep], sig_mag[keep])
    lcs.block_names = names
    lcs.block_report = report
    return lcs
