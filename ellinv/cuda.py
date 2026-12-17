"""Fused CUDA kernel for batched ellipsoid fits across many asteroids.

Why: the CuPy path in ``batch.py`` materialises the Jacobian (B x 9 x N floats) in
GPU memory every LM iteration and runs dozens of small elementwise kernels, so it is
memory-bound. Here one CUDA thread block handles one problem (asteroid x trial
period x starting point):

  pass 1  threads loop over that asteroid's points, compute the model m and its 9
          derivatives in registers, and accumulate the per-survey-block sums
          N_j = sum w m F, D_j = sum w m^2 and their parameter derivatives;
  pass 2  recompute m, dm, form r = (s_j m - F)/sigma and the full Jacobian row
          (including d s_j / d theta: variable projection), and accumulate the 45
          upper-triangle entries of J^T J, the 9 entries of J^T r, and chi^2.

Nothing of size N leaves the chip; per problem only 55 numbers are written. The
damped 9x9 LM step and accept/reject logic stay in vectorised CuPy (cheap, B rows).

Several asteroids go into one launch: their photometry is concatenated, with point
offsets and per-asteroid block counts. Points are sorted by block inside each
asteroid so that each thread changes block only a few times and flushes its pass-1
partial sums to shared memory rarely.

Precision: rotation phase in float64 reduced mod 2 pi (as in batch.py), model and
per-thread accumulation in float32, block-level reduction and outputs in float64.
``batch.lm_batch`` is the reference implementation (tests compare against it).
"""
import numpy as np

from .batch import CLIP, NPAR, fold

NBMAX = 16          # max survey blocks per asteroid
THREADS = 128
NOUT = 55           # 45 (J^T J upper) + 9 (J^T r) + 1 (chi2)

_SRC = r"""
#define NBMAX %(NBMAX)d
#define NPAR 9
#define NOUT 55
#define DEG 0.017453292519943295f
#define TWOPI 6.283185307179586

struct Prob {
    float cl, sl, ct, st, a, b, wa, wb, eu, ev, A0, D, k, K;
    float w_hi, w_lo, phi0, P;   // omega = 2 pi / P split into float hi + lo parts
};

__device__ __forceinline__ Prob make_prob(const double* x) {
    Prob p;
    float lam = (float)x[0] * DEG, th = (90.0f - (float)x[1]) * DEG;
    p.cl = cosf(lam); p.sl = sinf(lam); p.ct = cosf(th); p.st = sinf(th);
    p.eu = expf((float)x[3]); p.ev = expf((float)x[4]);
    p.b = 1.0f + p.eu; p.a = p.b * (1.0f + p.ev);
    p.wa = 1.0f / (p.a * p.a); p.wb = 1.0f / (p.b * p.b);
    p.A0 = expf((float)x[5]); p.D = expf((float)x[6]); p.k = (float)x[7];
    p.K = 1.5707963267948966f * p.a * p.b;
    double w = TWOPI / x[8];
    p.w_hi = (float)w; p.w_lo = (float)(w - (double)p.w_hi);
    p.phi0 = (float)(x[2] * 0.017453292519943295); p.P = (float)x[8];
    return p;
}

// body-frame vector of v and (optionally) its derivatives wrt lam, beta (per deg), phi
__device__ __forceinline__ void body(const Prob& p, float c, float s, float vx, float vy, float vz,
                                     float* o, float* dl, float* db, float* dp, bool jac) {
    float x1 = p.cl * vx + p.sl * vy, y1 = -p.sl * vx + p.cl * vy;
    float x2 = p.ct * x1 - p.st * vz, z2 = p.st * x1 + p.ct * vz;
    o[0] = c * x2 + s * y1; o[1] = -s * x2 + c * y1; o[2] = z2;
    if (jac) {
        dl[0] = DEG * (c * p.ct * y1 - s * x1); dl[1] = DEG * (-s * p.ct * y1 - c * x1); dl[2] = DEG * p.st * y1;
        db[0] = DEG * c * z2; db[1] = -DEG * s * z2; db[2] = -DEG * x2;
        dp[0] = o[1]; dp[1] = -o[0]; dp[2] = 0.0f;
    }
}

// model m and dm[9] at point i
// rotation phase phi0 + omega t (mod 2 pi) in float, accurate to ~1e-6 rad although omega t
// reaches ~1e5 rad: exact product error via fma, t and omega split into hi + lo floats
#define TWOPI_HI 6.28318548202514648f
#define TWOPI_LO -1.7484555314695172e-7f
__device__ __forceinline__ float phase(const Prob& p, float th, float tl) {
    float prod = p.w_hi * th;
    float err = fmaf(p.w_hi, th, -prod);
    float cross = fmaf(p.w_hi, tl, p.w_lo * th);
    float n = rintf(prod * 0.15915494309189535f);
    float r = fmaf(-n, TWOPI_HI, prod);
    r = fmaf(-n, TWOPI_LO, r);
    return r + err + cross + p.phi0;
}

__device__ __forceinline__ float point_model(const Prob& p, int i, const float* thi, const float* tlo, const float* tt,
        const float* E3, const float* S3, const float* alpha, float* dm, bool jac) {
    float ph = phase(p, thi[i], tlo[i]);
    float c, s;
    __sincosf(ph - 6.28318530718f * rintf(ph * 0.15915494309189535f), &s, &c);
    float e[3], el[3], eb[3], ep[3], v[3], vl[3], vb[3], vp[3];
    body(p, c, s, E3[3*i], E3[3*i+1], E3[3*i+2], e, el, eb, ep, jac);
    body(p, c, s, S3[3*i], S3[3*i+1], S3[3*i+2], v, vl, vb, vp, jac);
    float W[3] = {p.wa, p.wb, 1.0f};
    float E = W[0]*e[0]*e[0] + W[1]*e[1]*e[1] + e[2]*e[2];
    float S = W[0]*v[0]*v[0] + W[1]*v[1]*v[1] + v[2]*v[2];
    float X = W[0]*e[0]*v[0] + W[1]*e[1]*v[1] + e[2]*v[2];
    float R = sqrtf(E * S), sqS = sqrtf(S);
    float L = p.K * (R + X) / sqS;
    float al = alpha[i];
    float g = expf(-al / p.D);
    float f = p.A0 * g + p.k * al + 1.0f;
    if (jac) {
        float LE = p.K * sqS / (2.0f * R), LX = p.K / sqS;
        float LS = p.K * (E / (2.0f * R * sqS) - (R + X) / (2.0f * S * sqS));
        #define DLROT(de, ds) (LE * 2.0f * (W[0]*e[0]*de[0] + W[1]*e[1]*de[1] + e[2]*de[2]) \
            + LS * 2.0f * (W[0]*v[0]*ds[0] + W[1]*v[1]*ds[1] + v[2]*ds[2]) \
            + LX * (W[0]*(de[0]*v[0] + e[0]*ds[0]) + W[1]*(de[1]*v[1] + e[1]*ds[1]) + de[2]*v[2] + e[2]*ds[2]))
        float dLl = DLROT(el, vl), dLb = DLROT(eb, vb), dLp = DLROT(ep, vp);
        #undef DLROT
        float dLwa = LE*e[0]*e[0] + LS*v[0]*v[0] + LX*e[0]*v[0];
        float dLwb = LE*e[1]*e[1] + LS*v[1]*v[1] + LX*e[1]*v[1];
        float dLa = L / p.a - 2.0f * dLwa / (p.a*p.a*p.a);
        float dLbb = L / p.b - 2.0f * dLwb / (p.b*p.b*p.b);
        float dphidP = -6.28318530718f * tt[i] / (p.P * p.P);
        dm[0] = dLl * f; dm[1] = dLb * f; dm[2] = dLp * DEG * f;
        dm[3] = (dLa * (1.0f + p.ev) * p.eu + dLbb * p.eu) * f;
        dm[4] = dLa * p.b * p.ev * f;
        dm[5] = L * p.A0 * g; dm[6] = L * p.A0 * g * al / p.D; dm[7] = L * al;
        dm[8] = dLp * dphidP * f;
    }
    return L * f;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

template <bool JAC>
__device__ __forceinline__ void accum_body(
    const double* __restrict__ Xp, const int* __restrict__ aid,
    const int* __restrict__ off, const int* __restrict__ nblk,
    const float* __restrict__ thi, const float* __restrict__ tlo, const float* __restrict__ tt,
    const float* __restrict__ E3, const float* __restrict__ S3,
    const float* __restrict__ alpha, const float* __restrict__ flux,
    const float* __restrict__ w, const float* __restrict__ isig, const int* __restrict__ blk,
    double* __restrict__ out)
{
    constexpr int NACC = JAC ? 2 + 2*NPAR : 2;
    __shared__ float bs[NBMAX][2 + 2*NPAR];     // N, D, dN[9], dD[9]
    __shared__ float sc[NBMAX], dsc[NBMAX][NPAR];
    __shared__ double red[NOUT];
    const int pid = blockIdx.x, tid = threadIdx.x;
    const int a = aid[pid], i0 = off[a], i1 = off[a + 1], nb = nblk[a];
    const Prob p = make_prob(Xp + (size_t)pid * NPAR);
    for (int q = tid; q < NBMAX * (2 + 2*NPAR); q += blockDim.x) (&bs[0][0])[q] = 0.0f;
    if (tid < NOUT) red[tid] = 0.0;
    __syncthreads();

    // ---- pass 1: per-block sums (flush when this thread's block changes)
    float acc[NACC]; int cur = -1;
    float dm[NPAR];
    #pragma unroll
    for (int q = 0; q < NACC; q++) acc[q] = 0.0f;
    // Jacobian pass: each thread takes a contiguous run of (block-sorted) points, so it crosses
    // few block boundaries and the threads' shared-memory flushes do not collide (4x faster);
    // the chi2-only pass keeps the strided, coalesced loop (it accumulates only two sums).
    const int per_ = JAC ? (i1 - i0 + blockDim.x - 1) / blockDim.x : 1;
    const int start_ = JAC ? i0 + tid * per_ : i0 + tid;
    const int stop_ = JAC ? min(i0 + (tid + 1) * per_, i1) : i1;
    const int step_ = JAC ? 1 : blockDim.x;
    for (int i = start_; i < stop_; i += step_) {
        int j = blk[i];
        if (j != cur) {
            if (cur >= 0) {
                #pragma unroll
                for (int q = 0; q < NACC; q++) { atomicAdd(&bs[cur][q], acc[q]); acc[q] = 0.0f; }
            }
            cur = j;
        }
        float m = point_model(p, i, thi, tlo, tt, E3, S3, alpha, dm, JAC);
        float wi = w[i], wm = wi * m, F = flux[i];
        acc[0] += wm * F; acc[1] += wm * m;
        if (JAC) {
            #pragma unroll
            for (int k = 0; k < NPAR; k++) { acc[2 + k] += wi * dm[k] * F; acc[2 + NPAR + k] += 2.0f * wm * dm[k]; }
        }
    }
    if (cur >= 0) {
        #pragma unroll
        for (int q = 0; q < NACC; q++) atomicAdd(&bs[cur][q], acc[q]);
    }
    __syncthreads();
    if (tid < nb) {
        float Dj = bs[tid][1] > 0.0f ? bs[tid][1] : 1.0f;
        float s = bs[tid][0] / Dj;
        sc[tid] = s;
        if (JAC) {
            #pragma unroll
            for (int k = 0; k < NPAR; k++) dsc[tid][k] = (bs[tid][2 + k] - s * bs[tid][2 + NPAR + k]) / Dj;
        }
    }
    __syncthreads();

    // ---- pass 2: residuals, J^T J (upper), J^T r, chi2
    constexpr int NA = JAC ? NOUT : 1;
    float A[NA];
    #pragma unroll
    for (int q = 0; q < NA; q++) A[q] = 0.0f;
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        int j = blk[i];
        float m = point_model(p, i, thi, tlo, tt, E3, S3, alpha, dm, JAC);
        float is = isig[i];
        float r = (sc[j] * m - flux[i]) * is;
        A[NA - 1] += r * r;
        if (JAC) {
            float J[NPAR];
            #pragma unroll
            for (int k = 0; k < NPAR; k++) J[k] = (sc[j] * dm[k] + dsc[j][k] * m) * is;
            int q = 0;
            #pragma unroll
            for (int k = 0; k < NPAR; k++) {
                #pragma unroll
                for (int l = k; l < NPAR; l++) A[q++] += J[k] * J[l];
                A[45 + k] += J[k] * r;
            }
        }
    }
    const int lane = tid & 31;
    #pragma unroll
    for (int q = 0; q < NA; q++) {
        float v = warp_sum(A[q]);
        int slot = JAC ? q : 54;
        if (lane == 0) atomicAdd(&red[slot], (double)v);
    }
    __syncthreads();
    if (tid < NOUT) out[(size_t)pid * NOUT + tid] = red[tid];
}

// Single-pass normal equations. With per-block sums (w = 1/sigma^2)
//   N = sum w m F, D = sum w m^2, Smd = sum w m dm, dN = sum w F dm, Sdd = sum w dm dm^T
// and s = N/D, ds = (dN - 2 s Smd)/D, the profiled-scale Jacobian J_i = (s dm_i + m_i ds)/sigma_i gives
//   J^T J = sum_blocks [ s^2 Sdd + s (Smd ds^T + ds Smd^T) + D ds ds^T ],  J^T r = sum_blocks (s^2 Smd - s dN)
// so the model derivatives are computed once per point. chi2 (for accepting steps) comes from the
// two-pass chi kernel, which sums residuals directly and is more accurate.
#define NBS (2 + 2*NPAR + 45)
__device__ __forceinline__ void jac1_body(
    const double* __restrict__ Xp, const int* __restrict__ aid,
    const int* __restrict__ off, const int* __restrict__ nblk,
    const float* __restrict__ thi, const float* __restrict__ tlo, const float* __restrict__ tt,
    const float* __restrict__ E3, const float* __restrict__ S3,
    const float* __restrict__ alpha, const float* __restrict__ flux,
    const float* __restrict__ w, const float* __restrict__ isig, const int* __restrict__ blk,
    double* __restrict__ out)
{
    __shared__ float bs[NBMAX][NBS];
    const int pid = blockIdx.x, tid = threadIdx.x;
    const int a = aid[pid], i0 = off[a], i1 = off[a + 1], nb = nblk[a];
    const Prob p = make_prob(Xp + (size_t)pid * NPAR);
    for (int q = tid; q < NBMAX * NBS; q += blockDim.x) (&bs[0][0])[q] = 0.0f;
    __syncthreads();
    float acc[NBS]; int cur = -1;
    float dm[NPAR];
    #pragma unroll
    for (int q = 0; q < NBS; q++) acc[q] = 0.0f;
    const int per_ = (i1 - i0 + blockDim.x - 1) / blockDim.x;   // contiguous run of points per thread
    for (int i = i0 + tid * per_, iend_ = min(i0 + (tid + 1) * per_, i1); i < iend_; i++) {
        int j = blk[i];
        if (j != cur) {
            if (cur >= 0) {
                #pragma unroll
                for (int q = 0; q < NBS; q++) { atomicAdd(&bs[cur][q], acc[q]); acc[q] = 0.0f; }
            }
            cur = j;
        }
        float m = point_model(p, i, thi, tlo, tt, E3, S3, alpha, dm, true);
        float wi = w[i], F = flux[i], wm = wi * m, wF = wi * F;
        acc[0] += wm * F; acc[1] += wm * m;
        int q = 2 + 2*NPAR;
        #pragma unroll
        for (int k = 0; k < NPAR; k++) {
            acc[2 + k] += wm * dm[k];            // Smd
            acc[2 + NPAR + k] += wF * dm[k];     // dN
            float wd = wi * dm[k];
            #pragma unroll
            for (int l = k; l < NPAR; l++) acc[q++] += wd * dm[l];   // Sdd (upper)
        }
    }
    if (cur >= 0) {
        #pragma unroll
        for (int q = 0; q < NBS; q++) atomicAdd(&bs[cur][q], acc[q]);
    }
    __syncthreads();
    // combine: thread q < 54 computes one output entry
    if (tid < 54) {
        float v = 0.0f;
        int k = 0, l = 0;
        if (tid < 45) {          // map triangle index -> (k, l)
            int q = tid;
            for (k = 0; k < NPAR; k++) { int len = NPAR - k; if (q < len) { l = k + q; break; } q -= len; }
        } else k = tid - 45;
        for (int j = 0; j < nb; j++) {
            float D = bs[j][1] > 0.0f ? bs[j][1] : 1.0f, iD = 1.0f / D, sj = bs[j][0] * iD;
            const float* Smd = &bs[j][2];
            const float* dN = &bs[j][2 + NPAR];
            if (tid < 45) {
                float dsk = (dN[k] - 2.0f * sj * Smd[k]) * iD, dsl = (dN[l] - 2.0f * sj * Smd[l]) * iD;
                v += sj * sj * bs[j][2 + 2*NPAR + tid] + sj * (Smd[k] * dsl + dsk * Smd[l]) + D * dsk * dsl;
            } else {
                v += sj * sj * Smd[k] - sj * dN[k];
            }
        }
        out[(size_t)pid * NOUT + tid] = (double)v;
    }
    if (tid == 54) out[(size_t)pid * NOUT + 54] = 0.0;   // chi2 comes from the chi kernel
}

#define ARGS const double* __restrict__ Xp, const int* __restrict__ aid, \
    const int* __restrict__ off, const int* __restrict__ nblk, \
    const float* __restrict__ thi, const float* __restrict__ tlo, const float* __restrict__ tt, \
    const float* __restrict__ E3, const float* __restrict__ S3, \
    const float* __restrict__ alpha, const float* __restrict__ flux, \
    const float* __restrict__ w, const float* __restrict__ isig, const int* __restrict__ blk, \
    double* __restrict__ out
#define PASS Xp, aid, off, nblk, thi, tlo, tt, E3, S3, alpha, flux, w, isig, blk, out
extern "C" __global__ void __launch_bounds__(128) ell_accum_jac(ARGS) { accum_body<true>(PASS); }
extern "C" __global__ void __launch_bounds__(128) ell_accum_chi(ARGS) { accum_body<false>(PASS); }
extern "C" __global__ void __launch_bounds__(128) ell_jac1(ARGS) { jac1_body(PASS); }
""" % dict(NBMAX=NBMAX)

_kernels = {}


def _get_kernel(jac=True):
    if jac not in _kernels:
        import cupy as cp
        mod = cp.RawModule(code=_SRC, options=("--use_fast_math", "--maxrregcount=255", "-std=c++17"),
                           name_expressions=None)
        _kernels[True] = mod.get_function("ell_accum_jac")
        _kernels[False] = mod.get_function("ell_accum_chi")
        _kernels["jac1"] = mod.get_function("ell_jac1")
    return _kernels[jac]


class Packed:
    """Photometry of several asteroids concatenated on the GPU (points sorted by block)."""

    def __init__(self, lcs_list):
        import cupy as cp
        cols = {k: [] for k in ("tt64", "e", "s", "alpha", "flux", "w", "isig", "blk")}
        off, nblk, span = [0], [], []
        for lcs in lcs_list:
            if lcs.nblock > NBMAX:
                raise ValueError(f"{lcs.nblock} blocks > NBMAX={NBMAX}")
            o = np.argsort(lcs.block, kind="stable")
            sig = lcs.sigma * lcs.flux
            cols["tt64"].append(((lcs.t - lcs.t0) * 24.0)[o])
            cols["e"].append(lcs.e_ecl[o]); cols["s"].append(lcs.s_ecl[o])
            cols["alpha"].append(lcs.alpha[o]); cols["flux"].append(lcs.flux[o])
            cols["w"].append((1.0 / sig**2)[o]); cols["isig"].append((1.0 / sig)[o])
            cols["blk"].append(lcs.block[o])
            off.append(off[-1] + len(lcs.t)); nblk.append(lcs.nblock); span.append(lcs.span_h)
        f32 = lambda k: cp.asarray(np.concatenate(cols[k]).astype(np.float32))
        self.tt64 = cp.asarray(np.concatenate(cols["tt64"]).astype(np.float64))
        self.tt = self.tt64.astype(cp.float32)
        self.thi = self.tt                                    # hours since t0, float hi part
        self.tlo = (self.tt64 - self.thi.astype(cp.float64)).astype(cp.float32)
        self.E3 = cp.asarray(np.vstack(cols["e"]).astype(np.float32).ravel())
        self.S3 = cp.asarray(np.vstack(cols["s"]).astype(np.float32).ravel())
        self.alpha, self.flux, self.w, self.isig = f32("alpha"), f32("flux"), f32("w"), f32("isig")
        self.blk = cp.asarray(np.concatenate(cols["blk"]).astype(np.int32))
        self.off = cp.asarray(np.array(off, np.int32))
        self.nblk = cp.asarray(np.array(nblk, np.int32))
        self.npts = np.diff(off)
        self.span_h = np.array(span)


def accumulate(packed, x, aid, want_jac=True):
    """(B, 55) float64: J^T J upper triangle (45), J^T r (9), chi2 for each problem.
    want_jac: True = two-pass kernel (also returns chi2), "jac1" = single-pass normal
    equations (faster, chi2 slot zero), False = chi2 only."""
    import cupy as cp
    x = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64))
    aid = cp.ascontiguousarray(cp.asarray(aid, dtype=cp.int32))
    B = x.shape[0]
    out = cp.empty((B, NOUT), dtype=cp.float64)
    if B:
        _get_kernel(want_jac if want_jac == "jac1" else bool(want_jac))((B,), (THREADS,), (x, aid, packed.off, packed.nblk, packed.thi, packed.tlo,
                                                 packed.tt, packed.E3, packed.S3, packed.alpha, packed.flux,
                                                 packed.w, packed.isig, packed.blk, out))
    return out


_IU = np.triu_indices(NPAR)


def _unpack_normal(acc, cp):
    B = acc.shape[0]
    JTJ = cp.zeros((B, NPAR, NPAR))
    iu0, iu1 = cp.asarray(_IU[0]), cp.asarray(_IU[1])
    JTJ[:, iu0, iu1] = acc[:, :45]
    JTJ[:, iu1, iu0] = acc[:, :45]
    return JTJ, acc[:, 45:54], acc[:, 54]


def _clip_cp(x, cp):
    x = x.copy()
    for j, (lo, hi) in CLIP.items():
        x[:, j] = cp.clip(x[:, j], lo, hi)
    return x


def lm_fused(packed, x0, aid, p_lo=None, p_hi=None, n_iter=60, tol=1e-6):
    """Batched LM using the fused kernel. Same semantics as batch.lm_batch; aid gives the
    asteroid (index into packed) of each row. Returns numpy (x folded, chi2)."""
    import cupy as cp
    raw = cp.asarray(x0, dtype=cp.float64)
    x = _clip_cp(raw, cp)
    aid = cp.asarray(aid, dtype=cp.int32)
    B = x.shape[0]
    free_p = p_lo is not None
    if free_p:
        p_lo, p_hi = cp.asarray(p_lo, dtype=cp.float64), cp.asarray(p_hi, dtype=cp.float64)
    npar = NPAR if free_p else NPAR - 1
    chi2 = accumulate(packed, x, aid, want_jac=False)[:, 54].copy()
    mu = cp.full(B, 1e-2)
    active = cp.ones(B, bool)
    eye = cp.eye(npar)
    for _ in range(n_iter):
        idx = cp.flatnonzero(active)
        if idx.size == 0:
            break
        xa = x[idx]
        JTJ, g, _ = _unpack_normal(accumulate(packed, xa, aid[idx], want_jac=True), cp)
        # zero the gradient of parameters sitting on a clip bound (as batch.model_jac does)
        mask = cp.ones((idx.size, NPAR))
        for j, (lo, hi) in CLIP.items():
            mask[:, j] = ((raw[idx, j] >= lo) & (raw[idx, j] <= hi)).astype(cp.float64)
        JTJ = JTJ * mask[:, :, None] * mask[:, None, :]
        g = g * mask
        JTJ, g = JTJ[:, :npar, :npar], g[:, :npar]
        dg = cp.einsum("bpp->bp", JTJ) + 1e-30
        A = JTJ + mu[idx, None, None] * (dg[:, :, None] * eye[None])
        dx = -cp.linalg.solve(A, g[..., None])[..., 0]
        xn_raw = xa.copy()
        xn_raw[:, :npar] += dx
        xn = _clip_cp(xn_raw, cp)
        if free_p:
            xn[:, 8] = cp.clip(xn[:, 8], p_lo[idx], p_hi[idx])
        cn = accumulate(packed, xn, aid[idx], want_jac=False)[:, 54]
        better = cn < chi2[idx]
        gain = (chi2[idx] - cn) / cp.maximum(chi2[idx], 1e-300)
        ib = idx[better]
        x[ib], raw[ib], chi2[ib] = xn[better], xn_raw[better], cn[better]
        mu[ib] = cp.maximum(mu[ib] / 3.0, 1e-7)
        mu[idx[~better]] *= 4.0
        done = (better & (gain < tol)) | (mu[idx] > 1e8)
        active[idx[done]] = False
    return fold(cp.asnumpy(x)), cp.asnumpy(chi2)


def scan_many(lcs_list, pmin_h, pmax_h, step_coef=0.5, n_poles=10, phi0_starts=(0.0,), n_iter=30,
              two_stage=True, coarse_poles=4, coarse_iter=12, keep_frac=0.03, max_problems=400_000,
              coarse="lm", screen_poles=32, screen_iter=3):
    import os as _os
    max_problems = int(_os.environ.get("ELLINV_MAX_PROBLEMS", max_problems))   # smaller GPUs
    """coarse="lm": coarse stage = full 9-parameter LM from coarse_poles starts (original).
    coarse="screen": coarse stage = linear-structure screening (ell_screen) on a grid of
    screen_poles fixed poles with screen_iter Gauss-Newton steps in (u, p, q, k)."""
    """Period scans of several asteroids at once on the GPU. Returns one scan dict per
    asteroid, in the same format as fit.scan_periods_batch."""
    from .fit import _batch_starts, _grid
    packed = Packed(lcs_list)
    grids = [_grid(pmin_h, pmax_h, l.span_h, step_coef) for l in lcs_list]

    def run(sel_per_ast, poles, iters):
        """Fit the selected grid periods of every asteroid from `poles` starting poles.
        Vectorised: rows are (asteroid, grid index) pairs built with numpy, no Python loops."""
        starts = _batch_starts(poles, phi0_starts)
        S = len(starts)
        a_all = np.concatenate([np.full(len(sel), a, np.int64) for a, sel in enumerate(sel_per_ast)])
        k_all = np.concatenate([np.asarray(sel, np.int64) for sel in sel_per_ast])
        off = np.cumsum([0] + [len(g[0]) for g in grids])            # flat index of grid points
        Pg = np.concatenate([g[0] for g in grids]); Lg = np.concatenate([g[1] for g in grids])
        Hg = np.concatenate([g[2] for g in grids])
        flat = off[a_all] + k_all
        res_c = np.full(off[-1], np.inf)
        res_x = np.zeros((off[-1], NPAR))
        step = max(1, max_problems // S)
        for c0 in range(0, len(flat), step):
            fi, ai = flat[c0:c0 + step], a_all[c0:c0 + step]
            m = len(fi)
            x0 = np.tile(starts, (m, 1)); x0[:, 8] = np.repeat(Pg[fi], S)
            x, c2 = lm_fused(packed, x0, np.repeat(ai, S), np.repeat(Lg[fi], S), np.repeat(Hg[fi], S), n_iter=iters)
            c2 = c2.reshape(m, S); best = c2.argmin(1)
            res_x[fi] = x.reshape(m, S, -1)[np.arange(m), best]
            res_c[fi] = c2[np.arange(m), best]
        return ([res_c[off[a]:off[a + 1]] for a in range(len(grids))],
                [res_x[off[a]:off[a + 1]] for a in range(len(grids))])

    allsel = [np.arange(len(g[0])) for g in grids]
    if not two_stage:
        c, x = run(allsel, n_poles, n_iter)
        refined = [np.ones(len(cc), bool) for cc in c]
    else:
        if coarse == "screen":
            aid = np.concatenate([np.full(len(g[0]), a) for a, g in enumerate(grids)])
            per = np.concatenate([g[0] for g in grids])
            best, gi = screen(packed, aid, per, n_poles=screen_poles, n_iter=screen_iter,
                              max_problems=int(_os.environ.get("ELLINV_SCREEN_PROBLEMS", 2_000_000)))
            best = best.astype(np.float64)
            glam, gbeta = pole_grid(screen_poles)
            c, x, o = [], [], 0
            for g in grids:
                n_ = len(g[0])
                c.append(best[o:o + n_].copy())
                xa = np.tile(_batch_starts(1, (0.0,))[0], (n_, 1))
                xa[:, 0], xa[:, 1], xa[:, 8] = glam[gi[o:o + n_]], gbeta[gi[o:o + n_]], g[0]
                x.append(xa)
                o += n_
        else:
            c, x = run(allsel, coarse_poles, coarse_iter)
        sel = [np.sort(np.argsort(cc)[:max(1, int(np.ceil(keep_frac * len(cc))))]) for cc in c]
        c2, x2 = run(sel, n_poles, n_iter)
        refined = []
        for a in range(len(grids)):
            s = sel[a]
            better = c2[a][s] < c[a][s]
            c[a][s[better]], x[a][s[better]] = c2[a][s[better]], x2[a][s[better]]
            m = np.zeros(len(c[a]), bool); m[s] = True
            refined.append(m)
    return [dict(period_h=x[a][:, 8].copy(), chi2=c[a], x=x[a], npts=int(packed.npts[a]), refined=refined[a])
            for a in range(len(grids))]


# ---------------------------------------------------------------- linear-structure screening
# For a fixed pole, the three quadratic forms of the geometrically scattering ellipsoid
#   E = e^T A e,  S = s^T A s,  X = e^T A s      (A = diag(1/a^2, 1/b^2, 1), c = 1)
# are EXACTLY linear in theta = (u, p, q) at any phase angle:
#   E = Z_e^2 + u rho_e^2 + p (A_e c2 + B_e s2) + q (B_e c2 - A_e s2)        (same for S, X)
# with u = (1/a^2 + 1/b^2)/2, v = (1/a^2 - 1/b^2)/2, p = v cos 2phi0, q = v sin 2phi0,
# c2 = cos 2wt, s2 = sin 2wt, and Z, rho^2 = x^2 + y^2, A = x^2 - y^2, B = 2xy taken from the
# spin-frame vectors (x, y, z) (cross terms for X).  The brightness is
#   L = (pi ab/2)(sqrt(E S) + X)/sqrt(S) = (pi ab/2)(sqrt(E) + X/sqrt(S)),
# and the constant pi ab/2 is absorbed by the per-block scales.  So at each (grid pole,
# trial period) the only nonlinearity, including the whole phase-angle effect, lives in a
# 4-parameter space theta = (u, p, q, k) (k = linear phase coefficient, the opposition term
# is fixed): a few damped Gauss-Newton steps from theta0 = (u0, 0, 0, k0) inside one kernel
# replace the 9-parameter LM of the coarse stage.  The best periods are then refined with
# the full model (lm_fused) as before.
_SCREEN_SRC = r"""
#define NBMAX %(NBMAX)d
#define NS 4                      // u, p, q, k
#define TWOPI_HI 6.28318548202514648f
#define TWOPI_LO -1.7484555314695172e-7f
#define A0F 0.5f
#define D0F 0.1f

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

struct Pole { float cl, sl, ct, st; };

__device__ __forceinline__ void spin(const Pole& q, float vx, float vy, float vz, float& x, float& y, float& z) {
    float x1 = q.cl * vx + q.sl * vy, y1 = -q.sl * vx + q.cl * vy;
    x = q.ct * x1 - q.st * vz; z = q.st * x1 + q.ct * vz; y = y1;
}

// m and dm[4] at point i for theta (u, p, q, k); w2 = 2 omega split hi/lo
__device__ __forceinline__ float smodel(const Pole& pl, float w_hi, float w_lo, const float* th, int i,
        const float* thi, const float* tlo, const float* E3, const float* S3, const float* alpha, float* dm) {
    float prod = w_hi * thi[i];
    float err = fmaf(w_hi, thi[i], -prod);
    float cross = fmaf(w_hi, tlo[i], w_lo * thi[i]);
    float n = rintf(prod * 0.15915494309189535f);
    float r = fmaf(-n, TWOPI_HI, prod);
    r = fmaf(-n, TWOPI_LO, r) + err + cross;
    float s2, c2;
    __sincosf(r - 6.28318530718f * rintf(r * 0.15915494309189535f), &s2, &c2);
    float xe, ye, ze, xs, ys, zs;
    spin(pl, E3[3*i], E3[3*i+1], E3[3*i+2], xe, ye, ze);
    spin(pl, S3[3*i], S3[3*i+1], S3[3*i+2], xs, ys, zs);
    float re = xe*xe + ye*ye, rs = xs*xs + ys*ys, rx = xe*xs + ye*ys;
    float Ae = xe*xe - ye*ye, Be = 2.0f*xe*ye, As = xs*xs - ys*ys, Bs = 2.0f*xs*ys;
    float Ax = xe*xs - ye*ys, Bx = xe*ys + ye*xs;
    float Pe = Ae*c2 + Be*s2, Qe = Be*c2 - Ae*s2;
    float Ps = As*c2 + Bs*s2, Qs = Bs*c2 - As*s2;
    float Px = Ax*c2 + Bx*s2, Qx = Bx*c2 - Ax*s2;
    float E = fmaxf(ze*ze + th[0]*re + th[1]*Pe + th[2]*Qe, 1e-6f);
    float S = fmaxf(zs*zs + th[0]*rs + th[1]*Ps + th[2]*Qs, 1e-6f);
    float X = ze*zs + th[0]*rx + th[1]*Px + th[2]*Qx;
    float sE = sqrtf(E), iS = rsqrtf(S);
    float L = sE + X * iS;
    float al = alpha[i];
    float f = 1.0f + A0F * __expf(-al / D0F) + th[3] * al;
    float LE = 0.5f / sE, LX = iS, LS = -0.5f * X * iS * iS * iS;
    dm[0] = f * (LE*re + LS*rs + LX*rx);
    dm[1] = f * (LE*Pe + LS*Ps + LX*Px);
    dm[2] = f * (LE*Qe + LS*Qs + LX*Qx);
    dm[3] = L * al;
    return L * f;
}

// one thread block per problem (period index pp, grid pole g): NIT damped Gauss-Newton steps
extern "C" __global__ void __launch_bounds__(128) ell_screen(
    const double* __restrict__ Pp, const int* __restrict__ aid, const float* __restrict__ poles,
    const int G, const int NIT,
    const int* __restrict__ off, const int* __restrict__ nblk,
    const float* __restrict__ thi, const float* __restrict__ tlo,
    const float* __restrict__ E3, const float* __restrict__ S3,
    const float* __restrict__ alpha, const float* __restrict__ flux,
    const float* __restrict__ w, const float* __restrict__ isig, const int* __restrict__ blk,
    float* __restrict__ out_chi, float* __restrict__ out_th)
{
    __shared__ float bs[NBMAX][2 + 2*NS];
    __shared__ float sc[NBMAX], dsc[NBMAX][NS];
    __shared__ float red[15];
    __shared__ float th[NS], best_th[NS], best_chi, mu;
    const int pid = blockIdx.x, tid = threadIdx.x;
    const int pp = pid / G, g = pid %% G;
    const int a = aid[pp], i0 = off[a], i1 = off[a + 1], nb = nblk[a];
    Pole pl; pl.cl = poles[4*g]; pl.sl = poles[4*g+1]; pl.ct = poles[4*g+2]; pl.st = poles[4*g+3];
    const double w2 = 2.0 * 6.283185307179586 / Pp[pp];
    const float w_hi = (float)w2, w_lo = (float)(w2 - (double)w_hi);
    if (tid == 0) { th[0] = 0.658f; th[1] = 0.0f; th[2] = 0.0f; th[3] = -0.5f; best_chi = 3.0e38f; mu = 1e-3f; }
    __syncthreads();
    const int per_ = (i1 - i0 + blockDim.x - 1) / blockDim.x;
    const int start_ = i0 + tid * per_, stop_ = min(i0 + (tid + 1) * per_, i1);
    for (int it = 0; it < NIT; it++) {
        for (int q = tid; q < NBMAX * (2 + 2*NS); q += blockDim.x) (&bs[0][0])[q] = 0.0f;
        if (tid < 15) red[tid] = 0.0f;
        __syncthreads();
        float t_[NS] = {th[0], th[1], th[2], th[3]};
        float acc[2 + 2*NS], dm[NS]; int cur = -1;
        #pragma unroll
        for (int q = 0; q < 2 + 2*NS; q++) acc[q] = 0.0f;
        for (int i = start_; i < stop_; i++) {          // pass 1: per-block sums
            int j = blk[i];
            if (j != cur) {
                if (cur >= 0) {
                    #pragma unroll
                    for (int q = 0; q < 2 + 2*NS; q++) { atomicAdd(&bs[cur][q], acc[q]); acc[q] = 0.0f; }
                }
                cur = j;
            }
            float m = smodel(pl, w_hi, w_lo, t_, i, thi, tlo, E3, S3, alpha, dm);
            float wi = w[i], wm = wi * m, F = flux[i];
            acc[0] += wm * F; acc[1] += wm * m;
            #pragma unroll
            for (int k = 0; k < NS; k++) { acc[2 + k] += wi * dm[k] * F; acc[2 + NS + k] += 2.0f * wm * dm[k]; }
        }
        if (cur >= 0) {
            #pragma unroll
            for (int q = 0; q < 2 + 2*NS; q++) atomicAdd(&bs[cur][q], acc[q]);
        }
        __syncthreads();
        if (tid < nb) {
            float Dj = bs[tid][1] > 0.0f ? bs[tid][1] : 1.0f, s = bs[tid][0] / Dj;
            sc[tid] = s;
            #pragma unroll
            for (int k = 0; k < NS; k++) dsc[tid][k] = (bs[tid][2 + k] - s * bs[tid][2 + NS + k]) / Dj;
        }
        __syncthreads();
        float A[15];
        #pragma unroll
        for (int q = 0; q < 15; q++) A[q] = 0.0f;
        for (int i = i0 + tid; i < i1; i += blockDim.x) {   // pass 2: normal equations + chi2
            int j = blk[i];
            float m = smodel(pl, w_hi, w_lo, t_, i, thi, tlo, E3, S3, alpha, dm);
            float is = isig[i], r = (sc[j] * m - flux[i]) * is;
            float J[NS];
            #pragma unroll
            for (int k = 0; k < NS; k++) J[k] = (sc[j] * dm[k] + dsc[j][k] * m) * is;
            int q = 0;
            #pragma unroll
            for (int k = 0; k < NS; k++) {
                #pragma unroll
                for (int l = k; l < NS; l++) A[q++] += J[k] * J[l];
                A[10 + k] += J[k] * r;
            }
            A[14] += r * r;
        }
        #pragma unroll
        for (int q = 0; q < 15; q++) { float v = wsum(A[q]); if ((tid & 31) == 0) atomicAdd(&red[q], v); }
        __syncthreads();
        if (tid == 0) {
            float chi = red[14];
            bool accepted = chi < best_chi;
            if (accepted) {
                best_chi = chi; for (int k = 0; k < NS; k++) best_th[k] = th[k]; mu = fmaxf(mu * 0.3f, 1e-6f);
            } else {                      // step made it worse: go back to the best point, damp more;
                for (int k = 0; k < NS; k++) th[k] = best_th[k]; mu *= 10.0f;   // next iteration re-linearises there
            }
            if (accepted && it + 1 < NIT) {
                // (J^T J + mu diag) d = -g, 4x4 Cholesky, at the point just accepted
                float M[4][4]; int q = 0;
                for (int k = 0; k < NS; k++) for (int l = k; l < NS; l++) { M[k][l] = red[q]; M[l][k] = red[q]; q++; }
                for (int k = 0; k < NS; k++) M[k][k] *= (1.0f + mu);
                float gv[4] = {red[10], red[11], red[12], red[13]};
                float Lc[4][4] = {{0}}; bool ok = true;
                for (int k = 0; k < NS && ok; k++) {
                    for (int l = 0; l <= k; l++) {
                        float sum = M[k][l];
                        for (int m2 = 0; m2 < l; m2++) sum -= Lc[k][m2] * Lc[l][m2];
                        if (k == l) { if (sum <= 0.0f) { ok = false; break; } Lc[k][k] = sqrtf(sum); }
                        else Lc[k][l] = sum / Lc[l][l];
                    }
                }
                if (ok) {
                    float y[4], d[4];
                    for (int k = 0; k < NS; k++) { float sum = -gv[k]; for (int m2 = 0; m2 < k; m2++) sum -= Lc[k][m2] * y[m2]; y[k] = sum / Lc[k][k]; }
                    for (int k = NS - 1; k >= 0; k--) { float sum = y[k]; for (int m2 = k + 1; m2 < NS; m2++) sum -= Lc[m2][k] * d[m2]; d[k] = sum / Lc[k][k]; }
                    float u = fminf(fmaxf(th[0] + d[0], 0.05f), 0.999f);
                    float pv = th[1] + d[1], qv = th[2] + d[2];
                    float v = sqrtf(pv * pv + qv * qv), vmax = 0.98f * fminf(u, 1.0f - u);
                    if (v > vmax) { pv *= vmax / v; qv *= vmax / v; }
                    th[0] = u; th[1] = pv; th[2] = qv; th[3] = fminf(fmaxf(th[3] + d[3], -3.0f), 3.0f);
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_chi[pid] = best_chi;
        for (int k = 0; k < NS; k++) out_th[(size_t)pid * NS + k] = best_th[k];
    }
}
""" % dict(NBMAX=NBMAX)

_screen_kernel = None


def pole_grid(n):
    """n roughly uniform spin-axis directions (Fibonacci lattice) as (lam, beta) in degrees."""
    i = np.arange(n) + 0.5
    beta = np.degrees(np.arcsin(1.0 - 2.0 * i / n))
    lam = np.degrees(np.pi * (1.0 + 5.0**0.5) * i) % 360.0
    return lam, beta


def screen(packed, aid, periods, n_poles=32, n_iter=3, max_problems=2_000_000, full=False):
    """Coarse chi^2 of every (asteroid aid[i], period periods[i]) over n_poles grid poles.
    Returns (min chi2 over poles (n,), index of the best grid pole (n,)); with full=True
    also the per-pole chi2 (n, n_poles) and theta (n, n_poles, 4) (only for small n)."""
    import cupy as cp
    global _screen_kernel
    if _screen_kernel is None:
        mod = cp.RawModule(code=_SCREEN_SRC, options=("--use_fast_math", "--maxrregcount=255", "-std=c++17"))
        _screen_kernel = mod.get_function("ell_screen")
    lam, beta = pole_grid(n_poles)
    th = np.radians(90.0 - beta)
    poles = cp.asarray(np.column_stack([np.cos(np.radians(lam)), np.sin(np.radians(lam)), np.cos(th), np.sin(th)])
                       .astype(np.float32).ravel())
    n = len(periods)
    cmin = np.empty(n, np.float32); gbest = np.empty(n, np.int32)
    if full:
        chi = np.empty((n, n_poles), np.float32); theta = np.empty((n, n_poles, 4), np.float32)
    step = max(1, max_problems // n_poles)
    for c0 in range(0, n, step):
        P = cp.asarray(np.asarray(periods[c0:c0 + step], np.float64))
        A = cp.asarray(np.asarray(aid[c0:c0 + step], np.int32))
        B = len(P) * n_poles
        oc = cp.empty(B, cp.float32); ot = cp.empty(B * 4, cp.float32)
        _screen_kernel((B,), (THREADS,), (P, A, poles, np.int32(n_poles), np.int32(n_iter), packed.off,
                                          packed.nblk, packed.thi, packed.tlo, packed.E3, packed.S3, packed.alpha,
                                          packed.flux, packed.w, packed.isig, packed.blk, oc, ot))
        oc2 = oc.reshape(len(P), n_poles)
        cmin[c0:c0 + len(P)] = cp.asnumpy(oc2.min(1))
        gbest[c0:c0 + len(P)] = cp.asnumpy(oc2.argmin(1))
        if full:
            chi[c0:c0 + len(P)] = cp.asnumpy(oc2)
            theta[c0:c0 + len(P)] = cp.asnumpy(ot).reshape(len(P), n_poles, 4)
    return (cmin, gbest, chi, theta) if full else (cmin, gbest)


def pole_features_many(lcs_list, periods, n_starts=20, rel=1.05, n_iter=40):
    """GPU version of dataset.pole_features for a batch of asteroids (one lm_fused call)."""
    from .dataset import angle_deg
    from .fit import _batch_starts
    packed = Packed(lcs_list)
    base = _batch_starts(n_starts, (0.0,))
    A = len(lcs_list)
    x0 = np.tile(base, (A, 1)); x0[:, 8] = np.repeat(periods, n_starts)
    aid = np.repeat(np.arange(A), n_starts)
    x, c = lm_fused(packed, x0, aid, n_iter=n_iter)               # period fixed
    x, c = x.reshape(A, n_starts, -1), c.reshape(A, n_starts)
    i0 = c.argmin(1)
    xm = x[np.arange(A), i0].copy(); xm[:, 0] = (xm[:, 0] + 180.0) % 360.0
    _, cm = lm_fused(packed, xm, np.arange(A), n_iter=n_iter)
    out = []
    for a in range(A):
        acc = np.flatnonzero(c[a] < rel * c[a, i0[a]])
        poles = [(x[a, i, 0], x[a, i, 1]) for i in acc]
        clusters = []
        for l, b in poles:
            if all(angle_deg(l, b, L, B) > 20.0 for L, B in clusters):
                clusters.append((l, b))
        spread = max((angle_deg(l1, b1, l2, b2) for l1, b1 in poles for l2, b2 in poles), default=0.0)
        betas = np.array([b for _, b in poles])
        out.append(dict(pole_n_clusters=len(clusters), pole_spread=float(spread),
                        beta_spread=float(betas.max() - betas.min()), mirror_ratio=float(cm[a] / c[a, i0[a]]),
                        sense_ambiguous=int(bool(np.any(betas > 20)) and bool(np.any(betas < -20)))))
    return out
