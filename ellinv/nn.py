"""Neural Δ models that read the observations themselves (PyTorch).

The question is "is the ellipsoid result enough for *this data*", so the input is the
data: every photometric point is a token

    [t (yr), sin/cos(φ), sin/cos(2φ) with φ = 2π t / P_ell (rotation phase folded at the
     ellipsoid period), Δmag (point minus its block median, mag), σ (mag),
     asteroid→observer unit vector (3), asteroid→Sun unit vector (3), phase angle (rad),
     survey id (embedding)]

plus, per asteroid, the 512-bin ellipsoid periodogram and the tabular features of
`dataset.py` (data summaries and the ellipsoid fit outputs — the Δ-learning base model).

Architectures (choose with --arch):
  mlp       tabular features only
  pgram     1D CNN on the periodogram + tabular
  deepsets  per-point MLP, mean+max pooling, + tabular
  settf     set transformer (self-attention blocks + attention pooling) over points
            + periodogram CNN + tabular  (the full model)

Heads (the Δ distribution of delta.py, one network): delta.QUANTS quantiles for each
component in delta.TARGETS (pinball loss on targets scaled by delta.SCALE, masked where
undefined) and a histogram head over delta.EDGES for dpole_eff (cross-entropy). The
"ellipsoid is enough" probability at any tolerance is derived afterwards (delta.py).

Evaluation: the same stratified 5-fold split as delta.py, 15 % of each training fold held
out for early stopping; out-of-fold quantiles are written to _delta_nn_<tag>.npz and
evaluated (and averaged with the GBT) by `python -m ellinv.delta <dataset> --nn-pred ...`.

    python -m ellinv.nn runs/set1000_v2 --arch settf --convex-axes data/convex_axes.csv
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

from .delta import EDGES, QUANTS, SCALE, TARGETS, hist_label

N_T, N_Q, N_BINS = len(TARGETS), len(QUANTS), len(EDGES) - 1
SURVEY_IDS = {s: i for i, s in enumerate(("ATLAS", "Gaia", "ZTF", "Catalina", "MtLemmon", "PS", "USNO", "TESS"))}
MAX_POINTS = 1024
TOK_DIM = 1 + 4 + 2 + 3 + 3 + 1   # t, phase sin/cos x2, dmag, sigma, e, s, alpha


# ---------------------------------------------------------------- data
def load_dataset(path, convex_axes=None, stage2=True):
    """delta.load with the per-asteroid point files, plus the ellipsoid period for folding."""
    from .delta import load
    ds = load(path, convex_axes, need_aux=True, stage2=stage2)
    ds["P_ell"] = np.array([r["ell"]["period_h"] for r in ds["recs"]], np.float64)
    return ds


def tokens(aux_path, P_ell, block_names, rng=None, max_points=MAX_POINTS, aux2_path=None):
    """Point tokens (n, TOK_DIM [+3] + 1), survey ids (n,), periodogram (512,) for one asteroid.
    With aux2_path (stage2 output): + normalised ellipsoid residual (clipped at 8 sigma, /3),
    cosines of the observer and Sun aspect angles. The last column is the block index
    (used by the hierarchical encoder, not as an input feature)."""
    d = np.load(aux_path)
    t_d = d["t"].astype(np.float64)                     # days since first point
    mag = -2.5 * np.log10(np.maximum(d["flux"], 1e-30))
    blk = d["block"].astype(int)
    med = np.zeros(blk.max() + 1)
    for j in np.unique(blk):
        med[j] = np.median(mag[blk == j])
    dmag = mag - med[blk]
    sig = d["sigma"] / (0.4 * np.log(10.0))
    ph = 2 * np.pi * (t_d * 24.0 / P_ell % 1.0)
    tok = np.column_stack([t_d / 365.25, np.sin(ph), np.cos(ph), np.sin(2 * ph), np.cos(2 * ph),
                           dmag, sig, d["e"], d["s"], d["alpha"]]).astype(np.float32)
    if aux2_path is not None:
        if os.path.exists(aux2_path):
            d2 = np.load(aux2_path)
            extra = np.column_stack([np.clip(d2["res"], -8, 8) / 3.0, d2["cos_e"], d2["cos_s"]])
        else:
            extra = np.zeros((len(tok), 3))
        tok = np.hstack([tok, extra.astype(np.float32)])
    tok = np.hstack([tok, blk[:, None].astype(np.float32)])
    sid = np.array([SURVEY_IDS.get(block_names[j].split(":")[0], len(SURVEY_IDS)) if j < len(block_names)
                    else len(SURVEY_IDS) for j in blk], np.int64)
    n = len(tok)
    if n > max_points:
        idx = (rng or np.random.default_rng(0)).choice(n, max_points, replace=False)
        idx.sort()
        tok, sid = tok[idx], sid[idx]
    return tok, sid, d["pgram"].astype(np.float32)


def block_sources(rec, block_counts):
    """Survey name of each block index.

    survey.build_lightcurves numbers the kept blocks in alphabetical order of their
    'source:band' keys, so consecutive block indices belong to sources in alphabetical
    order; the per-source point totals n_<source> in the record split the sequence.
    Newer aux files store the names directly (key 'block_names')."""
    order = sorted(SURVEY_IDS)                        # alphabetical source names
    need = [(s_, int(rec["features"].get(f"n_{s_}", 0))) for s_ in order]
    need = [(s_, c) for s_, c in need if c > 0]
    out, k, acc = [], 0, 0
    for c in block_counts:
        while k < len(need) and acc >= need[k][1]:
            k, acc = k + 1, 0
        out.append(need[k][0] if k < len(need) else "?")
        acc += c
    return out


def build_tensors(ds, rng=None, resid=False):
    """Padded point tensors for every asteroid (random subsample when > MAX_POINTS)."""
    toks, sids, pgs, masks = [], [], [], []
    for r, P in zip(ds["recs"], ds["P_ell"]):
        d = np.load(r["aux"])
        if "block_names" in d:
            names = [str(x) for x in d["block_names"]]
        else:
            counts = np.bincount(d["block"].astype(int))
            names = block_sources(r, counts)
        a2 = os.path.join(os.path.dirname(os.path.dirname(r["aux"])), "aux2", os.path.basename(r["aux"])) if resid else None
        tok, sid, pg = tokens(r["aux"], P, names, rng, aux2_path=a2)
        pad = MAX_POINTS - len(tok)
        toks.append(np.pad(tok, ((0, pad), (0, 0))))
        sids.append(np.pad(sid, (0, pad), constant_values=len(SURVEY_IDS)))
        masks.append(np.r_[np.ones(len(tok), bool), np.zeros(pad, bool)])
        pgs.append(pg)
    return np.stack(toks), np.stack(sids), np.stack(masks), np.stack(pgs)


# ---------------------------------------------------------------- models
def make_model(arch, n_tab, d=64, heads=4, layers=2, dropout=0.1, tok_dim=TOK_DIM):
    import torch
    import torch.nn as nn

    class PgramCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 16, 9, padding=4), nn.GELU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 9, padding=4), nn.GELU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 32, 9, padding=4), nn.GELU(), nn.AdaptiveMaxPool1d(8))
            self.out = nn.Linear(32 * 8, d)

        def forward(self, pg):
            return self.out(self.net(pg[:, None, :]).flatten(1))

    class PointEncoder(nn.Module):
        def __init__(self, attn):
            super().__init__()
            self.emb = nn.Embedding(len(SURVEY_IDS) + 1, 8)
            self.inp = nn.Sequential(nn.Linear(tok_dim + 8, d), nn.GELU(), nn.Linear(d, d))
            self.attn = attn
            if attn:
                self.blocks = nn.ModuleList(
                    [nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
                     for _ in range(layers)])
                self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
                self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)

        def forward(self, tok, sid, mask):
            h = self.inp(torch.cat([tok[..., :-1], self.emb(sid)], -1))
            if not self.attn:
                m = mask[..., None].float()
                mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
                mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
                return torch.cat([mean, mx], -1)
            for b in self.blocks:
                h = b(h, src_key_padding_mask=~mask)
            q = self.seed.expand(h.shape[0], -1, -1)
            pooled, _ = self.pool(q, h, h, key_padding_mask=~mask)
            return pooled[:, 0]

    class HierEncoder(nn.Module):
        """Points -> per survey block (mean + max pooling of a point MLP, plus block size)
        -> transformer over the blocks -> attention pooling."""
        NBLK = 16

        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(SURVEY_IDS) + 1, 8)
            self.inp = nn.Sequential(nn.Linear(tok_dim + 8, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.blk = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU())
            self.layers = nn.ModuleList(
                [nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
                 for _ in range(layers)])
            self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)

        def forward(self, tok, sid, mask):
            h = self.inp(torch.cat([tok[..., :-1], self.emb(sid)], -1))           # (B, N, d)
            b = tok[..., -1].long()
            toks, bm = [], []
            for j in range(self.NBLK):
                m = (mask & (b == j))[..., None]
                cnt = m.float().sum(1)                                            # (B, 1)
                mean = (h * m).sum(1) / cnt.clamp(min=1)
                mx = h.masked_fill(~m, -1e4).max(1).values
                mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
                toks.append(self.blk(torch.cat([mean, mx, torch.log1p(cnt) / 5.0], -1)))
                bm.append(cnt[:, 0] > 0)
            z = torch.stack(toks, 1); bm = torch.stack(bm, 1)                     # (B, 16, d), (B, 16)
            bm[:, 0] = bm[:, 0] | ~bm.any(1)                                      # never all-masked
            for L in self.layers:
                z = L(z, src_key_padding_mask=~bm)
            q = self.seed.expand(z.shape[0], -1, -1)
            pooled, _ = self.pool(q, z, z, key_padding_mask=~bm)
            return pooled[:, 0]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tab = nn.Sequential(nn.Linear(n_tab, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
            width = d
            self.pg = PgramCNN() if arch in ("pgram", "settf", "hier") else None
            width += d if self.pg else 0
            self.pts = (HierEncoder() if arch == "hier" else
                        PointEncoder(arch == "settf") if arch in ("deepsets", "settf") else None)
            width += (2 * d if arch == "deepsets" else d) if self.pts else 0
            self.trunk = nn.Sequential(nn.Linear(width, d), nn.GELU(), nn.Dropout(dropout))
            self.cls = nn.Linear(d, N_BINS)           # histogram of dpole_eff
            self.reg = nn.Linear(d, N_T * N_Q)        # quantiles of every Δ component

        def forward(self, tab, tok=None, sid=None, mask=None, pg=None):
            parts = [self.tab(tab)]
            if self.pg is not None:
                parts.append(self.pg(pg))
            if self.pts is not None:
                parts.append(self.pts(tok, sid, mask))
            h = self.trunk(torch.cat(parts, -1))
            return self.cls(h), self.reg(h).view(-1, N_T, N_Q)

    return Net()


def _loss(cls, reg, D, hb):
    """Pinball loss over all Δ quantiles (masked where Δ is undefined) + histogram CE."""
    import torch
    import torch.nn.functional as F
    qs = torch.as_tensor(QUANTS, dtype=reg.dtype, device=reg.device)
    m = torch.isfinite(D)
    e = torch.nan_to_num(D)[..., None] - reg
    pin = torch.maximum(qs * e, (qs - 1) * e).mean(-1)
    loss = (pin * m).sum() / m.sum().clamp(min=1)
    ok = hb >= 0
    if ok.any():
        loss = loss + F.cross_entropy(cls[ok], hb[ok])
    return loss


def train_fold(arch, data, tr, va, te, epochs=200, lr=2e-3, wd=1e-3, bs=64, device="cuda", seed=0, patience=25,
               aug=False, dropout=0.1, point_drop=0.3):
    """aug: per batch, drop a random fraction point_drop of each asteroid's points and add
    Gaussian noise of the point's own error to its Δmag (training only)."""
    import torch
    torch.manual_seed(seed)
    tab, tok, sid, mask, pg, Dn, hb = data
    mu = np.nanmean(tab[tr], 0); sd = np.nanstd(tab[tr], 0) + 1e-6
    tabn = np.nan_to_num((tab - mu) / sd).astype(np.float32)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    t_tab, t_pg = T(tabn), T(pg)
    t_tok, t_sid, t_mask = T(tok), T(sid, torch.long), T(mask, torch.bool)
    t_D, t_hb = T(Dn), T(hb, torch.long)
    model = make_model(arch, tab.shape[1], dropout=dropout, tok_dim=tok.shape[-1] - 1).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def run(idx, train):
        model.train(train)
        tot = 0.0
        order = np.random.default_rng(seed).permutation(idx) if train else idx
        for b0 in range(0, len(order), bs):
            i = torch.as_tensor(order[b0:b0 + bs], device=device)
            tk, mk = t_tok[i], t_mask[i]
            if train and aug:
                keep = torch.rand(mk.shape, device=device, generator=gen) > point_drop
                keep[:, :16] = True                                   # never empty
                mk = mk & keep
                tk = tk.clone()
                tk[..., 5] = tk[..., 5] + torch.randn(tk[..., 5].shape, device=device, generator=gen) * tk[..., 6]
            with torch.set_grad_enabled(train):
                c, r = model(t_tab[i], tk, t_sid[i], mk, t_pg[i])
                l = _loss(c, r, t_D[i], t_hb[i])
            if train:
                opt.zero_grad(); l.backward(); opt.step()
            tot += float(l.detach()) * len(i)
        return tot / len(order)

    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        run(tr, True); sched.step()
        v = run(va, False)
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad > patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out_c, out_r = [], []
        for b0 in range(0, len(te), 256):
            i = torch.as_tensor(te[b0:b0 + 256], device=device)
            c, r = model(t_tab[i], t_tok[i], t_sid[i], t_mask[i], t_pg[i])
            out_c.append(torch.softmax(c, -1).cpu().numpy()); out_r.append(r.cpu().numpy())
    return np.concatenate(out_c), np.concatenate(out_r)


def tensors_for(ds, rng):
    tok, sid, mask, pg = build_tensors(ds, rng, resid=ds.get("resid", False))
    D = ds["D"]
    Dn = (D / np.array([SCALE[t] for t in TARGETS])).astype(np.float32)
    de = D[:, TARGETS.index("dpole_eff")]
    hb = np.where(np.isfinite(de), hist_label(np.nan_to_num(de)), -1)
    return (ds["X"], tok, sid, mask, pg, Dn, hb)


def cross_validate(arch, ds, k=5, seed=0, device="cuda", repeats=3, epochs=200, **train_kw):
    """Out-of-fold Δ quantiles Q (n, T, nq) in physical units and histograms H (n, nbins)."""
    from .delta import folds
    data = tensors_for(ds, np.random.default_rng(seed))
    n = len(ds["X"])
    Q = np.zeros((n, N_T, N_Q)); H = np.zeros((n, N_BINS)); fold = np.zeros(n, int)
    for f, (tr, te) in enumerate(folds(ds["D"], k, seed)):
        cs, rs = [], []
        for rep in range(repeats):                                       # small ensemble per fold
            r2 = np.random.default_rng(seed + rep).permutation(tr)
            nva = max(20, int(0.15 * len(tr)))
            c, r = train_fold(arch, data, r2[nva:], r2[:nva], te, device=device, seed=seed + rep, epochs=epochs,
                              **train_kw)
            cs.append(c); rs.append(r)
        H[te] = np.mean(cs, 0)
        Q[te] = np.mean(rs, 0) * np.array([SCALE[t] for t in TARGETS])[:, None]
        fold[te] = f
        print(f"  {arch} fold {f + 1}/{k}", flush=True)
    return np.sort(Q, -1), H, fold


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--arch", choices=("mlp", "pgram", "deepsets", "settf", "hier"), default="settf")
    ap.add_argument("--resid", action="store_true", help="add ellipsoid-residual tokens (needs stage2 aux2/)")
    ap.add_argument("--no-stage2", action="store_true", help="ignore the stage2 tabular features")
    ap.add_argument("--convex-axes", default="data/convex_axes.csv")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--aug", action="store_true", help="point dropout + error-scaled noise during training")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=64, help="minibatch size")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--tag", default=None, help="name for the output files (default = arch)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t = time.time()
    ds = load_dataset(a.dataset, a.convex_axes, stage2=not a.no_stage2)
    ds["resid"] = a.resid
    print(f"{len(ds['recs'])} asteroids with raw points; {len(ds['names'])} tabular features", flush=True)
    Q, H, fold = cross_validate(a.arch, ds, repeats=a.repeats, epochs=a.epochs, aug=a.aug,
                                dropout=a.dropout, wd=a.wd, bs=a.bs, lr=a.lr)
    out = a.out or a.dataset
    tag = a.tag or a.arch
    path = os.path.join(out, f"_delta_nn_{tag}.npz")
    np.savez(path, Q=Q, H=H, fold=fold, numbers=ds["numbers"])
    print(f"[{tag}] wrote {path} ({(time.time() - t) / 60:.1f} min); evaluate with "
          f"python -m ellinv.delta {a.dataset} --nn-pred {path}", flush=True)

if __name__ == "__main__":
    main()
