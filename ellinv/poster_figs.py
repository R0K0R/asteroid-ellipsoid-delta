"""Poster figures from the final evaluation (ellinv.final), the learning curve (ellinv.curve)
and the feature-group ablation (ab_*.txt of the arch run).

    python -m ellinv.poster_figs runs/full_merged/models_final --curve runs/full_merged/models/_learning_curve.json \
        --ablation runs/full_merged/models2 --out figures/poster
"""
import argparse
import glob
import json
import os
import re

import numpy as np

C = dict(final="#1f4e9c", base="#7fa7d9", rule="#8c8c8c", rand="#c8c8c8", accent="#c0392b")


def setup():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    # static Noto Sans CJK (Regular/Bold) if given, else system Noto CJK fonts; a variable font
    # (NotoSansCJK-VF) renders in its default Thin instance in matplotlib, so skip it
    d = os.environ.get("CJK_FONT_DIR")
    files = glob.glob(os.path.join(d, "*.ttc")) if d else font_manager.findSystemFonts()
    for f in files:
        if "Noto" in f and "CJK" in f and "VF" not in f and any(w in f for w in ("Regular", "Bold")):
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 14,
                         "savefig.dpi": 200, "figure.dpi": 100, "axes.unicode_minus": False})
    return plt


def savings(score, y):
    o = np.argsort(-score)
    k = np.arange(1, len(y) + 1)
    return k / len(y), np.cumsum(~y[o]) / k


def fig_savings(plt, z, out):
    taus = list(z["taus"])
    full = z["full"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, t in zip(axs, (15.0, 30.0)):
        j = taus.index(t)
        y = z["Y"][full, j]
        for key, lab, col, ls in (("P_final", "Δ 모델 (전체 특징)", C["final"], "-"),
                                  ("P_gbt_base", "Δ 모델 (기본 특징)", C["base"], "-"),
                                  ("rule", "단일 특징 규칙", C["rule"], "--")):
            f, m = savings(z[key][full, j], y)
            k0 = np.searchsorted(f, 0.01)                 # below 1 % only a few objects, noisy
            ax.plot(f[k0:] * 100, m[k0:] * 100, ls, color=col, lw=2.2, label=lab)
        ax.axhline((1 - y.mean()) * 100, color=C["rand"], ls=":", lw=2, label="무작위 선택")
        ax.set_xlabel("볼록 탐색 생략 비율 (%)")
        ax.set_ylabel("생략 천체 중 허용 오차 초과 비율 (%)")
        ax.set_title(f"극 허용 오차 {t:g}°")
        ax.set_xlim(0, 100); ax.set_ylim(0, max(45, (1 - y.mean()) * 100 + 5))
    axs[1].legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_savings.png")); plt.close(fig)


def fig_auc_tau(plt, summ, out):
    t = np.array(summ["taus"])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for key, lab, col, ls in (("final", "Δ 모델 (전체 특징)", C["final"], "-"), ("gbt_base", "Δ 모델 (기본 특징)", C["base"], "-"),
                              ("rule", "단일 특징 규칙", C["rule"], "--")):
        ax.plot(t, summ["auc"][key], ls, marker="o", color=col, lw=2.2, ms=5, label=lab)
    ax.axhline(0.5, color=C["rand"], ls=":", lw=2, label="무작위")
    ax.set_xlabel("극 허용 오차 τ (°)"); ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.0); ax.legend(frameon=False, fontsize=11, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    ax.set_title("허용 오차별 판정 성능")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_auc_vs_tau.png")); plt.close(fig)


def parse_ablation(d):
    rows = {}
    for p in glob.glob(os.path.join(d, "ab_*.txt")):
        txt = open(p).read()
        name = re.search(r"^\[(\w+)\]", txt, re.M).group(1)
        auc = {float(m.group(1)): float(m.group(2)) for m in
               re.finditer(r"pole<(\d+)\s.*?hist AUC ([0-9.]+)", txt)}
        rows[name] = auc
    return rows


def fig_ablation(plt, rows, summ, out):
    order = [("base", "기본 특징"), ("fisher", "+ Fisher 불확도"), ("map", "+ 극 χ² 지도"), ("resid", "+ 잔차 구조"),
             ("resamp", "+ 재표본 안정성"), ("noLite", "+ 위 네 가지 모두"), ("lite", "+ 중간 모델")]
    allv = dict(zip(summ["taus"], summ["auc"]["gbt_all"]))
    labels = [l for k, l in order if k in rows] + ["전체 특징"]
    v15 = [rows[k][15.0] for k, _ in order if k in rows] + [allv[15.0]]
    v30 = [rows[k][30.0] for k, _ in order if k in rows] + [allv[30.0]]
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.barh(y + 0.2, v30, 0.38, color=C["final"], label="τ = 30°")
    ax.barh(y - 0.2, v15, 0.38, color=C["base"], label="τ = 15°")
    for yy, a, b in zip(y, v30, v15):
        ax.text(a + 0.002, yy + 0.2, f"{a:.3f}", va="center", fontsize=10)
        ax.text(b + 0.002, yy - 0.2, f"{b:.3f}", va="center", fontsize=10)
    hl = labels.index("+ 중간 모델")
    ax.get_yticklabels()
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.get_yticklabels()[hl].set_color(C["accent"]); ax.get_yticklabels()[hl].set_fontweight("bold")
    ax.set_xlim(0.76, 0.95); ax.set_xlabel("AUC (GBT)")
    ax.set_title("추가 특징 그룹별 효과")
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_ablation.png")); plt.close(fig)


def fig_curve(plt, rows, out):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for t, col in ((30, C["final"]), (15, C["base"])):
        n = np.array([r["n"] for r in rows]); a = np.array([r[f"auc_pole<{t}"] for r in rows])
        un = np.unique(n)
        ax.plot(n, a, "o", color=col, alpha=0.45, ms=5)
        ax.plot(un, [a[n == u].mean() for u in un], "-", color=col, lw=2.2, label=f"τ = {t}°")
    ax.set_xscale("log"); ax.set_xlabel("학습 천체 수"); ax.set_ylabel("AUC (GBT, 기본 특징)")
    ax.set_title("학습 데이터 크기에 따른 성능")
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_learning_curve.png")); plt.close(fig)


def fig_calibration(plt, z, out):
    taus = list(z["taus"]); full = z["full"]
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot([0, 1], [0, 1], ":", color=C["rand"], lw=2)
    for t, col in ((30.0, C["final"]), (15.0, C["base"])):
        j = taus.index(t)
        p, y = z["P_final"][full, j], z["Y"][full, j]
        edges = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        ax.plot([p[idx == k].mean() for k in range(10)], [y[idx == k].mean() for k in range(10)], "o-",
                color=col, lw=2.2, ms=6, label=f"τ = {t:g}°")
    ax.set_xlabel("예측 확률 P(|Δ| < τ)"); ax.set_ylabel("실제 비율")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_title("확률 보정")
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig5_calibration.png")); plt.close(fig)


def fig_correction(plt, z, out):
    from .delta import QUANTS, TARGETS
    D, Q = z["D"], z["Q_gbt_all"]
    med = len(QUANTS) // 2
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, t, unit, rng, fmt in ((axs[0], "dbeta", "°", 60, ".1f"), (axs[1], "dab", "", 0.5, ".3f")):
        i = TARGETS.index(t)
        y = D[:, i]; m = np.isfinite(y)
        bins = np.linspace(0, rng, 41)
        ax.hist(np.abs(y[m]), bins, color=C["rand"], label=f"보정 전 (평균 {np.mean(np.abs(y[m])):{fmt}}{unit})")
        ax.hist(np.abs(y[m] - Q[m, i, med]), bins, histtype="step", lw=2.2, color=C["final"],
                label=f"보정 후 (평균 {np.mean(np.abs(y[m] - Q[m, i, med])):{fmt}}{unit})")
        ax.set_xlabel("|β 볼록 − β 타원체| (°)" if t == "dbeta" else "|a/b 볼록 − a/b 타원체|")
        ax.set_ylabel("천체 수"); ax.legend(frameon=False, fontsize=11)
        ax.set_title("극 위도 보정" if t == "dbeta" else "축비 보정")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_correction.png")); plt.close(fig)


def fig_heatmap(plt, z, out):
    taus = list(z["taus"]); full = z["full"]
    show = [10.0, 15.0, 20.0, 30.0, 45.0]
    targets = [0.02, 0.05, 0.10]
    M = np.zeros((len(show), len(targets)))
    for a, t in enumerate(show):
        j = taus.index(t)
        f, m = savings(z["P_final"][full, j], z["Y"][full, j])
        for b, tg in enumerate(targets):
            k = np.flatnonzero(m <= tg)
            M[a, b] = f[k.max()] * 100 if len(k) else 0.0
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for a in range(len(show)):
        for b in range(len(targets)):
            ax.text(b, a, f"{M[a, b]:.0f}%", ha="center", va="center", fontsize=13,
                    color="white" if M[a, b] > 55 else "black")
    ax.set_xticks(range(len(targets))); ax.set_xticklabels([f"{int(t * 100)}%" for t in targets])
    ax.set_yticks(range(len(show))); ax.set_yticklabels([f"{t:g}°" for t in show])
    ax.set_xlabel("허용하는 놓친 오차 비율"); ax.set_ylabel("극 허용 오차 τ")
    ax.set_title("생략 가능한 볼록 탐색 비율")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig7_savings_table.png")); plt.close(fig)
    return M


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("final_dir")
    ap.add_argument("--curve", required=True)
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--out", default="figures/poster")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    plt = setup()
    z = np.load(os.path.join(a.final_dir, "final_eval.npz"))
    summ = json.load(open(os.path.join(a.final_dir, "final_eval.json")))
    fig_savings(plt, z, a.out)
    fig_auc_tau(plt, summ, a.out)
    fig_ablation(plt, parse_ablation(a.ablation), summ, a.out)
    fig_curve(plt, json.load(open(a.curve)), a.out)
    fig_calibration(plt, z, a.out)
    fig_correction(plt, z, a.out)
    M = fig_heatmap(plt, z, a.out)
    print("skippable % (rows 10,15,20,30,45 deg; cols missed<=2,5,10 %):\n", np.round(M, 1))


if __name__ == "__main__":
    main()
