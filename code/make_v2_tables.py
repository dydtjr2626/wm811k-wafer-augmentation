"""논문의 2차 연구 그림과 부록 표를 원자료 CSV에서 만든다.

실행(03_design_data 또는 재현 패키지 최상위에서):
  python -I code/make_v2_tables.py <결과 폴더(results)> <출력 폴더>
입력: <결과 폴더>/v2/E1_main.csv, E3_*.csv, deep_class_prf.csv
출력: fig_e1_levels.png, fig_e3_grid.png, tables_appendix.md
"""
import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFECTS = ["Near-full", "Donut", "Random", "Scratch", "Loc", "Center", "Edge-Loc", "Edge-Ring"]
LEVELS = [25, 50, 100, 200, 350]


def rd(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main(res, out):
    v2 = os.path.join(res, "v2")
    os.makedirs(out, exist_ok=True)
    md = []

    # ---------- E1: 40칸 표와 그림 ----------
    F = {}
    for r in rd(os.path.join(v2, "E1_main.csv")):
        F.setdefault((r["condition"], r["class"], int(r["subsample"])), []).append(float(r["f1"]))
    status = {}
    for c in DEFECTS:
        for L in LEVELS:
            if c == "Near-full" and L > 50:
                status[(c, L)] = "제외(특례)"
            elif np.mean(F[("baseline", c, L)]) < 0.05:
                status[(c, L)] = "제외(바닥)"
            else:
                status[(c, L)] = "분석"
        used = [L for L in LEVELS if status[(c, L)] == "분석"]
        if len(used) == 1:
            status[(c, used[0])] = "제외(수준 1개)"
    md.append("<<E1>>")
    md.append("| 클래스 | n | 기준 F1 | 증강 F1 | ΔF1 | H2 분석 |")
    md.append("|---|---|---|---|---|---|")
    for c in DEFECTS:
        for L in LEVELS:
            b, g = np.mean(F[("baseline", c, L)]), np.mean(F[("aug", c, L)])
            md.append("| %s | %d | %.3f | %.3f | %+.3f | %s |" % (c, L, b, g, g - b, status[(c, L)]))

    fig, axes = plt.subplots(2, 4, figsize=(10, 5), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, DEFECTS):
        d = [np.mean(F[("aug", c, L)]) - np.mean(F[("baseline", c, L)]) for L in LEVELS]
        ax.axhline(0, color="gray", lw=0.8)
        ax.plot(LEVELS, d, color="#bbbbbb", lw=1)
        for L, v in zip(LEVELS, d):
            used = status[(c, L)] == "분석"
            ax.plot(L, v, "o", ms=6, color="#3b6fb6", mfc="#3b6fb6" if used else "white")
        ax.set_title(c, fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(LEVELS)
        ax.set_xticklabels([str(L) for L in LEVELS], fontsize=7)
        ax.minorticks_off()
        ax.tick_params(axis="y", labelsize=8)
    fig.supxlabel("training maps per defect class n (log scale)", fontsize=9)
    fig.supylabel("mean ΔF1 (augmented − baseline), 20 seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_e1_levels.png"), dpi=140)
    plt.close(fig)

    # ---------- E3: 2클래스 그림과 표 ----------
    tags = ["nearest32", "nearest48", "nearest64", "nearest128", "max32"]
    vals = [[float(r["f1"]) for r in rd(os.path.join(v2, "E3_%s.csv" % t)) if r["class"] == "Scratch"] for t in tags]
    md.append("<<E3>>")
    md.append("| 조건 | Scratch F1 평균 | 최소 | 최대 | 정밀도 평균 | 재현율 평균 |")
    md.append("|---|---|---|---|---|---|")
    for t, v in zip(tags, vals):
        rows = [r for r in rd(os.path.join(v2, "E3_%s.csv" % t)) if r["class"] == "Scratch"]
        md.append("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (t, np.mean(v), min(v), max(v),
                  np.mean([float(r["precision"]) for r in rows]), np.mean([float(r["recall"]) for r in rows])))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, v in enumerate(vals):
        ax.plot([i] * len(v), v, "o", color="#9bb8dd", ms=4)
        ax.plot([i - 0.2, i + 0.2], [np.mean(v)] * 2, color="#1f4e8c", lw=2.5)
    ax.axhline(2 / 3, color="#c0392b", ls="--", lw=1, label="predict all as Scratch (F1 = 0.667)")
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(["32 nearest", "48 nearest", "64 nearest", "128 nearest", "32 max"], fontsize=8)
    ax.set_ylabel("Scratch F1 (2-class), 10 seeds")
    ax.set_ylim(0.2, 0.85)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_e3_grid.png"), dpi=140)
    plt.close(fig)

    # ---------- 부록 D: 15개 비교의 모든 클래스 정밀도·재현율 ----------
    md.append("<<DEEP>>")
    rows = rd(os.path.join(v2, "deep_class_prf.csv"))
    ids = []
    for r in rows:
        if r["id"] not in ids:
            ids.append(r["id"])
    for k, cid in enumerate(ids, 1):
        sub = [r for r in rows if r["id"] == cid]
        md.append("")
        md.append("**표 D%d. %s** (시드 %s개)" % (k, sub[0]["comparison"], sub[0]["n_seeds"]))
        md.append("")
        md.append("| 클래스 | 정밀도 기준 → 비교 | Δ±SD | 재현율 기준 → 비교 | Δ±SD | ΔF1 | 예측 0건 시드(기준/비교) |")
        md.append("|---|---|---|---|---|---|---|")
        for r in sub:
            f = lambda key: float(r[key])
            md.append("| %s | %.3f → %.3f | %+.3f±%.3f | %.3f → %.3f | %+.3f±%.3f | %+.3f | %s/%s |" % (
                r["class"], f("precision_base"), f("precision_new"), f("precision_delta"), f("precision_delta_sd"),
                f("recall_base"), f("recall_new"), f("recall_delta"), f("recall_delta_sd"), f("f1_delta"),
                r["seeds_no_pred_base"], r["seeds_no_pred_new"]))
    with open(os.path.join(out, "tables_appendix.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("비교 %d개, E1 40칸, 그림 2개 저장: %s" % (len(ids), out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
