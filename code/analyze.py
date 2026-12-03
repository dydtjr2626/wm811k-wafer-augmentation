"""사전 정한 분석 규칙(design_v1.md + design_changes.md)대로 본 실험 결과를 요약한다.

실행: python -I code/analyze.py results/results_raw.csv results/
출력: analysis_class_table.csv, analysis_group.csv, analysis_report.txt, fig_delta_f1.png
규칙: 시드별 쌍 비교(같은 분할·초기값), 95% CI는 t 분포, 기준 F1 평균 < 0.05 클래스는 '학습 실패'로 분리.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

FLOOR = 0.05
DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


def ci95(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def main(src, outdir):
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    f1 = defaultdict(dict)   # (cls, cond) -> {seed: f1}
    ntr = defaultdict(list)
    for r in rows:
        s = int(r["seed"])
        f1[(r["class"], r["condition"])][s] = float(r["f1"])
        if r["condition"] == "baseline":
            ntr[r["class"]].append(int(r["n_train"]))
    seeds = sorted(f1[("Center", "baseline")])
    out = []
    rep = []
    P = rep.append

    # 클래스별 표
    table = {}
    for c in DEFECTS:
        b = np.array([f1[(c, "baseline")][s] for s in seeds])
        a = np.array([f1[(c, "aug")][s] for s in seeds])
        d = a - b
        m, lo, hi = ci95(d)
        failed = b.mean() < FLOOR
        # 정규화 이득: 시드별 d/(1-b)
        ng = d / np.maximum(1 - b, 1e-9)
        ngm = ng.mean()
        table[c] = dict(n_train=float(np.mean(ntr[c])), base=b.mean(), aug=a.mean(), d=m, lo=lo, hi=hi,
                        ng=ngm, failed=failed, dseed=d, bseed=b,
                        wins=int((d > 0).sum()))
    with open(os.path.join(outdir, "analysis_class_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "mean_n_train", "baseline_f1", "aug_f1", "delta_f1", "ci_low", "ci_high",
                    "normalized_gain", "seeds_aug_better", "learning_failed"])
        for c in sorted(DEFECTS, key=lambda k: table[k]["n_train"]):
            t = table[c]
            w.writerow([c, round(t["n_train"], 1), round(t["base"], 4), round(t["aug"], 4), round(t["d"], 4),
                        round(t["lo"], 4), round(t["hi"], 4), round(t["ng"], 4), t["wins"], int(t["failed"])])
    P("[클래스별: 학습 세트 크기 오름차순]  (평균 over 시드 %d개)" % len(seeds))
    P("%-10s %8s %8s %8s %9s %20s %8s %5s %s" % ("class", "n_train", "base", "aug", "dF1", "95%CI", "normG", "win", "flag"))
    for c in sorted(DEFECTS, key=lambda k: table[k]["n_train"]):
        t = table[c]
        P("%-10s %8.0f %8.3f %8.3f %+9.4f [%+.4f,%+.4f] %+8.3f %2d/10 %s" % (
            c, t["n_train"], t["base"], t["aug"], t["d"], t["lo"], t["hi"], t["ng"], t["wins"],
            "학습실패(분리)" if t["failed"] else ""))

    # 그룹 비교(사전 규칙: 학습 세트 크기 하위 3 vs 상위 3 결함 클래스)
    order = sorted(DEFECTS, key=lambda k: table[k]["n_train"])
    sparse = order[:3]
    major = order[-3:]
    P("")
    P("희소 그룹(하위 3): " + ", ".join(sparse) + " | 다수 그룹(상위 3): " + ", ".join(major))
    P("학습 실패 클래스: " + (", ".join(c for c in DEFECTS if table[c]["failed"]) or "없음"))
    sp = np.array([np.mean([table[c]["dseed"][i] for c in sparse if not table[c]["failed"]]) for i in range(len(seeds))])
    mj = np.array([np.mean([table[c]["dseed"][i] for c in major if not table[c]["failed"]]) for i in range(len(seeds))])
    diff = sp - mj
    m1, l1, h1 = ci95(sp)
    m2, l2, h2 = ci95(mj)
    m3, l3, h3 = ci95(diff)
    t_stat, p_t = stats.ttest_1samp(diff, 0.0)
    try:
        wil = stats.wilcoxon(diff)
        p_w = wil.pvalue
    except ValueError:
        p_w = float("nan")
    P("희소 그룹 평균 dF1 = %+.4f [%+.4f,%+.4f]" % (m1, l1, h1))
    P("다수 그룹 평균 dF1 = %+.4f [%+.4f,%+.4f]" % (m2, l2, h2))
    P("차이(희소-다수)   = %+.4f [%+.4f,%+.4f]  t검정 p=%.4f, Wilcoxon p=%.4f" % (m3, l3, h3, p_t, p_w))
    # 정규화 이득 그룹 비교
    def gseed(group):
        return np.array([np.mean([table[c]["dseed"][i] / max(1 - table[c]["bseed"][i], 1e-9)
                                  for c in group if not table[c]["failed"]]) for i in range(len(seeds))])
    ng_diff = gseed(sparse) - gseed(major)
    m4, l4, h4 = ci95(ng_diff)
    P("정규화 이득 차이(희소-다수) = %+.4f [%+.4f,%+.4f]" % (m4, l4, h4))
    with open(os.path.join(outdir, "analysis_group.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "sparse_dF1", "major_dF1", "diff", "norm_gain_diff"])
        for i, s in enumerate(seeds):
            w.writerow([s, round(sp[i], 5), round(mj[i], 5), round(diff[i], 5), round(ng_diff[i], 5)])

    # 순위상관(학습 실패 클래스 제외)
    ok = [c for c in DEFECTS if not table[c]["failed"]]
    x = np.log([table[c]["n_train"] for c in ok])
    y = [table[c]["d"] for c in ok]
    rho, p_rho = stats.spearmanr(x, y)
    P("")
    P("Spearman(log 학습크기, 평균 dF1), 학습실패 제외 %d개 클래스: rho=%+.3f, p=%.3f" % (len(ok), rho, p_rho))
    yn = [table[c]["ng"] for c in ok]
    rho2, p2 = stats.spearmanr(x, yn)
    P("Spearman(log 학습크기, 정규화 이득): rho=%+.3f, p=%.3f" % (rho2, p2))
    top = max(ok, key=lambda c: table[c]["base"])
    ngs = table[top]["dseed"] / np.maximum(1 - table[top]["bseed"], 1e-9)
    P("  주의: 정규화 이득은 기준 F1이 1에 가까우면 분모(1-F1)가 작아 불안정하다(예: %s 기준 F1 %.3f, 시드별 %+.2f~%+.2f)." % (top, table[top]["base"], ngs.min(), ngs.max()))
    P("  따라서 이 보조 지표는 결론 근거로 쓰지 않고 한계로만 보고한다.")
    # 시드별 상관 분포
    rs = []
    for i in range(len(seeds)):
        r_, _ = stats.spearmanr(x, [table[c]["dseed"][i] for c in ok])
        rs.append(r_)
    P("시드별 rho: 평균 %+.3f, 범위 [%+.3f, %+.3f], 음수인 시드 %d/%d" % (np.mean(rs), min(rs), max(rs), sum(r_ < 0 for r_ in rs), len(rs)))

    # 사전 판정 기준
    support = (m3 > 0) and (l3 > 0) and (rho < 0)
    P("")
    P("사전 판정 기준(희소 평균>다수, 차이 CI가 0 제외, 상관 음수) 충족 여부: %s" % ("충족" if support else "미충족"))
    P("  - 희소>다수: %s | 차이 CI 0 제외: %s | rho<0: %s" % (m3 > 0, l3 > 0, rho < 0))

    # 전체 정확도 보조 지표는 없음(클래스별 F1만 사전 지정)
    with open(os.path.join(outdir, "analysis_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cs = sorted(DEFECTS, key=lambda k: table[k]["n_train"])
        fig, ax = plt.subplots(figsize=(7, 4))
        xs = np.arange(len(cs))
        ms = [table[c]["d"] for c in cs]
        err = [[table[c]["d"] - table[c]["lo"] for c in cs], [table[c]["hi"] - table[c]["d"] for c in cs]]
        cols = ["#bbbbbb" if table[c]["failed"] else "#3b6fb6" for c in cs]
        ax.bar(xs, ms, yerr=err, color=cols, capsize=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(["%s\n(%d)" % (c, round(table[c]["n_train"])) for c in cs], fontsize=8)
        ax.set_ylabel("ΔF1 = F1(aug) − F1(baseline)")
        ax.set_title("Per-class F1 change by augmentation (mean, 95% CI, 10 seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig_delta_f1.png"), dpi=150)
    except Exception as e:  # 그림 실패가 분석을 막지 않게
        print("그림 생략:", e)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
