"""심화 분석(탐색적, deep_analysis_plan.md): 클래스별 정밀도·재현율·F1과 혼동행렬 변화. 학습 없음.

실행(03_design_data에서): python -I code/analyze_deep.py
출력: results/v2/deep_class_prf.csv, results/v2/deep_confusion.csv, deep_analysis.md
"""
import csv

import numpy as np

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
V1, V2 = "results/", "results/v2/"


def rd(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(stem, cond, seeds, level=None):
    """지표 {(class): {p, r, f: 배열[시드]}}, 혼동행렬 배열[시드, 실제, 예측]."""
    rows = [r for r in rd(stem + ".csv") if r["condition"] == cond and int(r["seed"]) in seeds
            and (level is None or int(r["subsample"]) == level)]
    cmr = [r for r in rd(stem + "_confusion.csv") if r["condition"] == cond and int(r["seed"]) in seeds
           and (level is None or int(r["subsample"]) == level)]
    classes = [c for c in CLASSES if any(r["class"] == c for r in rows)]
    si = {s: i for i, s in enumerate(seeds)}
    m = {c: {k: np.full(len(seeds), np.nan) for k in ("precision", "recall", "f1")} for c in classes}
    for r in rows:
        for k in ("precision", "recall", "f1"):
            m[r["class"]][k][si[int(r["seed"])]] = float(r[k])
    cm = np.zeros((len(seeds), len(classes), len(classes)))
    ci = {c: i for i, c in enumerate(classes)}
    for r in cmr:
        cm[si[int(r["seed"])], ci[r["true_class"]], ci[r["pred_class"]]] += int(r["count"])
    assert len(rows) == len(seeds) * len(classes) and len(cmr) == len(seeds) * len(classes) ** 2, (stem, cond, level, len(rows), len(cmr))
    assert (cm.sum(axis=2) > 0).all()
    return classes, m, cm


def main():
    s10, s20, s5 = list(range(10)), list(range(20)), list(range(5))
    v1 = V1 + "results_raw"
    comps = [("A", "1차 D4 − 1차 기준", (v1, "aug", None), (v1, "baseline", None), s10),
             ("B1", "E2 rot − 1차 기준", (V2 + "E2_rot", "rot", None), (v1, "baseline", None), s10),
             ("B2", "E2 flip − 1차 기준", (V2 + "E2_flip", "flip", None), (v1, "baseline", None), s10)]
    for i, L in enumerate((25, 50, 100, 200, 350)):
        e1 = V2 + "E1_main"
        comps.append(("C%d" % (i + 1), "E1 n=%d: 증강 − 기준" % L, (e1, "aug", L), (e1, "baseline", L), s20))
    comps += [("D", "랏 분할 D4 − 랏 분할 기준", (V1 + "results_lot", "aug", None), (V1 + "results_lot", "baseline", None), s10),
              ("E1'", "E3-④(b) Scratch 가중 − 1차 기준", (V2 + "E3_4b_weighted", "baseline", None), (v1, "baseline", None), s10),
              ("E2'", "E3-④(a) 64×64 − 1차 기준", (V2 + "E3_4a_64", "baseline", None), (v1, "baseline", None), s5)]
    for tag in ("nearest48", "nearest128", "nearest64", "max32"):
        comps.append(("F-" + tag, "2클래스 %s − nearest32" % tag, (V2 + "E3_" + tag, tag, None), (V2 + "E3_nearest32", "nearest32", None), s10))

    prf, conf, md = [], [], []
    md.append("# 심화 분석 (탐색적, 2026-12-03)\n")
    md.append("계획: `deep_analysis_plan.md`. 검정 없음, 판정 변경 없음. 모든 비교와 모든 클래스를 싣는다. 값은 시드 평균, Δ = 비교 조건 − 기준(같은 시드 쌍). "
              "\"+n\"은 Δ>0인 시드 수, \"무예측\"은 예측이 0건인 시드 수(기준/비교; 이때 정밀도는 0으로 기록)이다. 전체 값은 `results/v2/deep_class_prf.csv`, `deep_confusion.csv`.\n")
    for cid, title, new, base, seeds in comps:
        cl, mn, cmn = load(new[0], new[1], seeds, new[2])
        clb, mb, cmb = load(base[0], base[1], seeds, base[2])
        assert cl == clb
        # 같은 테스트 세트인지: 실제 클래스별 장수가 시드마다 같아야 한다
        assert np.array_equal(cmn.sum(axis=2), cmb.sum(axis=2)), cid
        md.append("\n## %s. %s (시드 %d개)\n" % (cid, title, len(seeds)))
        md.append("| 클래스 | 정밀도 기준→비교 (Δ±SD, +n) | 재현율 기준→비교 (Δ±SD, +n) | F1 Δ | 예측 장수 기준→비교 | 무예측 |")
        md.append("|---|---|---|---|---|---|")
        pn, pb = cmn.sum(axis=1), cmb.sum(axis=1)
        for j, c in enumerate(cl):
            cells = []
            row = [cid, title, c, len(seeds)]
            for k in ("precision", "recall", "f1"):
                d = mn[c][k] - mb[c][k]
                row += [round(float(mb[c][k].mean()), 6), round(float(mn[c][k].mean()), 6), round(float(d.mean()), 6), round(float(d.std(ddof=1)), 6), int((d > 0).sum())]
                cells.append("%.3f→%.3f (%+.3f±%.3f, +%d)" % (mb[c][k].mean(), mn[c][k].mean(), d.mean(), d.std(ddof=1), int((d > 0).sum())))
            z0, z1 = int((pb[:, j] == 0).sum()), int((pn[:, j] == 0).sum())
            row += [round(float(pb[:, j].mean()), 2), round(float(pn[:, j].mean()), 2), z0, z1]
            prf.append(row)
            md.append("| %s | %s | %s | %+.3f | %.1f→%.1f | %d/%d |" % (c, cells[0], cells[1], (mn[c]["f1"] - mb[c]["f1"]).mean(), pb[:, j].mean(), pn[:, j].mean(), z0, z1))
        rb = (cmb / cmb.sum(axis=2, keepdims=True)).mean(axis=0)
        rn = (cmn / cmn.sum(axis=2, keepdims=True)).mean(axis=0)
        diff = rn - rb
        md.append("\n혼동행렬 변화 (행 = 실제, 열 = 예측, 행 비율의 차이, %p):\n")
        md.append("| 실제＼예측 | " + " | ".join(cl) + " |")
        md.append("|---" * (len(cl) + 1) + "|")
        for i, t in enumerate(cl):
            md.append("| %s | " % t + " | ".join("%+.1f" % (100 * diff[i, j]) for j in range(len(cl))) + " |")
            for j, p in enumerate(cl):
                conf.append([cid, title, t, p, round(float(rb[i, j]), 6), round(float(rn[i, j]), 6), round(float(diff[i, j]), 6),
                             round(float(cmb[:, i, j].mean()), 3), round(float(cmn[:, i, j].mean()), 3)])

    head = ["id", "comparison", "class", "n_seeds"]
    for k in ("precision", "recall", "f1"):
        head += [k + s for s in ("_base", "_new", "_delta", "_delta_sd", "_seeds_up")]
    head += ["pred_count_base", "pred_count_new", "seeds_no_pred_base", "seeds_no_pred_new"]
    for path, h, rows in ((V2 + "deep_class_prf.csv", head, prf),
                          (V2 + "deep_confusion.csv", ["id", "comparison", "true_class", "pred_class", "rate_base", "rate_new", "rate_delta", "count_base", "count_new"], conf)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(h)
            w.writerows(rows)
    with open("deep_analysis.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("비교 %d개, 지표 %d행, 혼동 %d행" % (len(comps), len(prf), len(conf)))


if __name__ == "__main__":
    main()
