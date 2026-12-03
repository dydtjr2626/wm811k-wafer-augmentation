"""2차 연구(design_v2.md, 동결본 v2.2)의 사전 지정 분석: H2, H3a, H3b, H4(Holm), H5(보조), S1~S4, E3 서술.

판정은 설계 문서의 지표와 기준으로만 한다. 코드는 결과를 본 뒤 바꾸지 않는다(바꾸면 design_changes.md에 기록).
실행 예:
  python -I code/analyze_v2.py --v1 results/results_raw.csv --dir results/v2 --out results/v2/analysis_v2
입력 파일(--dir 안, 있는 것만 사용):
  E1_*.csv (subsample 열 포함, 조건 baseline/aug, 시드 0~19), E2_rot.csv, E2_flip.csv (조건 rot/flip, 시드 0~9),
  E3_nearest32.csv, E3_nearest48.csv, E3_nearest64.csv, E3_nearest128.csv, E3_max32.csv (조건 = 태그, 시드 0~9),
  E3_4a_64.csv (9클래스 64x64 기준, 시드 0~4), E3_4b_weighted.csv (9클래스 32x32 Scratch 가중, 시드 0~9)
출력: <out>_report.txt, <out>_judgement.csv
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np
from scipy import stats

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
SPARSE = ["Near-full", "Donut", "Random"]
MAJOR = ["Center", "Edge-Loc", "Edge-Ring"]
LEVELS = [25, 50, 100, 200, 350]
FLOOR = 0.05
ALPHA = 0.025          # Holm 기준(양측 95% 구간의 한쪽 꼬리)
DELTA = 0.05           # 동등성 허용 폭(S3)
RATIO = 7656 / 35726   # n_테스트 / n_학습 (1차 분할, S1 보정)
NBOOT = 2000
BOOT_SEED = 20261202


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["seed"] = int(r["seed"])
                r["f1"] = float(r["f1"])
                r["n_train"] = int(r["n_train"])
                if "subsample" in r and r["subsample"] not in (None, ""):
                    r["subsample"] = int(r["subsample"])
                rows.append(r)
    return rows


def files(d, pattern):
    return sorted(p for p in glob.glob(os.path.join(d, pattern)) if not p.endswith("_confusion.csv"))


def corrected(diff, ratio=RATIO, delta=DELTA):
    """S1: Nadeau–Bengio 보정 t(분산 인자 1/J + 비율). 단측 p는 H1: 평균 > 0."""
    d = np.asarray(diff, float)
    J = len(d)
    m, s2 = d.mean(), d.var(ddof=1)
    out = {"n": J, "mean": m}
    for name, se in (("corr", np.sqrt((1 / J + ratio) * s2)), ("plain", np.sqrt(s2 / J))):
        df = J - 1
        tc = stats.t.ppf(0.975, df)
        t = m / se if se > 0 else np.inf
        # TOST(동등성): 귀무 |평균| >= delta
        p_lo = 1 - stats.t.cdf((m + delta) / se, df)
        p_up = stats.t.cdf((m - delta) / se, df)
        out[name] = {"se": se, "lo": m - tc * se, "hi": m + tc * se, "p_one": 1 - stats.t.cdf(t, df),
                     "p_tost": max(p_lo, p_up), "ci90": (m - stats.t.ppf(0.95, df) * se, m + stats.t.ppf(0.95, df) * se),
                     "mde80": (tc + stats.t.ppf(0.80, df)) * se}
    return out


def boot_mean(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(NBOOT, len(d)))
    return d[idx].mean(axis=1)


def group_diff(f1, cond, base="baseline", seeds=None, base_means=None):
    """시드별 (희소 그룹 평균 ΔF1) − (다수 그룹 평균 ΔF1). 바닥 효과 클래스(기준 F1 평균 < FLOOR)는 그룹에서 뺀다."""
    ok = [c for c in SPARSE + MAJOR if base_means[c] >= FLOOR]
    sp, mj = [c for c in SPARSE if c in ok], [c for c in MAJOR if c in ok]
    out = []
    for s in seeds:
        dsp = np.mean([f1[(cond, c, s)] - f1[(base, c, s)] for c in sp])
        dmj = np.mean([f1[(cond, c, s)] - f1[(base, c, s)] for c in mj])
        out.append(dsp - dmj)
    return np.array(out), sp, mj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep, judge = [], []
    P = rep.append
    rng = np.random.default_rng(BOOT_SEED)

    # ---------- 1차 원자료: 기준 F1 평균, S1~S4 ----------
    v1 = read_rows([a.v1])
    f1v1 = {(r["condition"], r["class"], r["seed"]): r["f1"] for r in v1}
    seeds1 = sorted({r["seed"] for r in v1})
    base_means = {c: np.mean([f1v1[("baseline", c, s)] for s in seeds1]) for c in DEFECTS}
    P("=== 1차 연구 원자료 재분석 (S1~S4, 탐색적: 이미 본 데이터이며 1차 판정을 바꾸지 않음) ===")
    d4, sp, mj = group_diff(f1v1, "aug", seeds=seeds1, base_means=base_means)
    s = corrected(d4)
    bs = boot_mean(d4, rng)
    P("그룹 차이(희소-다수) 평균 %+.4f, 시드 %d개" % (s["mean"], len(d4)))
    P("  S1 보정 t 95%% 구간 [%+.4f, %+.4f] (비보정 [%+.4f, %+.4f])" % (s["corr"]["lo"], s["corr"]["hi"], s["plain"]["lo"], s["plain"]["hi"]))
    P("  S2 시드 부트스트랩 95%% 구간 [%+.4f, %+.4f]" % tuple(np.percentile(bs, [2.5, 97.5])))
    P("  S3 TOST(δ=%.2f): 보정 p=%.4f (90%% 구간 [%+.4f, %+.4f]) → %s | 비보정 p=%.4f → %s" % (
        DELTA, s["corr"]["p_tost"], *s["corr"]["ci90"], "동등" if s["corr"]["p_tost"] < 0.05 else "동등 입증 못 함",
        s["plain"]["p_tost"], "동등" if s["plain"]["p_tost"] < 0.05 else "동등 입증 못 함"))
    P("  S4 검출 가능 최소 차이(80%% 검정력): 보정 %.4f, 비보정 %.4f" % (s["corr"]["mde80"], s["plain"]["mde80"]))
    P("  '동등 입증 못 함'은 '증거가 부족하다'이지 '효과가 없다'가 아니다.")
    P("")

    # ---------- E2: H3a, H3b ----------
    P("=== E2 증강 분해 (H3a: rot, H3b: flip; 주 검정, 보정 t) ===")
    p_h3 = {}
    for name, fname in (("H3a", "E2_rot.csv"), ("H3b", "E2_flip.csv")):
        path = os.path.join(a.dir, fname)
        cond = "rot" if name == "H3a" else "flip"
        if not os.path.exists(path):
            P("%s: 데이터 없음(%s)" % (name, fname)); judge.append([name, "데이터 없음"] + [""] * 6); continue
        rows = read_rows([path])
        f1 = dict(f1v1)
        for r in rows:
            f1[(cond, r["class"], r["seed"])] = r["f1"]
        seeds = sorted({r["seed"] for r in rows})
        diff, sp, mj = group_diff(f1, cond, seeds=seeds, base_means=base_means)
        c = corrected(diff)
        tost = c["corr"]["p_tost"]
        P("%s (%s): 시드 %d개, 그룹 차이 평균 %+.4f, 보정 95%% 구간 [%+.4f, %+.4f], 단측 p=%.4f; TOST(δ=%.2f) 보정 p=%.4f (비보정 %.4f)" % (
            name, cond, len(diff), c["mean"], c["corr"]["lo"], c["corr"]["hi"], c["corr"]["p_one"], DELTA, tost, c["plain"]["p_tost"]))
        P("  S4 검출 가능 최소 차이(보정) %.4f. 구성: 희소 %s, 다수 %s" % (c["corr"]["mde80"], ",".join(sp), ",".join(mj)))
        # 서술: 클래스별 ΔF1(D4, rot/flip)
        P("  클래스별 평균 ΔF1(D4 / %s): " % cond + ", ".join("%s %+.3f/%+.3f" % (
            k, np.mean([f1v1[("aug", k, t)] - f1v1[("baseline", k, t)] for t in seeds]),
            np.mean([f1[(cond, k, t)] - f1[("baseline", k, t)] for t in seeds])) for k in DEFECTS if base_means[k] >= FLOOR))
        p_h3[name] = c["corr"]["p_one"]
        judge.append([name, "보정 t, 그룹 차이(희소-다수) 평균", "%+.4f" % c["mean"], "[%+.4f, %+.4f]" % (c["corr"]["lo"], c["corr"]["hi"]), c["corr"]["p_one"],
                      "하한>0" if c["corr"]["lo"] > 0 else "하한≤0", "", "S3 TOST p=%.4f" % tost])
    P("")

    # ---------- E1: H2 ----------
    P("=== E1 통제된 subsampling (H2: 클래스 효과 제거 후 ΔF1 대 ln n 기울기 < 0) ===")
    h2 = None
    e1files = files(a.dir, "E1_*.csv")
    if not e1files:
        P("H2: 데이터 없음"); judge.append(["H2", "데이터 없음"] + [""] * 6)
    else:
        rows = read_rows(e1files)
        F, N = defaultdict(dict), defaultdict(dict)
        for r in rows:
            F[(r["condition"], r["class"], r["subsample"])][r["seed"]] = r["f1"]
            N[(r["class"], r["subsample"])].setdefault(r["seed"], r["n_train"])
        seeds = sorted({r["seed"] for r in rows})
        seed_idx = {s: i for i, s in enumerate(seeds)}
        P("시드 %d개(%d~%d), 수준 %s" % (len(seeds), seeds[0], seeds[-1], sorted({r["subsample"] for r in rows})))
        cells, excluded = {}, []
        for c in DEFECTS:
            for L in LEVELS:
                key = (c, L)
                if (c == "Near-full" and L not in (25, 50)):
                    excluded.append((c, L, "특례(Near-full은 25·50만)")); continue
                if ("baseline", c, L) not in F or ("aug", c, L) not in F:
                    excluded.append((c, L, "데이터 없음")); continue
                if any(N[key][s] != L for s in seeds if s in N[key]):
                    excluded.append((c, L, "가용 장수 < n")); continue
                b = np.array([F[("baseline", c, L)][s] for s in seeds]); g = np.array([F[("aug", c, L)][s] for s in seeds])
                if b.mean() < FLOOR:
                    excluded.append((c, L, "바닥 효과(기준 F1 평균 %.3f < %.2f)" % (b.mean(), FLOOR))); continue
                cells[key] = g - b
        by_class = defaultdict(list)
        for (c, L) in cells:
            by_class[c].append(L)
        use = {c: sorted(v) for c, v in by_class.items() if len(v) >= 2}
        for c, v in by_class.items():
            if len(v) < 2:
                for L in v:
                    excluded.append((c, L, "남은 수준이 1개뿐인 클래스"))
        P("분석에 쓴 셀 %d개, 제외한 셀 %d개" % (sum(len(v) for v in use.values()), len(excluded)))
        for c, L, why in excluded:
            P("  제외 (%s, n=%d): %s" % (c, L, why))

        def slope(seed_sample):
            num = den = 0.0
            for c, Ls in use.items():
                x = np.log(np.array(Ls, float)); y = np.array([cells[(c, L)][seed_sample].mean() for L in Ls])
                xd, yd = x - x.mean(), y - y.mean()
                num += float((xd * yd).sum()); den += float((xd ** 2).sum())
            return num / den

        if not use:
            P("H2: 분석에 쓸 수 있는 클래스가 없다(모두 제외)"); judge.append(["H2", "분석 불가(모두 제외)"] + [""] * 6)
        else:
            allidx = np.arange(len(seeds))
            est = slope(allidx)
            bsl = np.array([slope(rng.integers(0, len(seeds), size=len(seeds))) for _ in range(NBOOT)])
            lo, hi = np.percentile(bsl, [2.5, 97.5])
            p2 = float(np.mean(bsl >= 0))
            P("H2 기울기(ΔF1 / ln n) = %+.4f, 부트스트랩 95%% 구간 [%+.4f, %+.4f], 단측 p=%.4f → 보정 전 판정: %s" % (
                est, lo, hi, p2, "지지(상한<0)" if hi < 0 else "지지 못함(구간이 0을 포함하거나 양수)"))
            h2 = p2
            judge.append(["H2", "클래스 평균 제거 ΔF1 대 ln n 기울기", "%+.4f" % est, "[%+.4f, %+.4f]" % (lo, hi), p2, "상한<0" if hi < 0 else "상한≥0", "", ""])
        P("")
        P("수준별 클래스별 평균(기준 F1 / 증강 F1 / ΔF1):")
        for c in DEFECTS:
            line = []
            for L in LEVELS:
                if ("baseline", c, L) in F and ("aug", c, L) in F:
                    b = np.mean([F[("baseline", c, L)][s] for s in seeds]); g = np.mean([F[("aug", c, L)][s] for s in seeds])
                    line.append("n=%d: %.3f/%.3f/%+.3f" % (L, b, g, g - b))
            P("  %-10s " % c + " | ".join(line))
    P("")

    # ---------- E3 ----------
    P("=== E3 Scratch 진단 사다리 (2클래스 F1은 전부 Scratch로 예측해도 약 0.667) ===")
    E3 = {}
    for tag in ("nearest32", "nearest48", "nearest64", "nearest128", "max32"):
        path = os.path.join(a.dir, "E3_%s.csv" % tag)
        if os.path.exists(path):
            E3[tag] = {r["seed"]: r["f1"] for r in read_rows([path]) if r["class"] == "Scratch"}
    for tag, v in E3.items():
        P("  %-11s Scratch F1 평균 %.3f (시드 %d개, 범위 %.3f~%.3f)" % (tag, np.mean(list(v.values())), len(v), min(v.values()), max(v.values())))

    def paired(t1, t0):
        ss = sorted(set(E3[t1]) & set(E3[t0]))
        return np.array([E3[t1][s] - E3[t0][s] for s in ss])

    h4 = None
    for name, t1, t0, holm in (("H4", "nearest128", "nearest32", True), ("H5", "max32", "nearest32", False)):
        if t1 in E3 and t0 in E3:
            d = paired(t1, t0)
            bsm = boot_mean(d, rng)
            lo, hi = np.percentile(bsm, [2.5, 97.5]); p = float(np.mean(bsm <= 0))
            P("%s: F1(%s) − F1(%s) 평균 %+.4f, 부트스트랩 95%% 구간 [%+.4f, %+.4f], 단측 p=%.4f → %s%s" % (
                name, t1, t0, d.mean(), lo, hi, p, "지지(하한>0)" if lo > 0 else "지지 못함", "" if holm else " (보조, Holm 대상 아님)"))
            if holm:
                h4 = p
            judge.append([name, "F1(%s) − F1(%s)" % (t1, t0), "%+.4f" % d.mean(), "[%+.4f, %+.4f]" % (lo, hi), p, "하한>0" if lo > 0 else "하한≤0", "", "" if holm else "보조"])
        else:
            P("%s: 데이터 없음" % name); judge.append([name, "데이터 없음"] + [""] * 6)
    if "nearest48" in E3 and "nearest32" in E3:
        P("  서술: F1(48) − F1(32) 평균 %+.4f" % paired("nearest48", "nearest32").mean())
    if "nearest64" in E3 and "nearest32" in E3:
        P("  서술: F1(64) − F1(32) 평균 %+.4f" % paired("nearest64", "nearest32").mean())
    for tag, label in (("E3_4a_64.csv", "E3-④(a) 9클래스 64x64 기준 모델(시드 0~4)"), ("E3_4b_weighted.csv", "E3-④(b) 9클래스 32x32 Scratch 역빈도 가중(시드 0~9)")):
        path = os.path.join(a.dir, tag)
        if os.path.exists(path):
            v = [r["f1"] for r in read_rows([path]) if r["class"] == "Scratch"]
            P("  %s: Scratch F1 평균 %.4f (시드 %d개) → 바닥 규칙 %.2f %s" % (label, np.mean(v), len(v), FLOOR, "이상" if np.mean(v) >= FLOOR else "미만"))
    rp = os.path.join(a.dir, "E3_retention.csv")
    if os.path.exists(rp):
        P("  E3-① 보존 비율(중앙값; 표는 E3_retention.csv 참조)")
        for r in csv.DictReader(open(rp, encoding="utf-8")):
            P("    격자 %s %-7s 보존 비율 중앙 %s, 불량 칸 수/원본 불량 칩 수 중앙 %s" % (r["grid"], r["method"], r["retention_median"], r["cells_per_chip_median"]))
    P("")

    # ---------- Holm ----------
    P("=== 주 검정 Holm 보정 (단측 p, α = %.3f, 4개: H2, H3a, H3b, H4) ===" % ALPHA)
    ps = {"H2": h2, "H3a": p_h3.get("H3a"), "H3b": p_h3.get("H3b"), "H4": h4}
    avail = {k: v for k, v in ps.items() if v is not None}
    m = 4
    order = sorted(avail, key=lambda k: avail[k])
    holm_dec, stop = {}, False
    for rank, k in enumerate(order):
        thr = ALPHA / (m - rank)
        if not stop and avail[k] <= thr:
            holm_dec[k] = "지지(Holm 통과)"
        else:
            stop = True
            holm_dec[k] = "지지 못함"
        P("  %-4s p=%.4f 기준 %.4f → %s" % (k, avail[k], thr, holm_dec[k]))
    for k in ps:
        if ps[k] is None:
            P("  %-4s 데이터 없음(검정 4개 기준은 유지)" % k)
    if len(avail) < 4:
        P("  주의: 4개 검정이 모두 있지 않으면 최종 판정을 내리지 않는다.")
    for row in judge:
        if row[0] in holm_dec:
            row[6] = holm_dec[row[0]]

    with open(a.out + "_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    with open(a.out + "_judgement.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hypothesis", "metric", "estimate", "ci95", "one_sided_p", "unadjusted_decision", "holm_decision", "note"])
        w.writerows(judge)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
