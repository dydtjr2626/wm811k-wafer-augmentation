"""2차 연구 원자료 검증(실험별): 행 수, 시드·조건 빠짐, 중복, 분할 일치, 혼동행렬 합계.
결과 값(F1 등)은 해석하지 않고 구조만 점검한다. 실패가 있으면 종료 코드 1.
실행: python -I code/validate_v2.py E2|E1|E3a|E3b|E3c [--v1 results/results_raw.csv --dir results/v2]
"""
import argparse
import csv
import collections
import os
import sys

C9 = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
fails = []


def check(ok, msg):
    print(("  [통과] " if ok else "  [실패] ") + msg)
    if not ok:
        fails.append(msg)


def rows_of(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cm_ok(path, rows, key_of):
    """혼동행렬: 단위별 81행(또는 4행), 실제 클래스별 합계 = 본 파일의 n_test."""
    cm = rows_of(path)
    tot = collections.defaultdict(int)
    for r in cm:
        tot[(key_of(r), r["true_class"])] += int(r["count"])
    bad = 0
    for r in rows:
        if tot[(key_of(r), r["class"])] != int(r["n_test"]):
            bad += 1
    return bad == 0, len(cm)


def v1_maps(v1):
    base = {(int(r["seed"]), r["class"]): (int(r["n_train"]), int(r["n_test"])) for r in rows_of(v1) if r["condition"] == "baseline"}
    return base


def check_e2(a):
    v1 = v1_maps(a.v1)
    for cond in ("rot", "flip"):
        p = os.path.join(a.dir, "E2_%s.csv" % cond)
        print("E2 %s (%s)" % (cond, p))
        if not os.path.exists(p):
            check(False, "파일 없음"); continue
        rows = rows_of(p)
        check(len(rows) == 90, "행 수 90 (실제 %d)" % len(rows))
        check({r["condition"] for r in rows} == {cond}, "조건 이름 = %s" % cond)
        check({int(r["seed"]) for r in rows} == set(range(10)), "시드 0~9 모두 있음")
        check(len({(r["seed"], r["class"]) for r in rows}) == len(rows), "중복 행 없음")
        check(all((int(r["n_train"]), int(r["n_test"])) == v1[(int(r["seed"]), r["class"])] for r in rows), "1차와 학습·테스트 장수가 시드·클래스별로 모두 일치(같은 분할)")
        check({r["epochs"] for r in rows} == {"40"} and {r["input_size"] for r in rows} == {"32"}, "epoch 40, 입력 32")
        ok, n = cm_ok(os.path.splitext(p)[0] + "_confusion.csv", rows, lambda r: r["seed"])
        check(ok and n == 810, "혼동행렬 810행, 클래스별 합계 = n_test")


def check_e1(a):
    p = os.path.join(a.dir, "E1_main.csv")
    print("E1 (%s)" % p)
    if not os.path.exists(p):
        check(False, "파일 없음"); return
    rows = rows_of(p)
    v1 = v1_maps(a.v1)
    check(len(rows) == 20 * 5 * 2 * 9, "행 수 1,800 (실제 %d)" % len(rows))
    check({int(r["seed"]) for r in rows} == set(range(20)), "시드 0~19 모두 있음")
    check({int(r["subsample"]) for r in rows} == {25, 50, 100, 200, 350}, "수준 5개 모두 있음")
    check({r["condition"] for r in rows} == {"baseline", "aug"}, "조건 baseline/aug")
    units = collections.Counter((r["seed"], r["condition"], r["subsample"]) for r in rows)
    check(len(units) == 200 and set(units.values()) == {9}, "단위 200개, 각 9행(중복·불완전 없음)")
    ntr = {(r["seed"], r["subsample"], r["condition"], r["class"]): int(r["n_train"]) for r in rows}
    ok_pair = all(ntr[(s, L, "baseline", c)] == ntr[(s, L, "aug", c)] for (s, L, cd, c) in ntr if cd == "baseline")
    check(ok_pair, "같은 시드·수준에서 기준과 증강의 학습 장수가 같음(같은 줄이기 표본)")
    ok_rule, ok_none = True, True
    for (s, L, cd, c), n in ntr.items():
        if c == "none":
            tot = sum(ntr[(s, L, cd, k)] for k in C9[1:])
            ok_none &= (n == tot)
        else:
            ok_rule &= (n <= int(L))
            avail = v1.get((int(s), c))
            if avail is not None:
                ok_rule &= (n == min(int(L), avail[0]))     # 시드 0~9는 1차 학습 장수와 대조
    check(ok_rule, "불량 클래스 학습 장수 = min(수준, 가용) (시드 0~9는 1차 학습 장수와 대조)")
    check(ok_none, "none 학습 장수 = 불량 장수의 합")
    t10 = all(int(r["n_test"]) == v1[(int(r["seed"]), r["class"])][1] for r in rows if int(r["seed"]) < 10)
    check(t10, "시드 0~9의 테스트 장수가 1차와 같음(같은 테스트 세트)")
    ok, n = cm_ok(os.path.splitext(p)[0] + "_confusion.csv", rows, lambda r: (r["seed"], r["condition"], r["subsample"]))
    check(ok and n == 200 * 81, "혼동행렬 16,200행, 단위별 클래스 합계 = n_test")


def check_binary(a):
    for tag in ("nearest32", "nearest128", "nearest48", "nearest64", "max32"):
        p = os.path.join(a.dir, "E3_%s.csv" % tag)
        print("E3 %s (%s)" % (tag, p))
        if not os.path.exists(p):
            check(False, "파일 없음"); continue
        rows = rows_of(p)
        check(len(rows) == 20, "행 수 20 (실제 %d)" % len(rows))
        check({int(r["seed"]) for r in rows} == set(range(10)), "시드 0~9 모두 있음")
        check({r["condition"] for r in rows} == {tag}, "조건 이름 = %s" % tag)
        check({(int(r["n_train"]), int(r["n_test"])) for r in rows} == {(835, 179)}, "클래스별 학습 835, 테스트 179")
        size = {"nearest32": "32", "nearest128": "128", "nearest48": "48", "nearest64": "64", "max32": "32"}[tag]
        check({r["input_size"] for r in rows} == {size} and {r["epochs"] for r in rows} == {"40"}, "입력 %s, epoch 40" % size)
        ok, n = cm_ok(os.path.splitext(p)[0] + "_confusion.csv", rows, lambda r: r["seed"])
        check(ok and n == 40, "혼동행렬 40행, 합계 = n_test")


def check_9class(a, fname, seeds, size, label):
    p = os.path.join(a.dir, fname)
    print("%s (%s)" % (label, p))
    if not os.path.exists(p):
        check(False, "파일 없음"); return
    rows = rows_of(p)
    v1 = v1_maps(a.v1)
    check(len(rows) == len(seeds) * 9, "행 수 %d (실제 %d)" % (len(seeds) * 9, len(rows)))
    check({int(r["seed"]) for r in rows} == set(seeds), "시드 %s 모두 있음" % sorted(seeds))
    check({r["condition"] for r in rows} == {"baseline"}, "조건 baseline")
    check(all((int(r["n_train"]), int(r["n_test"])) == v1[(int(r["seed"]), r["class"])] for r in rows), "1차와 학습·테스트 장수 일치(같은 분할)")
    check({r["input_size"] for r in rows} == {size} and {r["epochs"] for r in rows} == {"40"}, "입력 %s, epoch 40" % size)
    ok, n = cm_ok(os.path.splitext(p)[0] + "_confusion.csv", rows, lambda r: r["seed"])
    check(ok and n == len(seeds) * 81, "혼동행렬 %d행, 합계 = n_test" % (len(seeds) * 81))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["E2", "E1", "E3a", "E3b", "E3c"])
    ap.add_argument("--v1", default="results/results_raw.csv")
    ap.add_argument("--dir", default="results/v2")
    a = ap.parse_args()
    {"E2": check_e2, "E1": check_e1, "E3a": check_binary,
     "E3b": lambda a: check_9class(a, "E3_4b_weighted.csv", set(range(10)), "32", "E3-④(b) 9클래스 32x32 Scratch 가중"),
     "E3c": lambda a: check_9class(a, "E3_4a_64.csv", set(range(5)), "64", "E3-④(a) 9클래스 64x64 기준")}[a.stage](a)
    if a.stage == "E3a":
        p = os.path.join(a.dir, "E3_retention.csv")
        print("E3-① 보존 비율 (%s)" % p)
        check(os.path.exists(p) and len(rows_of(p)) == 6, "6행(격자 3 x 방식 2)")
    print("검증 결과:", "모두 통과" if not fails else "실패 %d건" % len(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
