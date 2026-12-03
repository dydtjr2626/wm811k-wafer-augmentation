"""E3-①(design_v2.md 4절): Scratch 맵에서 격자 변환 후 보존되는 불량 칩 비율(학습 없음, 서술).

보존 비율 = 원본 불량 칩 중 변환 후 불량 칸으로 표현되는 칩의 비율(상한 100%).
- nearest: 출력이 표본 추출한 원본 칸(행 집합 x 열 집합)에 있는 불량 칩만 표현된다.
- max: 모든 원본 칸이 어떤 출력 칸의 블록에 속하므로, 불량 칩은 항상 불량 칸으로 표현된다(변환 규칙상 100%).
  그래서 max는 보존 비율 외에 "불량 칸 수 / 원본 불량 칩 수"(여러 칩이 한 칸으로 합쳐지는 정도)를 함께 보고한다.
실행: python -I code/retention_scratch.py data_interim/wm811k_labeled.npz data_interim/wm811k_32x32.npz results/v2/E3_retention.csv
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scratch_common import RESIZERS, block_bounds, load_orig, nearest_index  # noqa: E402


def retained_fraction(m, size, method):
    ys, xs = np.nonzero(m == 2)
    if len(ys) == 0:
        return np.nan
    h, w = m.shape
    if method == "nearest":
        ri, ci = set(nearest_index(h, size).tolist()), set(nearest_index(w, size).tolist())
        return float(np.mean([(y in ri) and (x in ci) for y, x in zip(ys, xs)]))
    # max: 블록이 원본 전체를 덮는지 확인한 뒤, 불량 칩이 속한 블록의 칸이 불량인지 직접 확인
    r0, r1 = block_bounds(h, size)
    c0, c1 = block_bounds(w, size)
    assert r0[0] == 0 and r1[-1] == h and c0[0] == 0 and c1[-1] == w
    out = RESIZERS["max"](m, size)
    ok = 0
    for y, x in zip(ys, xs):
        i = int(np.flatnonzero((r0 <= y) & (y < r1))[0])
        j = int(np.flatnonzero((c0 <= x) & (x < c1))[0])
        ok += int(out[i, j] == 2)
    return ok / len(ys)


def main(labeled, small, out_csv):
    get, failure, _ = load_orig(labeled)
    S = np.load(small, allow_pickle=False)
    rows = S["row_index"][S["y"] == "Scratch"]
    maps = [get(r) for r in rows]
    n_def = np.array([(m == 2).sum() for m in maps])
    res = []
    for size in (32, 64, 128):
        for method in ("nearest", "max"):
            fn = RESIZERS[method]
            ret = np.array([retained_fraction(m, size, method) for m in maps])
            cells = np.array([(fn(m, size) == 2).sum() for m in maps]) / np.maximum(n_def, 1)
            q = lambda a: np.nanpercentile(a, [25, 50, 75])
            r25, r50, r75 = q(ret)
            c25, c50, c75 = q(cells)
            res.append([size, method, len(maps), round(r25, 4), round(r50, 4), round(r75, 4), round(c25, 4), round(c50, 4), round(c75, 4)])
            print("%3d %-7s 보존 비율 중앙 %.3f [Q1 %.3f, Q3 %.3f] | 불량 칸 수/원본 불량 칩 수 중앙 %.3f" % (size, method, r50, r25, r75, c50))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["grid", "method", "n_maps", "retention_q1", "retention_median", "retention_q3", "cells_per_chip_q1", "cells_per_chip_median", "cells_per_chip_q3"])
        w.writerows(res)
    print("저장", out_csv)


if __name__ == "__main__":
    main(*sys.argv[1:4])
