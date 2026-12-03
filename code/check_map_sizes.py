"""사용 표본의 원본 맵 크기 점검: 32x32가 축소인지 확대인지, 맵 크기만으로 클래스를 얼마나 맞출 수 있는지.
실행: python -I code/check_map_sizes.py data_interim/wm811k_labeled.npz data_interim/wm811k_32x32.npz results/map_size_check.txt
"""
import collections
import sys

import numpy as np


def main(labeled, small, out):
    L = np.load(labeled, allow_pickle=False)
    S = np.load(small, allow_pickle=False)
    pos = {int(r): i for i, r in enumerate(L["row_index"])}
    shapes = L["shapes"]
    sh = np.array([shapes[pos[int(r)]] for r in S["row_index"]])
    y = S["y"]
    small_mask = sh.min(1) < 32
    lines = []
    P = lines.append
    P("사용 표본 %d장. 원본 맵 높이 %d~%d, 너비 %d~%d" % (len(y), sh[:, 0].min(), sh[:, 0].max(), sh[:, 1].min(), sh[:, 1].max()))
    P("높이 또는 너비가 32 미만(32x32 변환이 축소가 아니라 확대): %.1f%%" % (100 * small_mask.mean()))
    for c in sorted(set(y)):
        m = y == c
        med = np.median(sh[m], axis=0).astype(int)
        P("  %-10s 32 미만 비율 %5.1f%%  중앙 크기 %d x %d  (n=%d)" % (c, 100 * small_mask[m].mean(), med[0], med[1], int(m.sum())))
    keys = [tuple(r) for r in sh]
    by = collections.defaultdict(collections.Counter)
    for k, c in zip(keys, y):
        by[k][c] += 1
    acc = sum(max(v.values()) for v in by.values()) / len(y)
    P("맵 크기(높이, 너비)만으로 클래스를 맞춘 정확도(같은 데이터로 센 재대입 상한): %.1f%%" % (100 * acc))
    P("  (서로 다른 크기 %d개, 정상(none) 50%%가 기준, 9클래스 무작위 11.1%%)" % len(by))
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:4])
