"""사용 표본 51,038장의 중복(원본 웨이퍼 맵이 완전히 같은 것) 점검.
- 비교 단위: 원본 해상도 맵의 (높이, 너비, 바이트) 해시. 32x32로 줄이기 전 값이다.
- 시드 0~9의 실제 분할(랜덤 분할, 랏 단위 분할)에서 테스트 맵 중 학습 세트에 같은 맵이 있는 비율을 센다.
실행: python -I code/check_duplicates.py data_interim/wm811k_labeled.npz data_interim/wm811k_32x32.npz results/duplicate_check.txt
"""
import collections
import hashlib
import sys

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def main(labeled, small, out):
    L = np.load(labeled, allow_pickle=False)
    S = np.load(small, allow_pickle=False)
    pos = {int(r): i for i, r in enumerate(L["row_index"])}
    shapes, flat = L["shapes"], L["flat"]
    off = np.concatenate([[0], np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])])
    y, lot = S["y"], S["lot"]
    hs = []
    for r in S["row_index"]:
        i = pos[int(r)]
        h, w = int(shapes[i][0]), int(shapes[i][1])
        hs.append(hashlib.sha1(("%d,%d," % (h, w)).encode() + flat[off[i]:off[i + 1]].tobytes()).hexdigest())
    hs = np.array(hs)
    n = len(hs)
    lines = []
    P = lines.append

    groups = collections.defaultdict(list)
    for i, h in enumerate(hs):
        groups[h].append(i)
    dup_groups = {h: g for h, g in groups.items() if len(g) > 1}
    rows_in_dup = sum(len(g) for g in dup_groups.values())
    cross_lot = sum(1 for g in dup_groups.values() if len({lot[i] for i in g}) > 1)
    conflict = sum(1 for g in dup_groups.values() if len({y[i] for i in g}) > 1)
    P("사용 표본 %d장, 서로 다른 맵 %d개" % (n, len(groups)))
    P("같은 맵이 2장 이상인 묶음 %d개, 거기 속한 장수 %d장 (%.2f%%)" % (len(dup_groups), rows_in_dup, 100 * rows_in_dup / n))
    P("  그중 서로 다른 랏에 걸친 묶음 %d개, 라벨이 서로 다른 묶음 %d개" % (cross_lot, conflict))
    P("클래스별 중복 묶음에 속한 장수:")
    cnt = collections.Counter(y[i] for g in dup_groups.values() for i in g)
    tot = collections.Counter(y)
    for c in sorted(tot, key=lambda k: -tot[k]):
        P("  %-10s %6d / %6d (%.2f%%)" % (c, cnt.get(c, 0), tot[c], 100 * cnt.get(c, 0) / tot[c]))

    idx = np.arange(n)
    P("")
    P("시드별: 테스트 맵 중 학습 세트에 같은 맵이 있는 비율 (랜덤 분할 / 랏 분할)")
    rr, ll = [], []
    for s in range(10):
        tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=s)
        va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=s)
        a = np.isin(hs[te], hs[tr]).mean()
        rest2, te2 = next(StratifiedGroupKFold(7, shuffle=True, random_state=s).split(idx, y, lot))
        r2, v2 = next(StratifiedGroupKFold(6, shuffle=True, random_state=s).split(rest2, y[rest2], lot[rest2]))
        tr2 = rest2[r2]
        b = np.isin(hs[te2], hs[tr2]).mean()
        rr.append(a)
        ll.append(b)
        P("  seed %d: %.2f%% / %.2f%%" % (s, 100 * a, 100 * b))
    P("평균: 랜덤 분할 %.2f%%, 랏 분할 %.2f%%" % (100 * np.mean(rr), 100 * np.mean(ll)))
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:4])
