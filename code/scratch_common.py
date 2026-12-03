"""E3(Scratch 진단 사다리) 공통 함수: 원본 크기 맵 읽기와 두 가지 격자 변환.

- nearest: 1차와 같은 최근접 이웃(값 0/1/2 유지, 보간 없음). 목표가 맵보다 크면 칸이 반복(확대)된다.
- max: 불량 우선 변환. 출력 칸 하나가 덮는 원본 블록 안에 불량(2)이 하나라도 있으면 불량, 없고 정상(1)이 있으면 정상, 아니면 배경(0).
  목표가 맵보다 크면 출력 칸 하나가 원본 칸 1~2개와 겹치고(경계에 걸치는 경우), 겹치는 칸 중 불량이 있으면 불량이다.
  따라서 확대에서도 max는 최근접과 칸별로 같거나 불량 쪽으로 더 크다(max >= nearest). 원본 칸 경계와 정확히 맞는 확대에서만 둘이 같다.
"""
import numpy as np


def load_orig(labeled_npz):
    """원본 크기 맵을 행 번호(row_index)로 꺼내는 함수와 필요한 배열을 돌려준다. 배열은 한 번만 읽는다."""
    L = np.load(labeled_npz, allow_pickle=False)
    row_index, shapes, flat, failure = L["row_index"], L["shapes"], L["flat"], L["failure"]
    pos = {int(r): i for i, r in enumerate(row_index)}
    off = np.concatenate([[0], np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])])

    def get(r):
        i = pos[int(r)]
        h, w = shapes[i]
        return flat[off[i]: off[i + 1]].reshape(int(h), int(w))

    return get, failure, row_index


def nearest_index(n, size):
    """1차(prepare_stage2.resize_nn)와 같은 최근접 표본 위치."""
    return np.minimum((np.arange(size) + 0.5) * n / size, n - 1).astype(int)


def block_bounds(n, size):
    """출력 칸 i가 덮는 원본 구간 [start, end). 모든 원본 칸이 어떤 구간에 속하고, 구간은 비어 있지 않다."""
    start = np.floor(np.arange(size) * n / size).astype(int)
    end = np.ceil((np.arange(size) + 1) * n / size).astype(int)
    end = np.maximum(end, start + 1)
    end = np.minimum(end, n)
    start = np.minimum(start, end - 1)
    return start, end


def resize_nearest(m, size):
    h, w = m.shape
    return m[np.ix_(nearest_index(h, size), nearest_index(w, size))]


def resize_max(m, size):
    h, w = m.shape
    r0, r1 = block_bounds(h, size)
    c0, c1 = block_bounds(w, size)
    rows = np.stack([m[a:b].max(axis=0) for a, b in zip(r0, r1)])          # (size, w)
    return np.stack([rows[:, a:b].max(axis=1) for a, b in zip(c0, c1)], axis=1)  # (size, size)


RESIZERS = {"nearest": resize_nearest, "max": resize_max}
