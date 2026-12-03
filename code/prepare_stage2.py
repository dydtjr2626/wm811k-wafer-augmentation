"""2단계 전처리: 결함 8개 클래스 전체 + none 일부를 32x32로 줄여 저장한다.

- 리사이즈: 최근접 이웃(값 0/1/2를 그대로 유지, 보간 없음)
- none 추출: 결함 전체 장수와 같은 수를 고정 시드(12345)로 무작위 추출
실행: python -I prepare_stage2.py <wm811k_labeled.npz> <출력 npz>
"""
import sys

import numpy as np

SIZE = 32
NONE_SEED = 12345


def resize_nn(m, size=SIZE):
    h, w = m.shape
    ri = np.minimum((np.arange(size) + 0.5) * h / size, h - 1).astype(int)
    ci = np.minimum((np.arange(size) + 0.5) * w / size, w - 1).astype(int)
    return m[np.ix_(ri, ci)]


def main(src, dst, size=SIZE):
    d = np.load(src, allow_pickle=False)
    fail = d["failure"]
    shapes = d["shapes"]
    flat = d["flat"]
    offsets = np.concatenate([[0], np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])])
    is_defect = fail != "none"
    n_def = int(is_defect.sum())
    rng = np.random.default_rng(NONE_SEED)
    none_idx = np.flatnonzero(~is_defect)
    none_pick = np.sort(rng.choice(none_idx, size=n_def, replace=False))
    keep = np.sort(np.concatenate([np.flatnonzero(is_defect), none_pick]))
    print("결함:", n_def, "none 추출:", len(none_pick), "합계:", len(keep))

    X = np.empty((len(keep), size, size), dtype=np.uint8)
    for j, i in enumerate(keep):
        h, w = shapes[i]
        m = flat[offsets[i]: offsets[i + 1]].reshape(h, w)
        X[j] = resize_nn(m, size)
    print("값 범위:", int(X.min()), "~", int(X.max()))
    np.savez_compressed(
        dst,
        X=X,
        y=fail[keep],
        lot=d["lot"][keep],
        row_index=d["row_index"][keep],
    )
    labels, counts = np.unique(fail[keep], return_counts=True)
    for k, v in zip(labels, counts):
        print(f"  {k}: {v}")
    print("저장:", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else SIZE)
