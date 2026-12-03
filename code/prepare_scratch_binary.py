"""E3 데이터 생성(design_v2.md 4절): Scratch 1,193장 전체 + 1차 표본의 none에서 고정 시드 777로 추출한 1,193장(2클래스).
격자 크기와 변환 방식별로 npz를 만든다.

실행: python -I code/prepare_scratch_binary.py data_interim/wm811k_labeled.npz data_interim/wm811k_32x32.npz data_interim 32:nearest 48:nearest 64:nearest 128:nearest 32:max
출력: <출력 폴더>/e3_scratch_<격자>_<방식>.npz  (X uint8 [N,S,S], y 'none'/'Scratch', row_index, lot)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scratch_common import RESIZERS, load_orig  # noqa: E402

NONE_SEED = 777


def pick_rows(small_npz):
    S = np.load(small_npz, allow_pickle=False)
    y, row_index, lot = S["y"], S["row_index"], S["lot"]
    scratch = np.flatnonzero(y == "Scratch")
    none_all = np.flatnonzero(y == "none")
    none = np.sort(np.random.default_rng(NONE_SEED).choice(none_all, size=len(scratch), replace=False))
    keep = np.sort(np.concatenate([scratch, none]))
    return row_index[keep], y[keep], lot[keep]


def main(labeled, small, outdir, specs):
    get, failure, _ = load_orig(labeled)
    rows, ylab, lots = pick_rows(small)
    print("Scratch", int((ylab == "Scratch").sum()), "none", int((ylab == "none").sum()), "합계", len(rows))
    os.makedirs(outdir, exist_ok=True)
    for spec in specs:
        size_s, method = spec.split(":")
        size = int(size_s)
        fn = RESIZERS[method]
        X = np.empty((len(rows), size, size), dtype=np.uint8)
        for k, r in enumerate(rows):
            X[k] = fn(get(r), size)
        path = os.path.join(outdir, "e3_scratch_%d_%s.npz" % (size, method))
        np.savez_compressed(path, X=X, y=ylab, row_index=rows, lot=lots)
        print("저장", path, "값 범위", int(X.min()), "~", int(X.max()), "크기 %.1f MB" % (os.path.getsize(path) / 1e6))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
