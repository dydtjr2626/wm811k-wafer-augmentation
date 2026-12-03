"""1단계 전처리: LSWMD.pkl을 안전하게 읽어, 라벨이 있는 웨이퍼 맵만 npz로 변환하고 클래스별 장수를 센다.

실행: python -I prepare_stage1.py <LSWMD.pkl 경로> <출력 폴더>
(데이터를 읽는 스크립트이므로 -I 옵션으로 실행한다.)
"""
import csv
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safe_load import load_raw  # noqa: E402


def column_names(shell):
    return [str(x) for x in shell.state["data"]]


def main(pkl_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    obj = load_raw(pkl_path)
    axes, vals, items, _ = obj.state["_data"].state
    all_cols = column_names(axes[0])
    cols = {}
    for block, it in zip(vals, items):
        for name, row in zip(column_names(it), block):
            cols[name] = row
    print("열 이름:", all_cols)
    n_total = len(cols["waferMap"])
    print("전체 웨이퍼 맵 수:", n_total)

    def first_str(a):
        a = np.asarray(a)
        return str(a.ravel()[0]) if a.size else ""

    fail = np.array([first_str(a) for a in cols["failureType"]])
    split = np.array([first_str(a) for a in cols["trianTestLabel"]])
    labeled = fail != ""
    print("라벨 있는 장수:", int(labeled.sum()))
    print("클래스별 장수(라벨 있는 것):")
    cnt = Counter(fail[labeled].tolist())
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")

    idx = np.flatnonzero(labeled)
    maps = [np.asarray(cols["waferMap"][i], dtype=np.uint8) for i in idx]
    shapes = np.array([m.shape for m in maps], dtype=np.int32)
    flat = np.concatenate([m.ravel() for m in maps])
    np.savez_compressed(
        os.path.join(out_dir, "wm811k_labeled.npz"),
        row_index=idx.astype(np.int64),
        shapes=shapes,
        flat=flat,
        failure=fail[idx],
        split_label=split[idx],
        lot=np.array([str(cols["lotName"][i]) for i in idx]),
        wafer_index=np.asarray(cols["waferIndex"], dtype=np.float64)[idx],
        die_size=np.asarray(cols["dieSize"], dtype=np.float64)[idx],
    )
    with open(os.path.join(out_dir, "class_counts_labeled.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["failure_type", "count_labeled"])
        for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
            w.writerow([k, v])
    print("저장 완료:", out_dir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
