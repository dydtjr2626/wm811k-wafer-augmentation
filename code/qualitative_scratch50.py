"""E3 정성 점검(design_v2.md 4절): 고정 시드 777로 Scratch 50장을 뽑아 원본과 32x32(최근접)를 나란히 그린다. 판정 없음.

실행: python -I code/qualitative_scratch50.py data_interim/wm811k_labeled.npz data_interim/wm811k_32x32.npz results/v2
출력: <폴더>/E3_qual_scratch50_{1,2}.png, E3_qual_scratch50_list.csv
"""
import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scratch_common import load_orig, resize_nearest  # noqa: E402


def main(labeled, small, outdir):
    S = np.load(small, allow_pickle=False)
    y, row_index = S["y"], S["row_index"]
    scratch = row_index[y == "Scratch"]
    pick = np.random.default_rng(777).choice(scratch, size=50, replace=False)
    get, _, _ = load_orig(labeled)
    cmap = ListedColormap(["black", "lightgray", "red"])
    info = []
    for part in range(2):
        fig, ax = plt.subplots(5, 10, figsize=(20, 11))
        for a in ax.flat:
            a.axis("off")
        for k in range(25):
            no = part * 25 + k + 1
            r = pick[no - 1]
            m = get(r)
            s = resize_nearest(m, 32)
            row, col = divmod(k, 5)
            for j, (img, title) in enumerate(((m, "#%d orig %dx%d" % (no, *m.shape)), (s, "#%d 32x32" % no))):
                a = ax[row, col * 2 + j]
                a.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
                a.set_title(title, fontsize=9)
            info.append([no, int(r), m.shape[0], m.shape[1], int((m == 2).sum()), int((s == 2).sum())])
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "E3_qual_scratch50_%d.png" % (part + 1)), dpi=100)
        plt.close(fig)
    with open(os.path.join(outdir, "E3_qual_scratch50_list.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "row_index", "height", "width", "fail_orig", "fail_32"])
        w.writerows(info)
    h = np.array([i[2] for i in info])
    wd = np.array([i[3] for i in info])
    print("50장: 높이 또는 너비 32 미만 %d장, 32 이상(축소) %d장" % (int(((h < 32) | (wd < 32)).sum()), int(((h >= 32) & (wd >= 32)).sum())))
    print("저장 완료")


if __name__ == "__main__":
    main(*sys.argv[1:4])
