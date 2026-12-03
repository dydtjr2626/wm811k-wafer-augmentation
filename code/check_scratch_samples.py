"""Scratch 라벨 점검: Scratch(와 비교용 Loc) 맵을 원본 해상도와 32x32로 나란히 그린다.
불량 칩 수가 32x32 변환 뒤에 얼마나 남는지도 센다.
실행: python -I code/check_scratch_samples.py data_interim/wm811k_labeled.npz data_interim/wm811k_32x32.npz results/scratch_samples.png results/scratch_check.txt
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main(labeled, small, out_png, out_txt):
    L = np.load(labeled, allow_pickle=False)
    row_index, shapes, flat = L["row_index"], L["shapes"], L["flat"]  # 한 번만 읽는다
    S = np.load(small, allow_pickle=False)
    X, y, srow = S["X"], S["y"], S["row_index"]
    pos = {int(r): i for i, r in enumerate(row_index)}
    off = np.concatenate([[0], np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])])

    def orig(r):
        i = pos[int(r)]
        h, w = shapes[i]
        return flat[off[i]: off[i + 1]].reshape(int(h), int(w))

    cm = ListedColormap(["#ffffff", "#d9e4f2", "#c0392b"])
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(4, 12, figsize=(18, 6.8))
    for ax in axes.ravel():
        ax.axis("off")
    r0 = 0
    for cls, n in (("Scratch", 12), ("Loc", 6)):
        pick = rng.choice(np.flatnonzero(y == cls), size=n, replace=False)
        for j, k in enumerate(pick):
            m = orig(srow[k])
            axes[r0, j].imshow(m, cmap=cm, vmin=0, vmax=2, interpolation="nearest")
            axes[r0, j].set_title("%s %dx%d" % (cls, m.shape[0], m.shape[1]), fontsize=7)
            axes[r0 + 1, j].imshow(X[k], cmap=cm, vmin=0, vmax=2, interpolation="nearest")
            axes[r0 + 1, j].set_title("32x32", fontsize=7)
        r0 += 2
    fig.suptitle("Row1: Scratch original | Row2: same at 32x32 | Row3: Loc original | Row4: Loc at 32x32  (white=background, light blue=normal die, red=defect die)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=110)

    lines = []
    for cls in ("Scratch", "Loc", "Edge-Loc", "none"):
        idx = np.flatnonzero(y == cls)[:400]
        od = np.array([(orig(srow[k]) == 2).sum() for k in idx])
        tot = np.array([(orig(srow[k]) > 0).sum() for k in idx])
        sd = np.array([(X[k] == 2).sum() for k in idx])
        lines.append("%-9s (앞 %d장) 원본 불량 칩 수 중앙 %.0f, 전체 칩 중앙 %.0f, 불량 비율 중앙 %.1f%% | 32x32 불량 칸 수 중앙 %.0f | 불량 칸이 0개인 맵 %.1f%%" % (
            cls, len(idx), np.median(od), np.median(tot), 100 * np.median(od / tot), np.median(sd), 100 * np.mean(sd == 0)))
    open(out_txt, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:5])
