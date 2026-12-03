"""E1b 갱신 횟수 결정용 실행(design_e1b_draft.md 3절). 기준(증강 없음) 조건의 학습 손실만 계산한다.
테스트 세트 평가, F1, 증강 조건은 계산하지 않는다.

실행: python -I code/calibrate_updates_e1b.py data_interim/wm811k_32x32.npz results/v2/e1b_calibration_loss.csv
"""
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval import CLASSES, SmallCNN, subsample_train  # noqa: E402

SEED, MAXU, EVERY, WINDOW, MINU, THR = 100, 11200, 200, 800, 1600, 0.05
LEVELS = [25, 50, 100, 200, 350]


def main(data, out):
    torch.set_num_threads(16)
    d = np.load(data, allow_pickle=False)
    X, ys = d["X"], d["y"]
    y = np.array([CLASSES.index(s) for s in ys]) if ys.dtype.kind in "US" else ys
    idx = np.arange(len(y))
    tr, _ = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    f = open(out, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["level", "n_train", "updates", "train_loss"])
    chosen = {}
    for L in LEVELS:
        use = subsample_train(tr, y, L, SEED)
        Xt = torch.from_numpy(X[use]).float().div(2).unsqueeze(1)
        yt = torch.from_numpy(y[use]).long()
        torch.manual_seed(SEED)
        model = SmallCNN()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(SEED)
        perm, pos, hist, t0 = torch.randperm(len(use), generator=gen), 0, {}, time.time()
        for u in range(1, MAXU + 1):
            if pos >= len(use):
                perm, pos = torch.randperm(len(use), generator=gen), 0
            b = perm[pos: pos + 128]
            pos += 128
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
            if u % EVERY == 0:
                with torch.no_grad():
                    tot = sum(loss_fn(model(Xt[s: s + 1024]), yt[s: s + 1024]).item() * len(yt[s: s + 1024])
                              for s in range(0, len(use), 1024))
                hist[u] = tot / len(use)
                w.writerow([L, len(use), u, round(hist[u], 5)])
                f.flush()
        ul = next((u for u in sorted(hist) if u >= MINU and hist[u - WINDOW] - hist[u] < THR), None)
        chosen[L] = ul
        print("level %d: U_L = %s, 손실 %.3f(1600) -> %.3f(%d), %.0f초" % (
            L, ul if ul else "없음(11200)", hist[1600], hist[MAXU], MAXU, time.time() - t0), flush=True)
    print("U =", max(v if v else MAXU for v in chosen.values()))
    f.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
