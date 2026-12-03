"""E3(design_v2.md 4절) 2클래스(none vs Scratch) 학습·평가. 증강 없음, 1차와 같은 CNN(출력 2개), Adam 1e-3, 배치 128, 40 epoch.

시드마다 층화 70/15/15 분할(random_state=시드), 마지막 epoch 모델을 테스트에서 한 번만 평가한다.
결과는 (시드) 단위로 한 번에 기록하고 이미 끝난 시드는 건너뛴다. 병렬 프로세스는 서로 다른 --out을 쓴다.
실행: python -I code/train_scratch.py --data data_interim/e3_scratch_32_nearest.npz --tag nearest32 --seeds 0 1 2 --out results/v2/E3_nearest32.csv
"""
import argparse
import collections
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval import SmallCNN  # noqa: E402

CLS = ["none", "Scratch"]


def load_done(path, per_unit):
    done = collections.Counter()
    if not os.path.exists(path):
        return done
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[(int(row["seed"]), row["condition"])] += 1
    bad = {k: v for k, v in done.items() if v != per_unit}
    if bad:
        raise SystemExit(f"{path}: 중복 또는 불완전한 단위가 있다 {bad}")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True, help="결과 파일의 condition 열에 쓸 이름(예: nearest32)")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    d = np.load(a.data, allow_pickle=False)
    X = d["X"]
    y = np.array([CLS.index(s) for s in d["y"]], dtype=np.int64)
    cm_path = os.path.splitext(a.out)[0] + "_confusion.csv"
    done, done_cm = load_done(a.out, 2), load_done(cm_path, 4)
    if set(done) != set(done_cm):
        raise SystemExit("본 파일과 혼동행렬 파일의 완료 단위가 다르다")
    new_file, cm_new = not os.path.exists(a.out), not os.path.exists(cm_path)
    logf = open(os.path.splitext(a.out)[0] + "_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    with open(a.out, "a", newline="", encoding="utf-8") as f, open(cm_path, "a", newline="", encoding="utf-8") as fc:
        w, wc = csv.writer(f), csv.writer(fc)
        if new_file:
            w.writerow(["seed", "condition", "class", "n_train", "n_test", "precision", "recall", "f1", "train_seconds", "epochs", "input_size"])
        if cm_new:
            wc.writerow(["seed", "condition", "true_class", "pred_class", "count"])
        for seed in a.seeds:
            if (seed, a.tag) in done:
                log(f"skip (이미 완료) seed={seed} tag={a.tag}")
                continue
            idx = np.arange(len(y))
            tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
            va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
            torch.manual_seed(seed)
            model = SmallCNN(n_classes=2)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.CrossEntropyLoss()
            gen = torch.Generator().manual_seed(seed)
            Xt = torch.from_numpy(X[tr]).float().div(2).unsqueeze(1)
            yt = torch.from_numpy(y[tr]).long()
            t0 = time.time()
            for ep in range(a.epochs):
                model.train()
                perm = torch.randperm(len(tr), generator=gen)
                total = 0.0
                for s in range(0, len(tr), a.batch):
                    idb = perm[s: s + a.batch]
                    opt.zero_grad()
                    loss = loss_fn(model(Xt[idb]), yt[idb])
                    loss.backward()
                    opt.step()
                    total += loss.item() * len(idb)
                log(f"seed={seed} tag={a.tag} epoch={ep + 1}/{a.epochs} train_loss={total / len(tr):.4f} elapsed={time.time() - t0:.0f}s")
            secs = time.time() - t0
            model.eval()
            with torch.no_grad():
                pred = model(torch.from_numpy(X[te]).float().div(2).unsqueeze(1)).argmax(1).numpy()
            p, r, f1, _ = precision_recall_fscore_support(y[te], pred, labels=[0, 1], zero_division=0)
            ntr, nte = np.bincount(y[tr], minlength=2), np.bincount(y[te], minlength=2)
            cm = confusion_matrix(y[te], pred, labels=[0, 1])
            wc.writerows([[seed, a.tag, CLS[i], CLS[j], int(cm[i, j])] for i in range(2) for j in range(2)])
            fc.flush()
            w.writerows([[seed, a.tag, CLS[c], int(ntr[c]), int(nte[c]), round(float(p[c]), 6), round(float(r[c]), 6), round(float(f1[c]), 6), round(secs, 1), a.epochs, X.shape[1]] for c in range(2)])
            f.flush()
    logf.close()


if __name__ == "__main__":
    main()
