"""기준(증강 없음) vs 증강 소형 CNN 학습과 클래스별 평가.

1차 연구(design_v1.md)와 2차 연구(design_v2.md)에 모두 쓴다. 기본값은 1차 동작 그대로다:
- 입력 32x32, Adam lr 1e-3, 배치 128, epoch 고정, 가중 손실/오버샘플링 없음
  (1차 본 실험은 설계변경 1에 따라 --epochs 40으로 실행했다. 기본값 20은 예비 실행용이다.)
- 시드마다 층화 70/15/15 분할. 같은 시드의 기준·증강은 같은 분할과 같은 초기 가중치를 쓴다.
- 마지막 epoch의 모델로 테스트 세트를 한 번만 평가한다(검증 세트로 모델을 고르지 않음).

2차 연구용 옵션(기본값을 주면 1차와 같다):
- --aug-mode {d4,rot,flip}: "aug" 조건의 증강. d4 = 90도 회전 x 좌우 뒤집기 8종(1차), rot = 회전 4종만,
  flip = 좌우 뒤집기만. d4가 아니면 결과 파일의 condition 열에 d4 대신 모드 이름(rot, flip)을 쓴다.
- --subsample N [N ...]: E1. 학습 세트의 모든 불량 클래스를 min(N, 가용)개로 동시에 줄이고,
  none은 줄인 불량 장수의 합만큼 추출한다. 테스트 세트는 그대로다. 결과 파일에 subsample 열이 추가된다.
- 이어하기: (seed, condition, subsample) 단위로 결과를 한 번에 기록하고, 이미 끝난 단위는 건너뛴다.
  기록 전에 출력 파일의 중복·불완전 단위를 검사해 있으면 중단한다. 병렬 프로세스는 서로 다른 --out을 써야 한다.

실행 예: python -I train_eval.py --data wm811k_32x32.npz --seeds 0 --out results_prelim.csv
"""
import argparse
import collections
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
NC = len(CLASSES)


class SmallCNN(nn.Module):
    def __init__(self, n_classes=NC):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def augment_d4(xb, gen):
    """배치의 각 샘플에 8종(회전 0/90/180/270 x 뒤집기 유/무) 중 하나를 무작위로 적용."""
    t = torch.randint(0, 8, (xb.shape[0],), generator=gen)
    out = xb.clone()
    for k in range(4):
        for flip in (0, 1):
            sel = (t == (k * 2 + flip)).nonzero(as_tuple=True)[0]
            if len(sel) == 0:
                continue
            part = xb[sel]
            if flip:
                part = torch.flip(part, dims=[3])
            out[sel] = torch.rot90(part, k, dims=[2, 3])
    return out


def augment_rot(xb, gen):
    """회전 4종(0/90/180/270)만 균등 무작위, 뒤집기 없음."""
    t = torch.randint(0, 4, (xb.shape[0],), generator=gen)
    out = xb.clone()
    for k in range(4):
        sel = (t == k).nonzero(as_tuple=True)[0]
        if len(sel) == 0:
            continue
        out[sel] = torch.rot90(xb[sel], k, dims=[2, 3])
    return out


def augment_flip(xb, gen):
    """좌우 뒤집기를 50% 확률로, 회전 없음."""
    t = torch.randint(0, 2, (xb.shape[0],), generator=gen)
    out = xb.clone()
    sel = (t == 1).nonzero(as_tuple=True)[0]
    if len(sel) > 0:
        out[sel] = torch.flip(xb[sel], dims=[3])
    return out


AUGMENTERS = {"d4": augment_d4, "rot": augment_rot, "flip": augment_flip}


def subsample_train(tr, y, n, seed):
    """E1: 모든 불량 클래스를 min(n, 가용)개로 동시에 줄이고, none은 줄인 불량 장수의 합만큼 추출한다.
    추출 난수는 (시드, 클래스)로 정해져 조건(기준/증강)과 무관하다."""
    keep = []
    total_def = 0
    for c in range(1, NC):
        idx = tr[y[tr] == c]
        k = min(n, len(idx))
        keep.append(np.random.default_rng([seed, 1000 + c]).choice(idx, size=k, replace=False))
        total_def += k
    none_idx = tr[y[tr] == 0]
    keep.append(np.random.default_rng([seed, 999]).choice(none_idx, size=min(total_def, len(none_idx)), replace=False))
    return np.sort(np.concatenate(keep))


def run_one(X, y, split, seed, condition, epochs, batch, log, aug_fn=augment_d4, label=None, level=None, scratch_weight=False):
    tr, va, te = split
    label = label or condition
    torch.manual_seed(seed)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    if scratch_weight:
        # E3-④(b): Scratch 한 클래스에만 역빈도 가중(학습 세트 전체 장수 / 학습 세트 Scratch 장수), 나머지 클래스는 1
        sc = CLASSES.index("Scratch")
        cw = torch.ones(NC)
        cw[sc] = len(tr) / int((y[tr] == sc).sum())
        loss_fn = nn.CrossEntropyLoss(weight=cw)
    else:
        loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X[tr]).float().div(2).unsqueeze(1)
    yt = torch.from_numpy(y[tr]).long()
    t0 = time.time()
    tag = "" if level is None else f" level={level}"
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=gen)
        total = 0.0
        for s in range(0, len(tr), batch):
            idx = perm[s: s + batch]
            xb, yb = Xt[idx], yt[idx]
            if condition == "aug":
                xb = aug_fn(xb, gen)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        log(f"seed={seed} cond={label}{tag} epoch={ep + 1}/{epochs} train_loss={total / len(tr):.4f} elapsed={time.time() - t0:.0f}s")
    secs = time.time() - t0
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X[te]).float().div(2).unsqueeze(1)).argmax(1).numpy()
    p, r, f, _ = precision_recall_fscore_support(y[te], pred, labels=list(range(NC)), zero_division=0)
    n_train = np.bincount(y[tr], minlength=NC)
    n_test = np.bincount(y[te], minlength=NC)
    rows = []
    for c, name in enumerate(CLASSES):
        row = [seed, label, name, int(n_train[c]), int(n_test[c]), round(float(p[c]), 6), round(float(r[c]), 6), round(float(f[c]), 6), round(secs, 1), epochs, X.shape[1]]
        if level is not None:
            row.append(level)
        rows.append(row)
    cm = confusion_matrix(y[te], pred, labels=list(range(NC)))
    cm_rows = []
    for i, t in enumerate(CLASSES):
        for j, pn in enumerate(CLASSES):
            row = [seed, label, t, pn, int(cm[i, j])]
            if level is not None:
                row.append(level)
            cm_rows.append(row)
    return rows, cm_rows


def load_done(path, per_unit, has_level):
    """이미 기록된 단위 {(seed, condition, level): 행 수}. 단위당 행 수가 per_unit이 아니면(중복·불완전) 중단한다."""
    done = collections.Counter()
    if not os.path.exists(path):
        return done
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None:
            return done
        file_has_level = "subsample" in rd.fieldnames
        if file_has_level != has_level:
            raise SystemExit(f"{path}: subsample 열 유무가 이번 실행과 다르다(기존 {file_has_level}, 이번 {has_level})")
        for row in rd:
            done[(int(row["seed"]), row["condition"], int(row["subsample"]) if has_level else None)] += 1
    bad = {k: v for k, v in done.items() if v != per_unit}
    if bad:
        raise SystemExit(f"{path}: 중복 또는 불완전한 단위가 있다 {bad}. 확인 후 해당 행을 정리하고 다시 실행하라")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["baseline", "aug"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["random", "lot"], default="random",
                    help="random: 본 실험(층화 랜덤). lot: 탐색적 부록(랏 단위+층화)")
    ap.add_argument("--aug-mode", choices=sorted(AUGMENTERS), default="d4",
                    help="'aug' 조건의 증강: d4(1차, 8종) / rot(회전만) / flip(뒤집기만)")
    ap.add_argument("--subsample", type=int, nargs="+", default=None,
                    help="E1: 모든 불량 클래스를 N개로 동시에 줄임(여러 수준을 한 번에 줄 수 있음)")
    ap.add_argument("--scratch-weight", action="store_true",
                    help="E3-④(b): Scratch 한 클래스에만 역빈도 가중 손실(기본은 끔)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    d = np.load(a.data, allow_pickle=False)
    X = d["X"]
    y = np.array([CLASSES.index(s) for s in d["y"]], dtype=np.int64)
    lot = d["lot"]
    has_level = a.subsample is not None
    levels = a.subsample if has_level else [None]

    def label_of(cond):
        return cond if (cond != "aug" or a.aug_mode == "d4") else a.aug_mode

    cm_path = os.path.splitext(a.out)[0] + "_confusion.csv"
    done = load_done(a.out, NC, has_level)
    done_cm = load_done(cm_path, NC * NC, has_level)
    if set(done) != set(done_cm):
        raise SystemExit(f"{a.out}와 {cm_path}의 완료 단위가 다르다: {set(done) ^ set(done_cm)}")
    new_file = not os.path.exists(a.out)
    cm_new = not os.path.exists(cm_path)
    logf = open(os.path.splitext(a.out)[0] + "_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    with open(a.out, "a", newline="", encoding="utf-8") as f, open(cm_path, "a", newline="", encoding="utf-8") as fc:
        w = csv.writer(f)
        wc = csv.writer(fc)
        if new_file:
            head = ["seed", "condition", "class", "n_train", "n_test", "precision", "recall", "f1", "train_seconds", "epochs", "input_size"]
            w.writerow(head + (["subsample"] if has_level else []))
        if cm_new:
            wc.writerow(["seed", "condition", "true_class", "pred_class", "count"] + (["subsample"] if has_level else []))
        for seed in a.seeds:
            idx = np.arange(len(y))
            if a.split == "random":
                tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
                va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
            else:
                # 랏 단위: 7등분 한 조각을 테스트(약 14%), 남은 것을 6등분 한 조각을 검증(약 14%)
                from sklearn.model_selection import StratifiedGroupKFold
                rest, te = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(idx, y, lot))
                r2, v2 = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(rest, y[rest], lot[rest]))
                tr, va = rest[r2], rest[v2]
                assert not (set(lot[tr]) & set(lot[te])) and not (set(lot[va]) & set(lot[te])) and not (set(lot[tr]) & set(lot[va]))
            for level in levels:
                tr_use = tr if level is None else subsample_train(tr, y, level, seed)
                for cond in a.conditions:
                    key = (seed, label_of(cond), level)
                    if key in done:
                        log(f"skip (이미 완료) seed={seed} cond={label_of(cond)} level={level}")
                        continue
                    rows, cm_rows = run_one(X, y, (tr_use, va, te), seed, cond, a.epochs, a.batch, log,
                                            aug_fn=AUGMENTERS[a.aug_mode], label=label_of(cond), level=level,
                                            scratch_weight=a.scratch_weight)
                    wc.writerows(cm_rows)
                    fc.flush()
                    w.writerows(rows)
                    f.flush()
    logf.close()


if __name__ == "__main__":
    main()
