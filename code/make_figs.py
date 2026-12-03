"""논문 그림 3의 기준 F1(랜덤 분할 vs 랏 분할) 그림을 만든다.
실행: python -I code/make_figs.py results/results_raw.csv results/results_lot.csv results/fig_baseline_f1.png
"""
import csv
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["Near-full", "Donut", "Random", "Scratch", "Loc", "Center", "Edge-Loc", "Edge-Ring"]


def baseline_f1(path):
    d = defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["condition"] == "baseline" and r["class"] in ORDER:
            d[r["class"]].append(float(r["f1"]))
    return {c: (np.mean(v), np.std(v, ddof=1)) for c, v in d.items()}


def main(raw, lot, out):
    a, b = baseline_f1(raw), baseline_f1(lot)
    x = np.arange(len(ORDER))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - 0.2, [a[c][0] for c in ORDER], 0.4, yerr=[a[c][1] for c in ORDER], capsize=2, label="random split (main)", color="#3b6fb6")
    ax.bar(x + 0.2, [b[c][0] for c in ORDER], 0.4, yerr=[b[c][1] for c in ORDER], capsize=2, label="lot-wise split (appendix)", color="#e08a2c")
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, fontsize=8, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Baseline F1 (mean ± SD, 10 seeds)")
    ax.set_title("Baseline F1 per class (classes ordered by training size)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
