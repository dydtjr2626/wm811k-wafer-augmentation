"""논문 방법 절의 실험 흐름도(fig_workflow.png)를 만든다.
실행: python -I make_fig_workflow.py <출력 png 경로>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.3))


def main(out):
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.6)
    ax.axis("off")
    blue, green, orange, gray = "#dce8f7", "#dff0dc", "#fde6cf", "#ececec"

    box(ax, 2.2, 9.3, 5.6, 1.0, "① 공개 데이터 WM-811K\n라벨된 웨이퍼 맵 172,950장", gray)
    arrow(ax, 5, 9.3, 5, 8.7)
    box(ax, 2.2, 7.7, 5.6, 1.0, "② 전처리 (prepare_stage1·2.py)\n32×32로 축소, 불량 8클래스 25,519장 + 정상 25,519장", blue)
    arrow(ax, 5, 7.7, 5, 7.1)
    box(ax, 2.2, 6.1, 5.6, 1.0, "③ 시드 0~9 각각 (10회 반복)\n층화 분할: 학습 70% / 검증 15% / 테스트 15%", blue)
    arrow(ax, 3.4, 6.1, 2.0, 5.4)
    arrow(ax, 6.6, 6.1, 8.0, 5.4)
    box(ax, 0.2, 4.2, 3.6, 1.2, "④-a 기준 모델\n증강 없이\n40 epoch 학습", green)
    box(ax, 6.2, 4.2, 3.6, 1.2, "④-b 증강 모델\n회전·뒤집기 8종 중\n무작위, 40 epoch", orange)
    ax.text(5, 4.8, "같은 분할\n같은 초기값", ha="center", va="center", fontsize=8.5, color="#555")
    arrow(ax, 2.0, 4.2, 3.8, 3.5)
    arrow(ax, 8.0, 4.2, 6.2, 3.5)
    box(ax, 2.2, 2.5, 5.6, 1.0, "⑤ 테스트 세트에서 클래스별 F1 측정\n(train_eval.py → results_raw.csv, 180행)", blue)
    arrow(ax, 5, 2.5, 5, 1.9)
    box(ax, 2.2, 0.7, 5.6, 1.2, "⑥ 분석 (analyze.py)\nΔF1 = F1(증강) − F1(기준), 희소 3개 대 다수 3개 비교,\n순위상관, 사전 기준으로 판정", blue)
    ax.text(5, 0.2, "파란색: 공통 단계 · 초록: 기준 · 주황: 증강", ha="center", fontsize=8.5, color="#555")
    fig.tight_layout()
    fig.savefig(out, dpi=170)


if __name__ == "__main__":
    main(sys.argv[1])
