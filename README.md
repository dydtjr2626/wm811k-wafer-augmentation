# 재현 패키지: WM-811K에서 데이터 증강 효과와 클래스 크기

저자: 김용석 (인하대학교 반도체시스템공학과)

논문: `paper/paper.md`
가설: 같은 소형 CNN에 데이터 증강(90° 회전·좌우 뒤집기 8종)을 적용하면 학습 샘플 수가 적은 불량 클래스일수록 F1 향상 폭이 크다.
결과 요약: 사전 지지 기준 미충족(희소-다수 ΔF1 차이 +0.024, 95% CI [−0.001, +0.049]). 자세한 것은 논문 4절.
후속 실험(2차, 1차 결과를 본 뒤 설계): 주 가설 4개 모두 Holm 보정 후 지지되지 않음. 논문 5절. 1차 판정은 바꾸지 않는다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `paper/웨이퍼맵_증강효과_클래스크기_2026-12-03.pdf`, `paper/paper.md` | 논문(PDF와 마크다운 원문, 그림 파일 포함) |
| `data/wm811k_32x32.npz` | 실험에 쓴 32×32 표본 51,038장(불량 8개 클래스 25,519 + none 25,519). `X`(uint8, 값 0/1/2), `y`(클래스 이름), `lot`, `row_index`(원본 LSWMD.pkl의 행 번호) |
| `code/` | `safe_load.py`, `prepare_stage1.py`, `prepare_stage2.py`(원본에서 표본 만들기), `train_eval.py`(학습·평가), `analyze.py`(분석), `make_figs.py`(그림 3), `check_map_sizes.py`(맵 크기 점검, 결과 `results/map_size_check.txt`), `check_scratch_samples.py`(Scratch 맵 육안 점검, 결과 `results/scratch_samples.png`·`scratch_check.txt`, 원본 중간 파일 필요), `check_duplicates.py`(중복 맵 점검, 원본 `wm811k_labeled.npz`가 필요해 ZIP 안 결과 `results/duplicate_check.txt`로 확인) |
| `results/results_raw.csv` | **본 실험 원자료**(시드 0~9 × 기준/증강 × 9개 클래스 = 180행) |
| `results/results_raw_confusion.csv`, `results_raw_log.txt` | 본 실험 혼동행렬과 학습 로그 |
| `results/results_lot*.csv`, `_log.txt` | 탐색적 부록(랏 단위 분할) 원자료 |
| `results/analysis_*.csv`, `analysis_report.txt`, `fig_delta_f1.png` | 본 실험 분석 결과 |
| `results/appendix_lot/` | 부록 분석 결과 |
| `results/prelim/` | 설계 변경 전 예비 실행(시드 100, 본 결과에 쓰지 않음) |
| `docs/` | 가설, 선행연구, 설계, 설계 변경 기록, 데이터 출처 기록. 후속 실험: `design_v2.md`(고정본)와 `design_v2_freeze.txt`(해시), `results_v2_summary.md`, `deep_analysis_plan.md`·`deep_analysis.md`(탐색적), `design_e1b_draft.md`(초안, 실행하지 않음) |
| `results/v2/` | **후속 실험 원자료**(E1~E3 결과·혼동행렬·학습 로그), 분석 결과, 심화 분석 CSV |
| `code/`(후속) | `train_eval.py`(E1·E2·9클래스 시도 옵션 추가, 기본값은 1차와 같음), `prepare_scratch_binary.py`·`train_scratch.py`·`retention_scratch.py`·`scratch_common.py`(E3), `validate_v2.py`(원자료 점검), `analyze_v2.py`, `analyze_deep.py`, `make_v2_tables.py`, `qualitative_scratch50.py`, `calibrate_updates_e1b.py` |
| `run_steps.md` | 실행 순서와 통과 확인 |
| `requirements.txt` | 실행 환경 버전 |

## 데이터 출처

WM-811K, Kaggle: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map (2026-12-01 내려받음, Kaggle 페이지의 라이선스 표기 "CC0: Public Domain", 2026-12-02 재확인).
원본 `LSWMD.pkl`(약 2GB)은 ZIP에 넣지 않았다. 크기와 SHA-256은 `docs/provenance.md`에 있다. 원본에서 표본을 다시 만들려면 `run_steps.md`의 선택 단계를 따른다.

## 주의

- `train_eval.py`는 결과를 **이어 붙이는 방식**으로 저장한다. 같은 이름의 출력 파일이 있으면 행이 중복되므로, 재현할 때는 새 파일 이름을 쓴다.
- 원본 pickle은 제한된 언피클러(`safe_load.py`)로 읽는다. 출처가 불분명한 pickle을 그냥 `pandas.read_pickle`로 열지 않는다.
- 학습 난수는 CPU와 라이브러리 버전에 따라 소수점 아래에서 달라질 수 있다. 제출된 `results_raw.csv`가 논문의 원자료이다.
