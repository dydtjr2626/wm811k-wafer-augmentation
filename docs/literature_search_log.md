# 문헌 검색 기록 (2026-12-02)

목적: 논문 서론의 "클래스 크기별 증강 효과를 클래스별로 나란히 비교한 결과는 확인하지 못했다"는 문장이 어느 범위의 검색에 근거하는지 기록한다. 이 기록은 논문 본문에 넣지 않고 재현 패키지 `docs/`에만 둔다.

## 방법
- 도구: 웹 검색(일반 모드, 미국 기준 결과). 한 번에 4개 검색어를 실행했고 결과 목록과 요약 스니펫만 읽었다. **논문 본문은 열어 보지 않았다.**
- 새로 나온 논문의 존재는 DataCite(arXiv)·Crossref(DOI)로 제목·저자·연도를 조회해 확인했다.
- 제한: 검색 엔진 요약에 의존했고 데이터베이스 직접 검색(Semantic Scholar, IEEE Xplore 검색창 등)은 하지 않았다. 앞서 1~5번 문헌을 찾을 때 쓴 검색어는 일부만 기록이 남아 복원하지 못했다.

## 검색어
1. wafer map defect classification data augmentation per-class effect minority class F1 WM-811K
2. WM-811K rotation flip augmentation class imbalance rare defect classes ablation
3. wafer map pattern classification lot-wise split data leakage WM-811K evaluation
4. arxiv wafer map classification small training data augmentation effectiveness depends on class size

## 판단
- 회전·뒤집기 증강을 켜고 끄며 **클래스 학습 크기별 F1 향상 폭**을 보고한 WM-811K 논문은 이번 검색 결과에서 보이지 않았다. 가장 가까운 것은 오토인코더·GAN 계열의 소수 클래스 증강 연구이며 증강 방식이 달라 직접 비교할 수 없다.
- 따라서 논문의 서술("확인하지 못했다, 조사 범위가 제한적이어서 없다고 단정하지 않는다")은 유지한다. 이 기록은 그 서술이 근거 없는 주장이 아님을 보이는 용도이다.

## 새로 알게 된 관련 문헌 (존재 확인함, 본문 미열람, 논문에 인용하지 않음)
| 문헌 | 확인한 서지 | 스니펫에서 본 내용(미검증) |
|---|---|---|
| Park & You (2023), Applied Sciences 13(9), 5507, https://doi.org/10.3390/app13095507 | Crossref | DCGAN 기반 증강으로 클래스 불균형 불량 패턴 분류 |
| Li, Bertino, Wu (2023), arXiv:2306.00202, Building Manufacturing Deep Learning Models with Minimal and Imbalanced Training Data Using Domain Adaptation and Data Augmentation | DataCite | 불량 클래스별로 합성 맵을 생성해 데이터 부족 완화 |
| Jia 외 (2026), arXiv:2605.14255, Architecture-Aware Explanation Auditing for Industrial Visual Inspection | DataCite | 학습 장수 1,000 미만 클래스의 증강 확률을 2배로 하는 설정을 서술하고 균형 정확도·macro-F1 사용 |
| Tolani & Kabir (2026), arXiv:2611.31292, Hidden Clues in WM-811K: Uncovering the Spatial Signals Behind Wafer Map Prediction | DataCite | WM-811K 공식 분할의 감사: 랏 이름은 분리돼 있으나 **완전히 같은 웨이퍼 맵이 학습과 테스트에 모두 있다**고 보고(스니펫 기준) |
| ICAISDA 2025 논문(랏 단위 분할 제안), https://www.atlantis-press.com/proceedings/icaisda-25/126022708 | 제목·저자·DOI는 조회하지 않음 | 랏 단위 층화 분할로 랏 누수로 인한 과대평가를 막으려 함(스니펫 기준) |

## 본 연구에 주는 시사 (논문 본문은 바꾸지 않음)
- 랏 누수는 이미 문제로 제기된 사안이다. 본 연구의 부록(랏 단위 분할)은 이 흐름과 같은 방향이며 한계 1번에 이미 반영했다.
- **미점검 사항**: 위 감사 논문의 말대로 서로 다른 랏에 **동일한 맵이 중복**돼 있다면, 랏 단위 분할로도 중복 누수가 남을 수 있다. 본 연구는 처음에는 중복 맵 여부를 검사하지 않았으나 이후 `code/check_duplicates.py`로 직접 세었다(결과: `results/duplicate_check.txt`, 논문 6절 한계 1번에 반영). 사용 표본에서는 0.75%가 중복 묶음에 속하고 시드별 테스트-학습 중복은 평균 약 0.5%였다. 이 값은 위 감사 논문의 보고를 확인하거나 반박하는 것이 아니라 본 연구 표본에 대한 별도 점검이다.
- 새로 나온 문헌은 서지만 확인했고 인용 기준(초록·본문 확인)을 채우지 못했으므로 논문에 인용하지 않았다.
