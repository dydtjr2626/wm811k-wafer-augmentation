# 단계 2: 선행연구와 인용 근거 검증 (초안 v1, 사용자 승인 대기)

최종 가설(확정): 같은 소형 CNN에 데이터 증강(회전·뒤집기)을 적용하면, 학습 샘플 수가 적은 결함 클래스일수록 F1 향상 폭이 크다.

## 검증 방법
1. 제목·저자·연도·출처의 실재 여부: Crossref(DOI), DataCite(arXiv)에서 서지 정보를 직접 조회했다.
2. 내용 확인: Semantic Scholar와 arXiv에서 초록을 가져와 읽었다.
3. 등급: A = 초록까지 확인, B = 서지(존재)만 확인, 초록은 아직 읽지 않음
4. 저자 목록은 조회 시 앞의 3명만 출력했다. 아래에서 "외"로 줄인 논문은 인용할 때 DOI 페이지에서 전체 저자를 보완한다.
5. 본문 전체는 읽지 않았다. 본문 인용 전에 직접 열어 확인해야 한다.

## 참고문헌 목록 (표기 형식: 저자, 연도, 제목, 출처, DOI/URL)

| # | 서지 | 등급 | 가설과의 연결 한 줄 |
|---|---|---|---|
| 1 | Wu, M.-J., Jang, J.-S. R., & Chen, J.-L. (2015). Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets. IEEE Transactions on Semiconductor Manufacturing. https://doi.org/10.1109/TSM.2014.2364237 | B | WM-811K 데이터의 출처 문헌(인용 의무) |
| 2 | Nakazawa, T., & Kulkarni, D. V. (2018). Wafer Map Defect Pattern Classification and Image Retrieval Using Convolutional Neural Network. IEEE Transactions on Semiconductor Manufacturing. https://doi.org/10.1109/TSM.2018.2795466 | B | 웨이퍼 맵에 CNN을 쓰는 기본 방법의 근거 |
| 3 | Kang, S. (2020). Rotation-Invariant Wafer Map Pattern Classification With Convolutional Neural Networks. IEEE Access. https://doi.org/10.1109/ACCESS.2020.3024603 | A | 회전은 웨이퍼 맵에서 라벨을 바꾸지 않는 변환이며, 학습 데이터가 적을 때 회전 증강이 분류를 개선한다는 주장. 증강 방식 선택과 가설을 직접 뒷받침 |
| 4 | Alawieh, M. B., Boning, D., & Pan, D. Z. (2020). Wafer Map Defect Patterns Classification using Deep Selective Learning. ACM/IEEE Design Automation Conference (DAC). https://doi.org/10.1109/DAC18072.2020.9218580 | A | 클래스 불균형을 오토인코더 기반 증강으로 다루고 WM-811K에서 평가한 연구. 방법 참고 |
| 5 | Bao, Y.-Y., Li, E.-C., Yang, H.-Q., 외 (2024). Wafer Map Defect Classification Using Autoencoder-Based Data Augmentation and Convolutional Neural Network. arXiv:2411.11029 (프리프린트, 동료 심사 여부 미확인). https://arxiv.org/abs/2411.11029 | A | 증강으로 불균형을 완화해 흔한 결함과 드문 결함을 모두 분류했다고 보고(WM-811K). 증강 효과의 지지 근거이나 클래스별 차이는 따로 검증되지 않음 |

실험이나 데이터로 검증된 연구: 3, 4, 5번(WM-811K 기반 실험을 보고한 것은 4, 5번이 초록에서 확인됨, 3번은 데이터셋 사용 여부를 본문에서 확인해야 함)

## 확인된 사실과 이번 연구의 주장 구분
- 선행연구의 주장(내가 직접 검증하지 않음)
  - 회전은 웨이퍼 맵의 라벨을 보존하는 변환이다(Kang 2020).
  - 데이터가 적을 때 회전 증강이 분류 성능을 높인다(Kang 2020).
  - 불균형 문제에 증강이 도움이 된다(Alawieh 외 2020, Bao 외 2024).
- 이번 연구가 직접 검증할 주장
  - 증강의 효과가 클래스 크기에 따라 다르며, 희소 클래스일수록 향상 폭이 크다.
  - 선행연구는 전체 성능이나 불균형 완화를 주로 다뤘고, 클래스 크기별 향상 폭을 나란히 비교한 부분은 이번 조사에서 확인하지 못했다. 단, 조사 범위가 제한적이라 "없다"고 단정하지 않는다.

## 제외한 문헌과 사유
| 문헌 | 사유 |
|---|---|
| Kyeong & Kim (2018), 혼합형 결함 분류 (10.1109/TSM.2018.2841416) | 여러 결함이 섞인 웨이퍼를 다루고 시뮬레이션 데이터를 쓰므로 본 연구의 단일 라벨 분류와 범위가 다름. 배경 설명에만 쓸 수 있음 |
| Yu & Lin (2023), AlignMixup 혼합형 결함 (10.1109/ICMTIM58873.2023.10246693) | 조회 목록에서만 확인했고 초록을 읽지 않았으며 혼합형 주제임 |
| Tsai & Wang (2022), 불균형 증강 (10.21203/rs.3.rs-2078809/v1) | 심사 전 프리프린트 서버(Research Square) 게재. 주제는 가깝지만 검증이 약해 보류 |
| Nuhu 외 (2022), Arpitha & Pani (2022) 등 SECOM 연구 | 다른 데이터셋(SECOM) |
| 블로그, 웹 해설 글 (NYC Data Science, globalsino 등) | 동료 심사를 거치지 않은 2차 자료. 인용하지 않음 |

## 확신 없음 (목록에서 제외)
- 검색 결과에 등장한 2025~2026년 arXiv 웨이퍼 맵 논문들(Transformer 비교, 양자 컴퓨팅 비교 등): 제목과 저자를 직접 조회해 확인하지 않았다.
- Bao 외(2024)의 학술지 게재 여부와 저자 전체 명단.
- Wu 외(2015)와 Nakazawa & Kulkarni(2018)의 초록 내용.

## 앞으로 확인할 일
- 1, 2번 논문의 초록과 본문을 직접 열어 읽는다(DOI 링크, 학교 도서관 접속 가능 여부 확인).
- 3번 논문에서 WM-811K 사용 여부와 증강 설정(회전 각도 등)을 확인한다.
- 본문에서 인용한 문헌이 모두 이 목록에 있는지, 표기 형식이 일관한지 최종 점검한다.
