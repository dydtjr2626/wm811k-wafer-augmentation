# 데이터 출처 기록 (provenance)

| 항목 | 내용 |
|---|---|
| 데이터셋 | WM-811K wafer map (원 출처 문헌: Wu, Jang, Chen 2015, IEEE TSM, https://doi.org/10.1109/TSM.2014.2364237) |
| 내려받은 곳 | https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map |
| 라이선스 표기 | 페이지 소스에 "CC0: Public Domain"로 표기됨(2026-12-01 페이지 소스에서 확인, 2026-12-02 데이터셋 페이지의 License 항목에서 "CC0: Public Domain"과 CC0 1.0 링크를 다시 확인. Kaggle이 표기한 것이며 원 제공처의 별도 조건은 확인하지 못함) |
| 내려받은 날짜 | 2026-12-01 (사용자가 직접 내려받음) |
| 받은 파일 | archive.zip, 156,686,283 bytes (약 149.4 MB) |
| archive.zip SHA-256 | 0E4BD4316A110A04E475A88071F5E1C7FE4303B12EE53C851D2CAE4D995A93E2 |
| 압축 내부 파일 | LSWMD.pkl 1개, 2,095,505,977 bytes (약 1,998 MB) |
| LSWMD.pkl SHA-256 | 1D04FCCB3DD3176B276878B926B20FEAD7E077C5751E4D353EA9741A5E7B5C65 |
| 보관 위치 | 03_design_data/raw_download/ (원본, 수정하지 않음) |

## 안전하게 읽은 방법
- 전역(클래스) 사전 점검: pickletools로 opcode만 훑어 참조 전역이 pandas DataFrame·BlockManager·Index·RangeIndex, numpy ndarray·dtype·_reconstruct·scalar, builtin slice뿐임을 확인했다(실행 없음).
- 읽기: code/safe_load.py의 제한된 언피클러(허용 목록 외 전역은 거부)로 읽었다. pandas는 불러오지 않았다.
- 변환: code/prepare_stage1.py가 라벨 있는 맵만 data_interim/wm811k_labeled.npz로 저장했다.

## 데이터 구조 (직접 확인한 값)
- 열: waferMap, dieSize, lotName, waferIndex, trianTestLabel, failureType (열 이름의 "trian"은 원본 표기 그대로)
- 전체 웨이퍼 맵: 811,457장
- 라벨 있는 장수: 172,950장 (없는 것은 failureType이 비어 있음)
- 웨이퍼 맵 값: 0 = 배경, 1 = 정상 칩, 2 = 불량 칩 (표본 하나에서 확인, 전체 값 범위는 전처리에서 점검)

## 클래스별 장수 (라벨 있는 172,950장, 직접 집계)

| 클래스 | 장수 |
|---|---|
| none | 147,431 |
| Edge-Ring | 9,680 |
| Edge-Loc | 5,189 |
| Center | 4,294 |
| Loc | 3,593 |
| Scratch | 1,193 |
| Random | 866 |
| Donut | 555 |
| Near-full | 149 |
| 결함 8개 합계 | 25,519 |

- 희소 그룹(하위 3): Near-full(149), Donut(555), Random(866)
- 다수 그룹(상위 3 결함): Edge-Ring(9,680), Edge-Loc(5,189), Center(4,294)
- 그룹 구분은 설계 표에 따라 분할 후 학습 세트 장수로 다시 확인한다.
