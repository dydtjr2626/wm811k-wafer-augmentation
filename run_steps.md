# 실행 순서와 통과 확인

모든 명령은 ZIP을 푼 폴더(`README.md`가 있는 곳)에서 실행한다. 실험은 Python 3.15.2에서 실행했고 다른 Python 버전에서는 확인하지 않았다. 환경은 `requirements.txt` 참조.

## 환경 준비 (처음 한 번)

```
pip install numpy scipy scikit-learn matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 단계 1. 분석 재현 (약 1분, 필수 확인)

```
python -I code/analyze.py results/results_raw.csv results_check
```

(`results_check` 폴더는 미리 만들어 둔다: `mkdir results_check`)

**통과 기준**: 화면 마지막 줄 근처에 `충족 여부: 미충족`이 나오고, 아래 값이 보인다.
- 희소 그룹 평균 dF1 = +0.0166, 다수 그룹 = −0.0074, 차이 = +0.0239 [−0.0010, +0.0488]
- Near-full dF1 = +0.0393, Scratch는 `학습실패(분리)`
- `results_check/analysis_report.txt`가 `results/analysis_report.txt`와 같다.

실패하면: scipy와 numpy가 설치됐는지 확인하고, `results_raw.csv`가 180행인지 확인한다.

## 단계 2. 학습 재현 (선택, CPU에서 약 70분)

```
mkdir results_repro
python -I code/train_eval.py --data data/wm811k_32x32.npz --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 40 --out results_repro/results_raw.csv
python -I code/analyze.py results_repro/results_raw.csv results_repro
```

**통과 기준**: `results_repro/results_raw.csv`가 180행이고 결론(희소-다수 차이의 CI가 0을 포함, 판정 "미충족")이 같다. 소수점 아래 값은 환경에 따라 다를 수 있다.
빠른 동작 확인만 하려면 `--seeds 0`으로 한 시드만 돌린다(약 7분).

## 단계 3. 랏 단위 분할 부록 재현 (선택, 약 70분)

```
python -I code/train_eval.py --data data/wm811k_32x32.npz --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 40 --split lot --out results_repro/results_lot.csv
python -I code/analyze.py results_repro/results_lot.csv results_repro_lot
```

## 선택. 원본에서 표본 다시 만들기

1. Kaggle에서 `archive.zip`을 내려받아 `LSWMD.pkl`을 푼다. `docs/provenance.md`의 SHA-256과 비교한다.
2. `mkdir interim` 후 `python -I code/prepare_stage1.py <LSWMD.pkl 경로> interim` (출력 폴더 `interim`에 `wm811k_labeled.npz`와 `class_counts_labeled.csv`가 생긴다)
3. `python -I code/prepare_stage2.py interim/wm811k_labeled.npz data_new.npz`
4. 만든 파일의 `row_index`가 `data/wm811k_32x32.npz`의 `row_index`와 같은지 비교한다.

## 후속 실험(2차) 확인

### 단계 4. 원자료 점검과 분석 재현 (약 1분)

```
python -I code/validate_v2.py E1
python -I code/validate_v2.py E2
python -I code/validate_v2.py E3a
python -I code/validate_v2.py E3b
python -I code/validate_v2.py E3c
mkdir results_check
python -I code/analyze_v2.py --v1 results/results_raw.csv --dir results/v2 --out results_check/v2
```

(`results_check`가 이미 있으면 `mkdir`는 건너뛴다.)

**통과 기준**: 점검 5개가 모두 `검증 결과: 모두 통과`이고, `results_check/v2_report.txt`가 `results/v2/analysis_v2_report.txt`와 같으며, 마지막 Holm 표의 H2, H4, H3b, H3a가 모두 `지지 못함`이다.

### 단계 5. 학습 재현 (선택)

ZIP의 데이터로 가능한 것(결과 파일은 새 폴더에 만든다):

```
mkdir results_repro_v2
python -I code/train_eval.py --data data/wm811k_32x32.npz --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --epochs 40 --subsample 25 50 100 200 350 --conditions baseline aug --threads 16 --out results_repro_v2/E1_main.csv
python -I code/train_eval.py --data data/wm811k_32x32.npz --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 40 --conditions aug --aug-mode rot --threads 8 --out results_repro_v2/E2_rot.csv
python -I code/train_eval.py --data data/wm811k_32x32.npz --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 40 --conditions aug --aug-mode flip --threads 8 --out results_repro_v2/E2_flip.csv
python -I code/train_eval.py --data data/wm811k_32x32.npz --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 40 --conditions baseline --scratch-weight --threads 8 --out results_repro_v2/E3_4b_weighted.csv
```

**ZIP만으로는 재현되지 않는 것**: E3의 2클래스 실험과 64×64 실험은 원본 맵이 필요하다. 위 "원본에서 표본 다시 만들기" 1~2단계로 `interim/wm811k_labeled.npz`를 만든 뒤 실행한다.

```
python -I code/prepare_scratch_binary.py interim/wm811k_labeled.npz data/wm811k_32x32.npz interim 32:nearest 48:nearest 64:nearest 128:nearest 32:max
python -I code/train_scratch.py --data interim/e3_scratch_32_nearest.npz --tag nearest32 --seeds 0 1 2 3 4 5 6 7 8 9 --threads 8 --out results_repro_v2/E3_nearest32.csv
python -I code/retention_scratch.py interim/wm811k_labeled.npz data/wm811k_32x32.npz results_repro_v2/E3_retention.csv
python -I code/prepare_stage2.py interim/wm811k_labeled.npz data_64.npz 64
python -I code/train_eval.py --data data_64.npz --seeds 0 1 2 3 4 --epochs 40 --conditions baseline --threads 8 --out results_repro_v2/E3_4a_64.csv
```

(2클래스의 나머지 조건은 `e3_scratch_48_nearest`, `64_nearest`, `128_nearest`, `32_max`를 같은 방식으로 `--tag nearest48`, `nearest64`, `nearest128`, `max32`로 실행한다.) 후속 학습은 CPU에서 모두 합해 약 4.5시간이 걸렸다.
