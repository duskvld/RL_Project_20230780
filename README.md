# PPO 기반 ETF 동적 자산배분

Dynamic ETF Portfolio Allocation Using Proximal Policy Optimization

## 1. 프로젝트 개요

- 개발자: 20230780 신연아
- 연구 주제:강화학습 기반 ETF 동적 자산배분 전략
- 연구 목적: 시장 상황에 따른 최적 투자 비중 학습 및 거래비용 차감 후 Weekly Equal Weight 전략 대비 초과수익률 달성 가능성 검증
- **사용 기술:** Python, PyTorch, Stable-Baselines3, Gymnasium, yfinance

## 2. 데이터셋

### 투자 대상

| 자산군 | 투자 대상 |
|---|---|
| 주식 | QQQ, SPY, SCHD |
| 채권 | SHY, IEF, TLT |
| 현금 | CASH |

### 데이터 분할

| 구분 | 기간 | 거래일 수 |
|---|---|---:|
| Train | 2012~2022 | 2,758 |
| Validation | 2023~2024 | 502 |
| Test | 2025~2026.12.04 | 483 |

- Yahoo Finance 수정시가 및 수정종가 활용
- ETF별 수익률 4종, RSI, MACD, Volatility 등 기술적 지표 7개 생성
- Train 기준 StandardScaler 적용 및 시계열 데이터 분할
- 가격 변수 12개, 기술적 지표 42개로 총 54개 변수 구성

## 3. 강화학습 환경 설계

| 항목 | 설정 |
|---|---|
| Algorithm | PPO |
| State Space | 기술적 지표 42개 + 실제 보유 비중 7개 |
| Action Space | 7차원 연속 행동 및 Softmax 기반 비중 변환 |
| Reward | Weekly Equal Weight 대비 초과 로그수익률 |
| Initial NAV | $100,000 |
| Rebalancing | 주간 리밸런싱 |
| Transaction Cost | 매수·매도 체결액의 0.1% |
| ETF Weight Limit | 개별 ETF 목표 비중 최대 40% |
| Trading Constraints | 공매도 및 레버리지 제한 |
| Benchmark | Weekly Equal Weight, Buy & Hold |

매주 마지막 거래일 종가 기준 투자 비중 결정 및 다음 주 첫 거래일 시가 기준 주문 체결.

## 4. 모델 개선 과정

| 버전 | 주요 실험 내용 |
|---|---|
| V1 | 초기 PPO 모델 구축 |
| V2 | 데이터 재분할, ETF 비중 제한 및 학습량 비교 |
| V3 | Learning Rate 감소 |
| V4 | 신경망 은닉층 규모 축소 |
| V5 | Turnover 30% 상한 도입 |
| V6 | Turnover 상한 50%로 완화 |
| V7 | Gamma 조정 |
| V8 | 추가 하이퍼파라미터 조정 |

Seed 42, 123, 202를 활용한 독립 반복 실험 및 Validation 최고 Reward 기준 Best Model 선정.

### Validation 성과

| 모델 | 평균 누적수익률 |
|---|---:|
| V2 50k | 22.90% |
| V2 100k | 25.57% |
| V2 200k | 26.14% |
| V3 100k | 27.77% |
| **V3 200k** | **38.18%** |
| V4 100k | 22.51% |
| V5 200k | 27.98% |
| **V6 200k** | **30.62%** |
| V7 200k | 29.94% |
| V8 200k | 28.20% |
| Weekly Equal Weight | 23.41% |

※ V1은 상이한 데이터 분할로 직접 비교 대상에서 제외. V2 100k Seed 42의 전체 학습 완료 여부는 기록 누락으로 확인 불가.

### 최종 모델 선정

- **V3 200k:** Validation 최고 수익률 달성 모델
- **V6 200k:** Turnover 제한을 통한 수익성과 거래 효율성의 절충 모델

## 5. 최종 Test 결과

평가 기간: 2025-01-03 ~ 2026-12-04

| 평가 지표 | V3 | V6 | Equal Weight | Buy & Hold |
|---|---:|---:|---:|---:|
| 누적수익률 | 17.25% | **19.88%** | 17.31% | 16.74% |
| CAGR | 8.63% | **9.90%** | 8.69% | 8.41% |
| Sharpe Ratio | 0.64 | 0.74 | **0.98** | 0.95 |
| MDD | -17.77% | -16.95% | -8.62% | **-8.38%** |
| 연환산 변동성 | 14.83% | 13.94% | 8.98% | **8.97%** |
| 평균 Turnover | 33.32% | 26.68% | 2.10% | **1.00%** |
| 거래비용 | $3,752.5 | $2,971.6 | $218.7 | **$99.9** |

※ PPO 성과 지표는 Seed 3개의 평균.

### 주요 연구 결과

- V6의 Weekly Equal Weight 대비 평균 초과수익률 **+2.57%p** 달성
- V3 대비 V6의 거래비용 **20.8% 감소**
- 거래 제약에 따른 수익성과 거래 효율성의 Trade-off 확인
- 시장 환경 변화 및 Seed별 투자 정책에 따른 성과 차이 확인

## 6. 프로젝트 구조

```text
RL_Project_신연아/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── dataset.py
│   ├── preprocessing_config.json
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── modeling/
│   ├── environment.py
│   ├── train.py
│   ├── evaluate.py
│   └── models/
├── analysis/
│   ├── eda.py
│   ├── visualize.py
│   └── results/
└── report/
    └── RL_Project_Presentation.pdf
```

## 7. 설치 및 실행 방법

**실행 환경:** Python 3.9.6 / PyTorch 2.8.0 / CPU

### 라이브러리 설치

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows 가상환경 활성화:

```bash
.venv\Scripts\activate
```

### 데이터 구축

```bash
python data/dataset.py
```

※ 기존 실험 재현 시 제공된 CSV 사용 권장. 데이터 재구축 시 수정가격 변경에 따른 결과 차이 발생 가능.

### 모델 학습

```bash
python modeling/train.py
```

※ 현재 기본 학습 설정은 V3 200k (Turnover 제한 없음, batch_size=32, gamma=0.99, gae_lambda=0.95). 버전별 학습 설정은 [experiment_settings.json](modeling/models/experiment_settings.json) 참고.

신규 학습 결과는 `modeling/runs/` 아래 고유 폴더에 저장하며, 기존 제출 모델과 실험 기록은 유지. 평가는 `modeling/models/<version>/`의 기존 모델을 우선 사용.

### 최종 모델 Validation 평가

```bash
python modeling/evaluate.py --version v3 --timesteps 200000 --split validation
python modeling/evaluate.py --version v6 --timesteps 200000 --split validation
```

### 최종 모델 Test 평가

```bash
python modeling/evaluate.py --version v3 --timesteps 200000 --split test
python modeling/evaluate.py --version v6 --timesteps 200000 --split test
```

### EDA 및 실험 결과 분석

```bash
python analysis/eda.py
python analysis/visualize.py
```

기존 데이터 및 실험 기록을 활용한 분석 결과 생성. 별도의 모델 재학습 불필요.

## 8. 학습된 모델 다운로드

최종 V3·V6 모델의 Seed별 Validation Best Checkpoint 제공.

| 모델 | Seed | 다운로드 |
|---|---:|---|
| V3 200k | 42 | [best_model.zip](modeling/models/v3/v3_seed_42_200000/best_model.zip) |
| V3 200k | 123 | [best_model.zip](modeling/models/v3/v3_seed_123_200000/best_model.zip) |
| V3 200k | 202 | [best_model.zip](modeling/models/v3/v3_seed_202_200000/best_model.zip) |
| V6 200k | 42 | [best_model.zip](modeling/models/v6/v6_seed_42_200000/best_model.zip) |
| V6 200k | 123 | [best_model.zip](modeling/models/v6/v6_seed_123_200000/best_model.zip) |
| V6 200k | 202 | [best_model.zip](modeling/models/v6/v6_seed_202_200000/best_model.zip) |

비최종 모델은 실험 설정, 학습 기록 및 평가 결과만 제공.

## 9. 분석 결과 및 발표 자료

### 분석 결과

- [EDA 통계](analysis/results/eda/summary.csv)
- [전체 실험 결과](analysis/results/modeling/experiment_summary.csv)
- [자산별 수익 기여도](analysis/results/modeling/investment_attribution.csv)
- [Validation 성과 비교](analysis/results/modeling/05_validation_overview.png)
- [최종 Test 성과 비교](analysis/results/modeling/06_final_test_performance.png)
- [투자 정책 분석](analysis/results/modeling/07_investment_policies.png)
- [수익 기여도 분석](analysis/results/modeling/08_return_attribution.png)

### 최종 발표 자료

- [발표 자료 PDF](report/RL_Project_Presentation.pdf)

## 10. 연구 한계 및 향후 개선 방향

- 제한된 역사적 시장 데이터의 반복 학습에 따른 과적합 가능성
- 초기 Seed에 따른 학습 결과 및 투자 정책 편차
- Benchmark 대비 높은 변동성 및 낮은 위험조정수익률
- 초과수익률의 통계적 유의성 미확보
- Test 반복 확인에 따른 평가 독립성 저하
- 위험조정 Reward 설계 및 Walk-forward 검증을 통한 추가 개선 필요

