from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler


TICKERS = ["QQQ", "SPY", "SCHD", "SHY", "IEF", "TLT"]


def build_datasets():
    prices = yf.download(
        TICKERS,
        start="2011-10-20",
        end="2026-12-05",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        keepna=True,
        progress=False,
    )
    if prices is None or prices.empty:
        raise ValueError("가격 데이터 다운로드 실패")

    prices = prices.sort_index().loc[
        :, [(ticker, field) for ticker in TICKERS for field in ("Open", "Close")]
    ]
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("가격 데이터에 결측치 또는 유효하지 않은 값이 있습니다.")

    # 전체 기간의 지표를 먼저 계산한다.
    frames = []
    for ticker in TICKERS:
        frame = prices[ticker].rename(columns=str.lower).copy()
        close = frame["close"]
        for period in (1, 5, 20, 60):
            frame[f"return_{period}"] = close.pct_change(period, fill_method=None)

        change = close.diff()
        averages = pd.DataFrame(
            {"gain": change.clip(lower=0), "loss": -change.clip(upper=0)}
        )
        # Wilder 평활: 첫 14개 변동의 평균으로 시작하고 이후 alpha=1/14 적용.
        averages.iloc[14] = averages.iloc[1:15].mean()
        averages.iloc[:14] = np.nan
        averages = averages.ewm(alpha=1 / 14, adjust=False).mean()
        frame["rsi_14"] = (
            100 * averages["gain"] / (averages["gain"] + averages["loss"])
        )
        frame["macd"] = (
            close.ewm(span=12, adjust=False).mean()
            - close.ewm(span=26, adjust=False).mean()
        ) / close
        frame["volatility_20"] = (
            close.pct_change(fill_method=None).rolling(20).std(ddof=1)
        )
        frames.append(frame.add_prefix(f"{ticker}_"))

    dataset = pd.concat(frames, axis=1).iloc[60:]
    dataset.index.name = "date"
    if not np.isfinite(dataset.to_numpy()).all():
        raise ValueError("기술적 지표에 결측치 또는 무한값이 있습니다.")

    datasets = {
        "train": dataset.loc["2012-01-01":"2022-12-31"].copy(),
        "validation": dataset.loc["2023-01-01":"2024-12-31"].copy(),
        "test": dataset.loc["2025-01-01":"2026-12-04"].copy(),
    }
    if any(split.empty for split in datasets.values()):
        raise ValueError("분할 기간에 해당하는 데이터가 없습니다.")

    feature_columns = [
        column for column in dataset if not column.endswith(("_open", "_close"))
    ]
    # 같은 Train 데이터로 호출하면 동일한 Scaler를 재생성할 수 있다.
    scaler = StandardScaler().fit(datasets["train"][feature_columns])
    for split in datasets.values():
        split[feature_columns] = scaler.transform(split[feature_columns])
    return datasets, scaler


if __name__ == "__main__":
    datasets, scaler = build_datasets()
    for name, split in datasets.items():
        path = Path(__file__).resolve().parent / f"{name}.csv"
        split.to_csv(path, date_format="%Y-%m-%d")
        print(
            f"{name}: shape={split.shape}, "
            f"{split.index.min():%Y-%m-%d} ~ {split.index.max():%Y-%m-%d}, "
            f"결측치={split.isna().any().any()}, "
            f"무한값={np.isinf(split.to_numpy()).any()}, 저장={path.is_file()}"
        )
