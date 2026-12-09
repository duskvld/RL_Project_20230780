from pathlib import Path
import sys

import matplotlib
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling.environment import PortfolioEnv, TICKERS


OUTPUT_DIR = ROOT / "analysis" / "results" / "eda"
ANNUAL_DAYS = 252
SPLITS = {
    "train": "2022-12-31",
    "validation": "2024-12-31",
    "test": "2026-12-04",
}
COLORS = dict(zip(TICKERS, [
    "#4e79a7", "#f28e2b", "#59a14f", "#76b7b2", "#b07aa1", "#c49a00",
]))


def save_figure(figure, filename):
    figure.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def mark_splits(axis):
    for split in ("validation", "test"):
        axis.axvline(closes[split].index[0], color="0.4", linestyle="--", linewidth=1)
    for split, close in closes.items():
        middle = close.index[0] + (close.index[-1] - close.index[0]) / 2
        axis.text(middle, 0.98, split.title(), ha="center", va="top",
                  transform=axis.get_xaxis_transform(),
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    axis.set_xlim(prices.index[0], prices.index[-1])
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.set_xlabel("Date")


if __name__ == "__main__":
    datasets = {
        split: pd.read_csv(ROOT / "data" / f"{split}.csv", index_col="date",
                           parse_dates=["date"])
        for split in SPLITS
    }
    closes = {
        split: frame[[f"{ticker}_close" for ticker in TICKERS]].set_axis(TICKERS, axis=1)
        for split, frame in datasets.items()
    }
    prices = pd.concat(closes.values())
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("날짜 순서 또는 중복을 확인하세요.")
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("수정종가에 결측치 또는 유효하지 않은 값이 있습니다.")

    statistics = []
    correlations = {}
    for split, frame in datasets.items():
        close = closes[split]
        # 구간 첫 종가를 기준으로 삼아 분할 경계를 넘는 수익률은 제외한다.
        returns = close.pct_change(fill_method=None).iloc[1:]
        growth = close.iloc[-1] / close.iloc[0]
        daily_volatility = returns.std(ddof=1)
        env = PortfolioEnv(frame, end_date=SPLITS[split])
        metrics = pd.DataFrame({
            "split": split.title(),
            "start_date": close.index[0].strftime("%Y-%m-%d"),
            "end_date": close.index[-1].strftime("%Y-%m-%d"),
            "trading_days": len(close),
            "return_observations": len(returns),
            "episode_steps": len(env.week_rows) - 1,
            "episode_start_date": frame.index[env.week_rows[0, 1]].strftime("%Y-%m-%d"),
            "episode_end_date": frame.index[env.week_rows[-1, 1]].strftime("%Y-%m-%d"),
            "variable_count": frame.shape[1],
            "missing_values": int(frame.isna().sum().sum()),
            "annual_trading_days": ANNUAL_DAYS,
            "return_boundary": "within_split_close_to_close",
            "cumulative_return": growth - 1,
            "cagr": growth ** (ANNUAL_DAYS / len(returns)) - 1,
            "annualized_volatility": daily_volatility * np.sqrt(ANNUAL_DAYS),
            "sharpe_ratio": returns.mean() / daily_volatility * np.sqrt(ANNUAL_DAYS),
            "mdd": (close / close.cummax() - 1).min(),
        })
        metrics.index.name = "ticker"
        statistics.append(metrics.reset_index())
        correlations[split] = returns.corr()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(statistics, ignore_index=True)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 14, "figure.titlesize": 17,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.2, "axes.axisbelow": True,
        "savefig.facecolor": "white",
    })

    figure, axis = plt.subplots(figsize=(14, 6), layout="constrained")
    normalized = prices / prices.iloc[0] * 100
    for ticker in TICKERS:
        axis.plot(normalized.index, normalized[ticker], color=COLORS[ticker],
                  label=ticker, linewidth=1.7)
    mark_splits(axis)
    axis.set_title(f"Adjusted Close Prices (Base 100 on {prices.index[0]:%Y-%m-%d})")
    axis.set_ylabel("Price Index")
    axis.legend(loc="upper left", bbox_to_anchor=(0, 0.91), ncol=3)
    save_figure(figure, "normalized_prices.png")

    split_labels = [split.title() for split in SPLITS]
    positions = np.arange(len(SPLITS))
    bar_width = 0.12
    for columns, titles, filename in [
        (["cumulative_return", "cagr"], ["Cumulative Return", "CAGR"], "period_returns.png"),
        (["annualized_volatility"], ["Annualized Volatility"], "annualized_volatility.png"),
    ]:
        figure, axes = plt.subplots(1, len(columns), figsize=(14, 6),
                                    squeeze=False, layout="constrained")
        for axis, column, title in zip(axes.flat, columns, titles):
            values = summary.pivot(index="split", columns="ticker", values=column).loc[split_labels]
            for offset, ticker in enumerate(TICKERS):
                axis.bar(positions + (offset - 2.5) * bar_width, values[ticker],
                         width=bar_width, color=COLORS[ticker], label=ticker)
            axis.set_xticks(positions, split_labels)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set_title(title)
            axis.set_ylabel("Return" if column != "annualized_volatility" else "Volatility")
            axis.axhline(0, color="0.4", linewidth=0.8)
            axis.grid(axis="x", visible=False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
                      ncol=6, frameon=False)
        save_figure(figure, filename)

    figure, axes = plt.subplots(1, 3, figsize=(17, 6), layout="constrained")
    figure.suptitle("Daily ETF Return Correlations")
    for axis, (split, correlation) in zip(axes, correlations.items()):
        heatmap = axis.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r")
        axis.set_xticks(range(len(TICKERS)), TICKERS, rotation=45, ha="right")
        axis.set_yticks(range(len(TICKERS)), TICKERS)
        axis.set_title(split.title())
        axis.grid(False)
        for row in range(len(TICKERS)):
            for column in range(len(TICKERS)):
                value = correlation.iloc[row, column]
                axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                          fontsize=10, color="white" if abs(value) > 0.6 else "black")
    figure.colorbar(heatmap, ax=axes, shrink=0.8, label="Correlation")
    save_figure(figure, "return_correlations.png")

    # 이동 변동성은 전체 일별 수익률을 사용해 분할 경계에서도 과거 20일을 유지한다.
    rolling_volatility = (
        prices.pct_change(fill_method=None).rolling(20).std(ddof=1) * np.sqrt(ANNUAL_DAYS)
    )
    figure, axes = plt.subplots(2, 1, figsize=(14, 8), layout="constrained")
    figure.suptitle("20-Trading-Day Rolling Annualized Volatility")
    for axis, tickers, title in zip(axes, [TICKERS[:3], TICKERS[3:]], ["Equity ETFs", "Bond ETFs"]):
        for ticker in tickers:
            axis.plot(rolling_volatility.index, rolling_volatility[ticker],
                      color=COLORS[ticker], label=ticker, linewidth=1.3)
        mark_splits(axis)
        axis.set_title(title)
        axis.set_ylabel("Annualized Volatility")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(loc="upper left", bbox_to_anchor=(0, 0.85), ncol=3)
    save_figure(figure, "rolling_volatility.png")

    print(summary[["split", "start_date", "end_date", "trading_days", "episode_steps",
                   "variable_count", "missing_values"]].drop_duplicates().to_string(index=False))
    print(f"Saved summary.csv and 5 figures: {OUTPUT_DIR}")
