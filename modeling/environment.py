import gymnasium as gym
import numpy as np
import pandas as pd


TICKERS = ["QQQ", "SPY", "SCHD", "SHY", "IEF", "TLT"]
FEATURES = [
    "return_1", "return_5", "return_20", "return_60",
    "rsi_14", "macd", "volatility_20",
]


class PortfolioEnv(gym.Env):
    def __init__(self, data, end_date, initial_cash=100_000, transaction_cost=0.001,
                 turnover_limit=None):
        super().__init__()
        data = data.sort_index()
        self.initial_cash = initial_cash
        self.transaction_cost = transaction_cost
        self.turnover_limit = turnover_limit
        self.dates = data.index
        self.opens = data[[f"{ticker}_open" for ticker in TICKERS]].to_numpy()
        self.closes = data[[f"{ticker}_close" for ticker in TICKERS]].to_numpy()
        self.features = data[
            [f"{ticker}_{feature}" for feature in FEATURES for ticker in TICKERS]
        ].to_numpy(dtype=np.float32)

        rows = pd.Series(np.arange(len(data)), index=data.index)
        weeks = rows.groupby(data.index.to_period("W-FRI")).agg(["first", "last"])
        # 분할 종료일을 넘어 끝나는 주는 사용하지 않는다.
        self.week_rows = weeks.loc[
            weeks.index.end_time.normalize() <= pd.Timestamp(end_date)
        ].to_numpy()
        self.benchmark_weights = np.array([1 / 6] * 6 + [0.0])
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(49,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(-5.0, 5.0, shape=(7,), dtype=np.float32)

    def _get_observation(self):
        weights = self.asset_values[0] / self.asset_values[0].sum()
        return np.concatenate(
            (self.features[self.week_rows[self.week, 1]], weights)
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.week = 0
        # 첫 번째 행은 PPO, 두 번째 행은 Benchmark의 자산별 평가금액이다.
        self.asset_values = np.zeros((2, 7), dtype=np.float64)
        self.asset_values[:, -1] = self.initial_cash
        return self._get_observation(), {}

    def step(self, action):
        weights = np.exp(np.asarray(action, dtype=np.float64) - np.max(action))
        weights /= weights.sum()
        # 상한에 도달한 ETF는 고정하고 나머지 ETF와 현금에 비례 재분배한다.
        capped = np.zeros(7, dtype=bool)
        while (weights[:6] > 0.4).any():
            over = np.r_[weights[:6] > 0.4, False]
            capped |= over
            weights[over] = 0.4
            weights[~capped] *= (1 - weights[capped].sum()) / weights[~capped].sum()
        targets = np.vstack((weights, self.benchmark_weights))
        previous_values = self.asset_values.sum(axis=1)
        decision_row = self.week_rows[self.week, 1]
        self.week += 1
        trade_row, end_row = self.week_rows[self.week]

        # 직전 주 종가부터 다음 주 첫 시가까지는 기존 보유 자산에 적용한다.
        self.asset_values[:, :6] *= self.opens[trade_row] / self.closes[decision_row]
        opening_values = self.asset_values.sum(axis=1)

        # V_net = V_open - 비용률 * sum(abs(목표 ETF 비중 * V_net - 기존 ETF 금액)).
        net_values = opening_values.copy()
        while True:
            trades = net_values[:, None] * targets[:, :6] - self.asset_values[:, :6]
            updated_values = opening_values - self.transaction_cost * np.abs(trades).sum(axis=1)
            converged = np.allclose(updated_values, net_values, rtol=1e-13, atol=0)
            net_values = updated_values
            if converged:
                break
        allocations = net_values[:, None] * targets
        turnover = np.abs(allocations[:, :6] - self.asset_values[:, :6]).sum(axis=1) / opening_values
        turnover_exception = False

        if self.turnover_limit is not None and self.week > 1 and turnover[0] > self.turnover_limit:
            holdings = self.asset_values[0]
            # 40% 상한 복귀에 필요한 최소 매도와 그 거래비용을 계산한다.
            over = holdings[:6] > 0.4 * opening_values[0]
            while True:
                minimum_net = (
                    opening_values[0] - self.transaction_cost * holdings[:6][over].sum()
                ) / (1 - self.transaction_cost * 0.4 * over.sum())
                updated = holdings[:6] > 0.4 * minimum_net
                if np.array_equal(updated, over):
                    break
                over = updated
            minimum_etfs = np.minimum(holdings[:6], 0.4 * minimum_net)
            minimum = np.r_[minimum_etfs, minimum_net - minimum_etfs.sum()]
            minimum_turnover = (holdings[:6] - minimum_etfs).sum() / opening_values[0]
            turnover_exception = bool(minimum_turnover > self.turnover_limit + 1e-12)
            fraction = 0.0 if turnover_exception else max(
                0.0, (self.turnover_limit - minimum_turnover) / (turnover[0] - minimum_turnover)
            )
            # 체결 금액을 보간해 거래비용과 두 상한을 함께 유지한다.
            allocations[0] = minimum + fraction * (allocations[0] - minimum)
            targets[0] = allocations[0] / allocations[0].sum()

        traded = np.abs(allocations[:, :6] - self.asset_values[:, :6]).sum(axis=1)
        costs = self.transaction_cost * traded
        turnover = traded / opening_values
        self.asset_values = allocations

        # 매매 후에는 추가 거래 없이 일별 수정종가로 평가한다.
        previous_prices = self.opens[trade_row]
        for close in self.closes[trade_row:end_row + 1]:
            self.asset_values[:, :6] *= close / previous_prices
            previous_prices = close

        current_values = self.asset_values.sum(axis=1)
        log_returns = np.log(current_values / previous_values)
        reward = float(log_returns[0] - log_returns[1])
        terminated = self.week == len(self.week_rows) - 1
        info = {
            "decision_date": self.dates[decision_row],
            "trade_date": self.dates[trade_row],
            "end_date": self.dates[end_row],
            "target_weights": targets[0].copy(),
            "transaction_cost": float(costs[0]),
            "benchmark_transaction_cost": float(costs[1]),
            "turnover": float(turnover[0]),
            "benchmark_turnover": float(turnover[1]),
            "turnover_exception": turnover_exception,
            "ppo_value": float(current_values[0]),
            "benchmark_value": float(current_values[1]),
            "ppo_return": float(current_values[0] / self.initial_cash - 1),
            "benchmark_return": float(current_values[1] / self.initial_cash - 1),
        }
        return self._get_observation(), reward, terminated, False, info
