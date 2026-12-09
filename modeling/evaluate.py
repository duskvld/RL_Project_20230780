from argparse import ArgumentParser

import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import t
from stable_baselines3 import PPO

from environment import PortfolioEnv, TICKERS
from train import (
    MODELS_DIR, PROJECT_DIR, SEEDS, TOTAL_TIMESTEPS, VERSION,
)


ASSETS = TICKERS + ["CASH"]
TURNOVER_LIMITS = {
    "v1": None, "v2": None, "v3": None, "v4": None,
    "v5": 0.30, "v6": 0.50, "v7": 0.50, "v8": 0.50,
}


def summarize(nav, returns, weights, max_targets, cost, turnover, benchmark_return):
    cumulative_return = nav.iloc[-1] / nav.iloc[0] - 1
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    daily_std = returns.std(ddof=1)
    # CAGR은 달력일, Sharpe는 252거래일 및 무위험수익률 0% 기준이다.
    return {
        "cumulative_return": cumulative_return,
        "excess_return": cumulative_return - benchmark_return,
        "cagr": (1 + cumulative_return) ** (1 / years) - 1,
        "sharpe": np.sqrt(252) * returns.mean() / daily_std,
        "annualized_volatility": np.sqrt(252) * daily_std,
        "mdd": (nav / nav.cummax() - 1).min(),
        "transaction_cost": cost,
        "turnover": turnover,
        **{f"{asset}_average_weight": value for asset, value in zip(ASSETS, weights.mean(axis=0))},
        **{f"{asset}_max_target_weight": value for asset, value in zip(ASSETS, max_targets)},
    }


def investment_history(nav, weights, rebalances):
    history = pd.DataFrame(
        weights, index=nav.index, columns=[f"{asset}_weight" for asset in ASSETS]
    )
    history.insert(0, "daily_return", nav.pct_change().fillna(0.0))
    history.insert(0, "portfolio_value", nav)
    history.index.name = "date"
    history = history.join(rebalances)
    history["turnover_exception"] = history["turnover_exception"].eq(True)
    return history.fillna({"transaction_cost": 0.0, "turnover": 0.0})


def evaluate(split="validation", version=VERSION, total_timesteps=TOTAL_TIMESTEPS):
    end_date = {"train": "2022-12-31", "validation": "2024-12-31", "test": "2026-12-04"}[split]
    data = pd.read_csv(
        PROJECT_DIR / "data" / f"{split}.csv", index_col="date", parse_dates=True
    )
    target_columns = [f"{asset}_target_weight" for asset in ASSETS]
    evaluation_dir = MODELS_DIR / f"{version}_evaluation" / str(total_timesteps) / split
    figure = Figure(figsize=(12, 8.8))
    axes = figure.subplots(len(SEEDS), 1, sharex=True, sharey=True)
    records = []
    for seed, axis in zip(SEEDS, axes):
        model_dir = MODELS_DIR / version / f"{version}_seed_{seed}_{total_timesteps}"
        if not model_dir.is_dir():
            model_dir = MODELS_DIR / model_dir.name
        model = PPO.load(model_dir / "best_model.zip", device="cpu")
        env = PortfolioEnv(data, end_date, turnover_limit=TURNOVER_LIMITS[version])
        observation, _ = env.reset(seed=seed)
        dates = [env.dates[env.week_rows[0, 1]]]
        daily_assets = [env.asset_values.copy()]
        targets, turnovers, costs, exceptions = [], [], [], []
        episode_reward = 0.0
        done = False

        while not done:
            trade_row, end_row = env.week_rows[env.week + 1]
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            shares = env.asset_values[:, :6] / env.closes[end_row]

            # 주중 보유수량은 고정이므로 일별 종가 평가액을 복원할 수 있다.
            for row in range(trade_row, end_row + 1):
                values = env.asset_values.copy()
                values[:, :6] = shares * env.closes[row]
                daily_assets.append(values)
                dates.append(env.dates[row])

            # 회전율은 최초 매수를 포함한 ETF 매수·매도 합계 / 거래 전 총자산이다.
            turnovers.append([info["turnover"], info["benchmark_turnover"]])
            targets.append(info["target_weights"])
            costs.append([info["transaction_cost"], info["benchmark_transaction_cost"]])
            exceptions.append(info["turnover_exception"])

        if split == "validation":
            training_history = pd.read_csv(model_dir / "training_history.csv")
            best = training_history.loc[training_history["validation_reward"].idxmax()]
            np.testing.assert_allclose(
                [model.num_timesteps, episode_reward, info["ppo_return"]],
                best[["timesteps", "validation_reward", "validation_ppo_cumulative_return"]],
                rtol=1e-8, atol=1e-10,
                err_msg=f"Seed {seed}: Validation 학습 기록 불일치",
            )
            print(f"Seed {seed}: Validation 학습 기록 일치 ({info['ppo_return']:.4%})")

        daily_assets = np.array(daily_assets)
        wealth = daily_assets.sum(axis=2)
        actual_weights = daily_assets / wealth[:, :, None]
        axis.stackplot(
            dates, actual_weights[:, 0].T, labels=ASSETS,
            colors=["#4e79a7", "#f28e2b", "#59a14f", "#76b7b2", "#b07aa1", "#edc949", "#9c9c9c"],
        )
        axis.set(title=f"Seed {seed}", ylabel="Weight", ylim=(0, 1), xlim=(dates[0], dates[-1]))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
        turnovers = np.array(turnovers)
        costs = np.array(costs)
        benchmark_return = wealth[-1, 1] / env.initial_cash - 1
        rebalances = pd.DataFrame(
            targets, index=env.dates[env.week_rows[1:, 0]], columns=target_columns
        )
        rebalances.insert(0, "decision_date", env.dates[env.week_rows[:-1, 1]])
        rebalances["transaction_cost"] = costs[:, 0]
        rebalances["turnover"] = turnovers[:, 0]
        rebalances["turnover_exception"] = exceptions
        nav = pd.Series(wealth[:, 0], index=dates)
        history = investment_history(nav, actual_weights[:, 0], rebalances)
        history.to_csv(model_dir / f"{split}_investment_history.csv", date_format="%Y-%m-%d")
        records.append({
            "strategy": f"PPO_seed_{seed}",
            **summarize(
                nav, history["daily_return"].iloc[1:], actual_weights[1:, 0],
                np.max(targets, axis=0), costs[:, 0].sum(), turnovers[:, 0].mean(),
                benchmark_return,
            ),
        })
        if seed == SEEDS[0]:
            benchmark_rebalances = rebalances.copy()
            benchmark_rebalances[target_columns] = env.benchmark_weights
            benchmark_rebalances["transaction_cost"] = costs[:, 1]
            benchmark_rebalances["turnover"] = turnovers[:, 1]
            benchmark_rebalances["turnover_exception"] = False
            benchmark_nav = pd.Series(wealth[:, 1], index=dates)
            benchmark_history = investment_history(
                benchmark_nav, actual_weights[:, 1], benchmark_rebalances
            )
            benchmark_record = {
                "strategy": "weekly_equal_weight",
                **summarize(
                    benchmark_nav, benchmark_history["daily_return"].iloc[1:],
                    actual_weights[1:, 1], env.benchmark_weights,
                    costs[:, 1].sum(), turnovers[:, 1].mean(), benchmark_return,
                ),
            }
        env.close()

    seed_metrics = pd.DataFrame(records).drop(columns="strategy")
    records.append(benchmark_record)

    first_trade = env.week_rows[1, 0]
    last_close = env.week_rows[-1, 1]
    buy_value = env.initial_cash / (1 + env.transaction_cost)
    buy_assets = np.zeros((len(dates) - 1, 7))
    buy_assets[:, :6] = (
        env.closes[first_trade:last_close + 1]
        * (buy_value / 6 / env.opens[first_trade])
    )
    buy_wealth = np.r_[env.initial_cash, buy_assets.sum(axis=1)]
    buy_weights = np.vstack((np.r_[np.zeros(6), 1], buy_assets / buy_wealth[1:, None]))
    buy_rebalances = benchmark_rebalances.iloc[[0]].copy()
    buy_rebalances["transaction_cost"] = env.initial_cash - buy_value
    buy_rebalances["turnover"] = buy_value / env.initial_cash
    buy_nav = pd.Series(buy_wealth, index=dates)
    buy_history = investment_history(buy_nav, buy_weights, buy_rebalances)
    records.append({
        "strategy": "buy_and_hold",
        **summarize(
            buy_nav, buy_history["daily_return"].iloc[1:], buy_weights[1:],
            env.benchmark_weights, env.initial_cash - buy_value,
            buy_value / env.initial_cash / len(targets), benchmark_return,
        ),
    })
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    pd.concat((
        benchmark_history.assign(strategy="weekly_equal_weight"),
        buy_history.assign(strategy="buy_and_hold"),
    )).to_csv(
        evaluation_dir / "benchmark_history.csv",
        date_format="%Y-%m-%d",
    )

    mean = seed_metrics.mean()
    std = seed_metrics.std(ddof=1)
    margin = t.ppf(0.975, len(SEEDS) - 1) * std / np.sqrt(len(SEEDS))
    for label, values in (
        ("PPO_mean", mean), ("PPO_std", std),
        ("PPO_ci95_lower", mean - margin), ("PPO_ci95_upper", mean + margin),
    ):
        records.append({"strategy": label, **values.to_dict()})

    report = pd.DataFrame(records)
    report.insert(0, "dataset", split)
    report.insert(2, "start_date", dates[0].strftime("%Y-%m-%d"))
    report.insert(3, "end_date", dates[-1].strftime("%Y-%m-%d"))

    report.to_csv(evaluation_dir / "evaluation.csv", index=False)

    locator = AutoDateLocator(minticks=4, maxticks=8)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    axes[-1].set_xlabel("Date")
    figure.suptitle(f"{version} | {total_timesteps:,} steps | {split.title()} portfolio weights", y=0.98)
    figure.text(0.09, 0.93, f"{dates[0]:%Y-%m-%d} - {dates[-1]:%Y-%m-%d} | Daily closing weights")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.08, 0.91), ncol=7, frameon=False)
    figure.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.08, hspace=0.35)
    figure.savefig(evaluation_dir / "portfolio_weights.png", dpi=170)
    print(f"평가 결과 저장: {evaluation_dir}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--version", choices=TURNOVER_LIMITS, default=VERSION)
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    args = parser.parse_args()
    evaluate(args.split, args.version, args.timesteps)
