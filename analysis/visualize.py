import base64
import json
from pathlib import Path
import pickletools
import re
import zipfile

import matplotlib
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "modeling" / "models"
OUTPUT_DIR = ROOT / "analysis" / "results" / "modeling"
SEEDS = [42, 123, 202]
TICKERS = ["QQQ", "SPY", "SCHD", "SHY", "IEF", "TLT"]
ASSETS = TICKERS + ["CASH"]
WEIGHTS = [f"{asset}_weight" for asset in ASSETS]
TARGETS = [f"{asset}_target_weight" for asset in ASSETS]
LIMITS = {"v1": None, "v2": None, "v3": None, "v4": None,
          "v5": 0.3, "v6": 0.5, "v7": 0.5, "v8": 0.5}
VERSION_COLORS = dict(zip(LIMITS, [
    "#9c9c9c", "#f28e2b", "#4e79a7", "#59a14f",
    "#76b7b2", "#b07aa1", "#c49a00", "#e15759",
]))
ASSET_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#76b7b2",
                "#b07aa1", "#c49a00", "#9c9c9c"]
SEED_COLORS = ["#4e79a7", "#f28e2b", "#59a14f"]
METRICS = ["cumulative_return", "excess_return", "cagr", "sharpe",
           "annualized_volatility", "mdd", "transaction_cost", "turnover"]


def performance(history, benchmark_return):
    nav = history["portfolio_value"]
    returns = nav.pct_change(fill_method=None).iloc[1:]
    total = nav.iloc[-1] / nav.iloc[0] - 1
    return {
        "cumulative_return": total,
        "excess_return": total - benchmark_return,
        "cagr": (1 + total) ** (365.25 / (nav.index[-1] - nav.index[0]).days) - 1,
        "sharpe": np.sqrt(252) * returns.mean() / returns.std(ddof=1),
        "annualized_volatility": np.sqrt(252) * returns.std(ddof=1),
        "mdd": (nav / nav.cummax() - 1).min(),
        "transaction_cost": history["transaction_cost"].sum(),
        "turnover": history["turnover"].sum() / (nav.index.to_period("W-FRI").nunique() - 1),
    }


def audit_history(history, prices, limit):
    nav = history["portfolio_value"]
    weights = history[WEIGHTS].set_axis(ASSETS, axis=1)
    rebalances = history.loc[history["decision_date"].notna()]
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-10)
    np.testing.assert_allclose(rebalances[TARGETS].sum(axis=1), 1, atol=1e-10)
    assert rebalances[TARGETS[:6]].to_numpy().max() <= 0.4 + 1e-10
    np.testing.assert_allclose(history["daily_return"].iloc[1:],
                               nav.pct_change(fill_method=None).iloc[1:], atol=1e-12)

    close = prices.loc[history.index, [f"{asset}_close" for asset in TICKERS]].set_axis(TICKERS, axis=1)
    opens = prices.loc[history.index, [f"{asset}_open" for asset in TICKERS]].set_axis(TICKERS, axis=1)
    balances = weights.mul(nav, axis=0)
    before_open = balances[TICKERS].shift(1) * opens / close.shift(1)
    after_open = balances[TICKERS] * opens / close
    opening_nav = before_open.sum(axis=1) + balances["CASH"].shift(1)
    trade_dates = rebalances.index
    traded = (after_open - before_open).loc[trade_dates]
    fees = traded.abs() * 0.001
    np.testing.assert_allclose(fees.sum(axis=1), rebalances["transaction_cost"], atol=1e-8)
    np.testing.assert_allclose(traded.abs().sum(axis=1) / opening_nav.loc[trade_dates],
                               rebalances["turnover"], atol=1e-10)
    actual_targets = pd.concat([after_open, balances[["CASH"]]], axis=1).loc[trade_dates]
    actual_targets = actual_targets.div(actual_targets.sum(axis=1), axis=0)
    np.testing.assert_allclose(actual_targets, rebalances[TARGETS], atol=1e-10)
    if limit is not None:
        over = rebalances["turnover"].iloc[1:] > limit + 1e-10
        assert not (over & ~rebalances["turnover_exception"].iloc[1:].eq(True)).any()

    # 매매일 손익은 기존 보유분의 야간 손익과 체결 후 보유분의 장중 손익으로 나눈다.
    gains = balances[TICKERS].diff()
    gains.loc[trade_dates] = (
        before_open - balances[TICKERS].shift(1) + balances[TICKERS] - after_open
    ).loc[trade_dates]
    residual = (gains.sum(axis=1) - history["transaction_cost"] - nav.diff()).iloc[1:]
    assert residual.abs().max() < 1e-7
    return gains.sum().reindex(ASSETS, fill_value=0), fees.sum().reindex(ASSETS, fill_value=0), residual.abs().max()


def save_figure(figure, name, note=""):
    if note:
        figure.text(0.5, -0.01, note, ha="center", fontsize=10)
    figure.savefig(OUTPUT_DIR / name, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def metric_bars(axis, experiments, metric, title, seed_lines=False):
    experiments = [name for name in experiments if name in means.index]
    axis.set_title(title)
    if not experiments:
        axis.text(0.5, 0.5, "Validated results unavailable", ha="center", transform=axis.transAxes)
        return
    values = means.loc[experiments, metric]
    errors = deviations.loc[experiments, metric]
    positions = np.arange(len(experiments))
    colors = [VERSION_COLORS[name.split()[0].lower()] for name in experiments]
    axis.bar(positions, values, color=colors, alpha=0.65, width=0.6)
    available = errors.notna().to_numpy()
    axis.errorbar(positions[available], values.iloc[available], yerr=errors.iloc[available],
                  fmt="none", ecolor="0.2", capsize=5)
    if seed_lines:
        for seed, color in zip(SEEDS, SEED_COLORS):
            samples = validation.loc[validation["seed"].eq(seed)].set_index("experiment")
            axis.plot(positions, samples.reindex(experiments)[metric], "o-", color=color,
                      linewidth=1, markersize=5, label=f"Seed {seed}")
        axis.legend(fontsize=9)
    for position, name in enumerate(experiments):
        count = int(means.loc[name, "seed_count"])
        if count != 3:
            axis.annotate(f"n={count}", (position, values.iloc[position]), xytext=(0, 6),
                          textcoords="offset points", ha="center", fontsize=9)
    axis.set_xticks(positions, [name.replace(" ", "\n") for name in experiments])
    if metric != "transaction_cost":
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="x", visible=False)
    axis.axhline(0, color="0.4", linewidth=0.7)


def learning_curves(axes, versions, steps):
    for axis, column, title in zip(axes,
            ["train_episode_reward_mean", "validation_reward"],
            ["Train Episode Reward", "Validation Excess Log Return"]):
        for version, style in zip(versions, ["-", "--"]):
            for seed, color in zip(SEEDS, SEED_COLORS):
                key = (version, steps, seed)
                if key not in logs:
                    continue
                history = logs[key]
                best = history.loc[history["validation_reward"].idxmax()]
                axis.plot(history["timesteps"] / 1000, history[column], color=color,
                          linestyle=style, linewidth=1.2, label=f"{version.upper()} / {seed}")
                axis.scatter(best["timesteps"] / 1000, best[column], color=color,
                             marker="*", s=110, edgecolor="black", linewidth=0.5, zorder=4)
        axis.set(title=title, xlabel="Training Steps (thousands)", ylabel="Reward")
        axis.legend(ncol=2, fontsize=8)


if __name__ == "__main__":
    prices = {split: pd.read_csv(ROOT / "data" / f"{split}.csv", index_col="date", parse_dates=["date"])
              for split in ["validation", "test"]}
    logs, histories, benchmarks, benchmark_sources, settings = {}, {}, {}, {}, {}
    evaluations, benchmark_metrics = {}, {}
    records, attribution, notes = [], [], []
    validated_validation = set()
    archived_settings = json.loads((MODELS_DIR / "experiment_settings.json").read_text())["experiments"]
    for path in sorted(MODELS_DIR.rglob("training_history.csv")):
        match = re.fullmatch(r"(?:(v[1-8])_)?seed_(\d+)_(\d+)", path.parent.name)
        if not match:
            continue
        version, seed, steps = match.group(1) or "v1", int(match.group(2)), int(match.group(3))
        key = (version, steps, seed)
        if key in logs:
            raise ValueError(f"중복 실험: {path.parent.name}")
        model_path = path.parent / "best_model.zip"
        if not model_path.is_file() and path.parent.name not in archived_settings:
            notes.append(f"Missing model metadata: {model_path.relative_to(ROOT)}")
            continue
        history = pd.read_csv(path)
        best = history.loc[history["validation_reward"].idxmax()]
        completed = int(history["timesteps"].iloc[-1])
        budget_verified = completed >= steps
        source_note = ""
        if not budget_verified:
            source_note = f"Training log ends at {completed:,}; requested budget completion unverified"
            notes.append(f"{path.parent.name}: {source_note}")
        missing_rewards = history[["train_episode_reward_mean", "validation_reward"]].isna().sum()
        if missing_rewards.any():
            notes.append(f"{path.parent.name}: missing rewards {missing_rewards[missing_rewards.gt(0)].to_dict()}")
        if model_path.is_file():
            with zipfile.ZipFile(model_path) as archive:
                metadata = json.loads(archive.read("data"))
        else:
            metadata = archived_settings[path.parent.name]["model_metadata"]
        assert metadata["num_timesteps"] == best["timesteps"]
        assert metadata["seed"] == seed
        config = {name: metadata[name] for name in [
            "learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef",
        ]}
        config["net_arch"] = str(metadata["policy_kwargs"]["net_arch"])
        # 상수 Clip 스케줄의 숫자만 읽고 직렬화된 함수를 실행하지 않는다.
        clip = metadata["clip_range"]
        if isinstance(clip, dict):
            serialized = base64.b64decode(clip[":serialized:"])
            constants = {value for opcode, value, _ in pickletools.genops(serialized)
                         if opcode.name == "BINFLOAT"}
            clip = next(iter(constants)) if b"constant_fn" in serialized and len(constants) == 1 else np.nan
        config.update(clip_range=clip, etf_target_cap=np.nan if version == "v1" else 0.4,
                      turnover_limit=LIMITS[version], transaction_cost_rate=0.001)
        settings[key] = config
        logs[key] = history
        common = {
            "version": version.upper(), "timesteps": steps, "experiment": f"{version.upper()} {steps // 1000}k",
            "seed": seed, "row_type": "seed", "seed_count": 1,
            "comparison_group": "legacy_split" if version == "v1" else "train_2012_2022_val_2023_2024",
            "training_steps_completed": completed, "training_budget_verified": budget_verified,
            "best_step": int(best["timesteps"]), "best_train_reward": best["train_episode_reward_mean"],
            "best_validation_reward": best["validation_reward"], "checkpoint_step_matches": True,
            "training_source": str(path.relative_to(ROOT)), "notes": source_note, **config,
        }
        if version == "v1":
            benchmark_return = best["validation_benchmark_cumulative_return"]
            records.append({**common, "split": "validation", "source_status": "training_record_only",
                            "cumulative_return": best["validation_ppo_cumulative_return"],
                            "excess_return": best["validation_ppo_cumulative_return"] - benchmark_return,
                            "benchmark_return": benchmark_return,
                            "notes": "Different data split; evaluation CSV and investment history unavailable"})
            continue

        evaluation_dir = MODELS_DIR / f"{version}_evaluation" / str(steps)
        for split in ["validation", "test"]:
            if split == "test" and (version not in ["v3", "v6"] or steps != 200000):
                continue
            if split == "test" and key not in validated_validation:
                notes.append(f"{version.upper()} / {seed}: Test excluded without verified Validation")
                continue
            report_path = evaluation_dir / split / "evaluation.csv"
            benchmark_path = evaluation_dir / split / "benchmark_history.csv"
            if version == "v2" and steps == 50000:
                report_path = evaluation_dir / "v2_50000_evaluation.csv"
                benchmark_path = evaluation_dir / "v2_50000_validation_benchmark_history.csv"
            if not benchmark_path.is_file():
                benchmark_path = MODELS_DIR / "benchmarks" / f"{split}.csv"
            investment_path = path.parent / f"{split}_investment_history.csv"
            missing = [item for item in [report_path, benchmark_path, investment_path] if not item.is_file()]
            if missing:
                notes.extend(f"Missing source: {item.relative_to(ROOT)}" for item in missing)
                continue
            saved = pd.read_csv(investment_path, index_col="date", parse_dates=["date"])
            if report_path not in evaluations:
                report = pd.read_csv(report_path).set_index("strategy")
                benchmark_data = pd.read_csv(benchmark_path, index_col="date", parse_dates=["date"])
                benchmark_return = report.loc["weekly_equal_weight", "cumulative_return"]
                for name, group in benchmark_data.groupby("strategy"):
                    benchmark_history = group.drop(columns="strategy")
                    measured_benchmark = performance(benchmark_history, benchmark_return)
                    np.testing.assert_allclose(list(measured_benchmark.values()),
                                               report.loc[name, METRICS].to_numpy(dtype=float), rtol=1e-8, atol=1e-8)
                    if (split, name) in benchmarks:
                        prior = benchmarks[(split, name)]
                        assert prior.index.equals(benchmark_history.index)
                        np.testing.assert_allclose(prior[["portfolio_value", "daily_return"] + WEIGHTS],
                                                   benchmark_history[["portfolio_value", "daily_return"] + WEIGHTS], atol=1e-8)
                    benchmarks[(split, name)] = benchmark_history
                    benchmark_metrics[(split, name)] = measured_benchmark
                    benchmark_sources[(split, name)] = str(benchmark_path.relative_to(ROOT))
                evaluations[report_path] = report
            report = evaluations[report_path]
            benchmark_return = report.loc["weekly_equal_weight", "cumulative_return"]
            benchmark_history = benchmarks[(split, "weekly_equal_weight")]
            assert saved.index.equals(benchmark_history.index)
            assert saved["portfolio_value"].iloc[0] == benchmark_history["portfolio_value"].iloc[0]
            measured = performance(saved, benchmark_return)
            np.testing.assert_allclose(list(measured.values()), report.loc[f"PPO_seed_{seed}", METRICS].to_numpy(dtype=float),
                                       rtol=1e-8, atol=1e-8)
            assert report.loc[f"PPO_seed_{seed}", "dataset"] == split
            assert report.loc[f"PPO_seed_{seed}", "start_date"] == saved.index[0].strftime("%Y-%m-%d")
            assert report.loc[f"PPO_seed_{seed}", "end_date"] == saved.index[-1].strftime("%Y-%m-%d")
            if split == "validation":
                np.testing.assert_allclose(
                    [measured["cumulative_return"], np.log1p(measured["cumulative_return"]) - np.log1p(benchmark_return), benchmark_return],
                    best[["validation_ppo_cumulative_return", "validation_reward", "validation_benchmark_cumulative_return"]],
                    rtol=1e-8, atol=1e-10,
                )
            gross, fees, residual = audit_history(saved, prices[split], LIMITS[version])
            if split == "validation":
                validated_validation.add(key)
            rebalances = saved.loc[saved["decision_date"].notna()]
            records.append({**common, **measured, "split": split, "source_status": "validated_saved_results",
                            "validation_matches_training": True, "benchmark_return": benchmark_return,
                            "start_date": saved.index[0].strftime("%Y-%m-%d"),
                            "end_date": saved.index[-1].strftime("%Y-%m-%d"),
                            "initial_nav": saved["portfolio_value"].iloc[0],
                            "weekly_turnover_ex_entry": rebalances["turnover"].iloc[1:].mean(),
                            "max_turnover_ex_entry": rebalances["turnover"].iloc[1:].max(),
                            "turnover_exceptions": rebalances.get("turnover_exception", pd.Series(dtype=bool)).sum(),
                            "reconciliation_max_error": residual,
                            "evaluation_source": str(report_path.relative_to(ROOT)),
                            "investment_source": str(investment_path.relative_to(ROOT))})
            histories[(version, steps, seed, split)] = saved
            if version in ["v3", "v6"] and steps == 200000:
                initial = saved["portfolio_value"].iloc[0]
                for asset, average_weight in zip(ASSETS, saved[WEIGHTS].iloc[1:].mean()):
                    attribution.append({"version": version.upper(), "seed": seed, "split": split, "asset": asset,
                                        "average_weight": average_weight, "gross_pnl": gross[asset],
                                        "transaction_cost": fees[asset], "net_pnl": gross[asset] - fees[asset],
                                        "gross_return_contribution": gross[asset] / initial,
                                        "fee_return_contribution": -fees[asset] / initial,
                                        "net_return_contribution": (gross[asset] - fees[asset]) / initial,
                                        "initial_nav": initial, "reconciliation_max_error": residual})

    seeds = pd.DataFrame(records)
    for (experiment, split), group in seeds.groupby(["experiment", "split"], sort=False):
        count = len(group)
        if count != 3:
            notes.append(f"{experiment} / {split}: n={count}; three seeds unavailable")
        mean = group[METRICS].mean()
        std = group[METRICS].std(ddof=1)
        margin = t.ppf(0.975, count - 1) * std / np.sqrt(count) if count > 1 else std
        context = group.iloc[0].drop(labels=METRICS).to_dict()
        for name in ["seed", "best_step", "best_train_reward", "best_validation_reward", "training_source",
                     "evaluation_source", "investment_source", "weekly_turnover_ex_entry", "max_turnover_ex_entry"]:
            context[name] = np.nan
        context["training_steps_completed"] = np.nan
        context["training_steps_recorded_min"] = group["training_steps_completed"].min()
        context["training_steps_recorded_max"] = group["training_steps_completed"].max()
        context["training_budget_verified"] = bool(group["training_budget_verified"].all())
        context["reconciliation_max_error"] = group["reconciliation_max_error"].max()
        context["turnover_exceptions"] = group["turnover_exceptions"].sum(min_count=1)
        context["notes"] = "; ".join(group["notes"].dropna().loc[lambda values: values.ne("")].unique())
        for label, values in [("mean", mean), ("std", std), ("ci95_lower", mean - margin), ("ci95_upper", mean + margin)]:
            records.append({**context, **values.to_dict(), "row_type": label, "seed_count": count})
    for (split, name), saved in benchmarks.items():
        records.append({"experiment": name, "version": "Benchmark", "split": split,
                        "row_type": "benchmark", "source_status": "validated_saved_results",
                        "start_date": saved.index[0].strftime("%Y-%m-%d"),
                        "end_date": saved.index[-1].strftime("%Y-%m-%d"),
                        "initial_nav": saved["portfolio_value"].iloc[0],
                        "investment_source": benchmark_sources[(split, name)],
                        **benchmark_metrics[(split, name)]})
    summary = pd.DataFrame(records)
    contributions = pd.DataFrame(attribution)
    validation = seeds.loc[seeds["split"].eq("validation")]
    means = summary.loc[summary["split"].eq("validation") & summary["row_type"].eq("mean")].set_index("experiment").sort_values(["version", "timesteps"])
    deviations = summary.loc[summary["split"].eq("validation") & summary["row_type"].eq("std")].set_index("experiment")
    final_keys = [(version, 200000, seed, split) for version in ["v3", "v6"]
                  for seed in SEEDS for split in ["validation", "test"]]
    final_complete = all(key in histories for key in final_keys)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "experiment_summary.csv", index=False)
    contributions.to_csv(OUTPUT_DIR / "investment_attribution.csv", index=False)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "figure.titlesize": 17,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2, "axes.axisbelow": True,
                         "savefig.facecolor": "white"})
    baseline = benchmarks[("validation", "weekly_equal_weight")]["portfolio_value"]
    benchmark_return = baseline.iloc[-1] / baseline.iloc[0] - 1

    figure, axes = plt.subplots(2, 2, figsize=(16, 9), layout="constrained")
    figure.suptitle("Training Budget and Learning Rate | Validation")
    metric_bars(axes[0, 0], ["V2 50k", "V2 100k", "V2 200k"], "cumulative_return", "V2 Training Budget: Mean Return +/- SD")
    metric_bars(axes[0, 1], ["V2 100k", "V3 100k"], "cumulative_return", "Learning Rate: 0.0003 vs 0.0001", seed_lines=True)
    for axis in axes[0]:
        axis.axhline(benchmark_return, color="0.3", linestyle=":", label="Weekly Equal Weight")
        axis.legend(loc="lower left", fontsize=9)
    learning_curves(axes[1], ["v2", "v3"], 100000)
    save_figure(figure, "01_training_and_learning_rate.png", "Stars: best Validation checkpoints. Separate reward scales. V2 100k / Seed 42 log ends at 15,360; budget completion unverified.")

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    figure.suptitle("Network Architecture | V3 [64, 64] vs V4 [32, 32] | 100k")
    for axis, metric, title in zip(axes, ["cumulative_return", "turnover", "transaction_cost"],
            ["Validation Return: Mean +/- SD", "Weekly Turnover: Mean +/- SD", "Transaction Cost: Mean +/- SD"]):
        metric_bars(axis, ["V3 100k", "V4 100k"], metric, title, seed_lines=metric == "cumulative_return")
    save_figure(figure, "02_network_architecture.png", "Turnover includes the initial purchase. Initial NAV = 100,000; cost is in NAV currency units.")

    figure, axes = plt.subplots(2, 2, figsize=(14, 8.5), layout="constrained")
    figure.suptitle("Turnover Constraints | V3: None, V5: 30%, V6: 50% | 200k")
    experiments = ["V3 200k", "V5 200k", "V6 200k"]
    for axis, metric, title in zip(axes.flat, ["cumulative_return", "turnover", "transaction_cost"],
            ["Validation Return: Mean +/- SD", "Weekly Turnover: Mean +/- SD", "Transaction Cost: Mean +/- SD"]):
        metric_bars(axis, experiments, metric, title)
    axis = axes[1, 1]
    for name in experiments:
        if name in means.index:
            row = means.loc[name]
            axis.scatter(row["turnover"], row["cumulative_return"], s=row["transaction_cost"] / 8,
                         color=VERSION_COLORS[name.split()[0].lower()], alpha=0.75)
            axis.annotate(name, (row["turnover"], row["cumulative_return"]), xytext=(10, 0), textcoords="offset points")
    axis.margins(0.35)
    axis.set(title="Return / Trading Efficiency", xlabel="Mean Weekly Turnover", ylabel="Mean Validation Return")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(figure, "03_turnover_tradeoff.png", "Error bars: seed SD (n=3). Bubble area: transaction cost. Weekly turnover includes initial entry.")

    figure, axes = plt.subplots(2, 2, figsize=(16, 9), layout="constrained")
    figure.suptitle("Additional Hyperparameter Changes | 200k | Validation")
    metric_bars(axes[0, 0], ["V6 200k", "V7 200k", "V8 200k"], "cumulative_return", "Seed Returns and Mean +/- SD", seed_lines=True)
    axes[0, 1].axis("off")
    params = ["gamma", "gae_lambda", "batch_size", "learning_rate", "net_arch"]
    table = [[name] + [str(settings[(version, 200000, 42)][name]) if (version, 200000, 42) in settings else "Missing"
                        for version in ["v6", "v7", "v8"]] for name in params]
    table = axes[0, 1].table(cellText=table, colLabels=["Parameter", "V6", "V7", "V8"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    axes[0, 1].set_title("Settings Read from Saved Model Metadata")
    learning_curves(axes[1], ["v6", "v8"], 200000)
    save_figure(figure, "04_hyperparameter_changes.png", "Stars: best Validation checkpoints. V8 changes both GAE lambda and batch size; their effects are not isolated.")

    figure, axes = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [3, 1]}, layout="constrained")
    current = [name for name in means.index if not name.startswith("V1 ")]
    legacy = [name for name in means.index if name.startswith("V1 ")]
    metric_bars(axes[0], current, "cumulative_return", "V2-V8 Validation: Mean +/- Seed SD")
    axes[0].axhline(benchmark_return, color="black", linestyle="--", label=f"Weekly Equal Weight: {benchmark_return:.2%}")
    axes[0].legend(fontsize=10)
    metric_bars(axes[1], legacy, "cumulative_return", "V1 Legacy Split: Not Comparable")
    if legacy:
        legacy_benchmark = means.loc[legacy[0], "benchmark_return"]
        axes[1].axhline(legacy_benchmark, color="0.3", linestyle=":", label="Legacy Equal Weight")
        axes[1].legend(fontsize=9)
    save_figure(figure, "05_validation_overview.png", "V1: different split; V1 50k: n=1, no SD. V2 100k / Seed 42: training log ends at 15,360; full budget unverified.")

    if final_complete:
        figure = plt.figure(figsize=(18, 12), layout="constrained")
        grid = figure.add_gridspec(3, 2, height_ratios=[1.2, 0.8, 1.2])
        nav_axis, dd_axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
        table_axis = figure.add_subplot(grid[1, :])
        ci_axis, change_axis = figure.add_subplot(grid[2, 0]), figure.add_subplot(grid[2, 1])
        figure.suptitle("Final Test Comparison | V3 200k vs V6 200k")
        display_metrics = []
        baseline = benchmarks[("test", "weekly_equal_weight")]["portfolio_value"]
        for version in ["v3", "v6"]:
            normalized = pd.concat([
                histories[(version, 200000, seed, "test")]["portfolio_value"].pipe(lambda nav: nav / nav.iloc[0])
                for seed in SEEDS
            ], axis=1)
            assert normalized.notna().all().all()
            nav = normalized.mean(axis=1)
            color = VERSION_COLORS[version]
            nav_axis.plot(nav.index, nav - 1, color=color, linewidth=2, label=f"{version.upper()} Mean NAV")
            dd_axis.plot(nav.index, nav / nav.cummax() - 1, color=color, linewidth=2, label=version.upper())
            group = seeds.loc[seeds["version"].eq(version.upper()) & seeds["timesteps"].eq(200000) & seeds["split"].eq("test")]
            display_metrics.append((f"{version.upper()} (seed mean)", group[METRICS].mean()))
        for name, label, color, style in [("weekly_equal_weight", "Weekly Equal Weight", "#333333", "--"),
                                           ("buy_and_hold", "Buy & Hold", "#888888", ":")]:
            saved = benchmarks[("test", name)]
            nav = saved["portfolio_value"] / saved["portfolio_value"].iloc[0]
            nav_axis.plot(nav.index, nav - 1, color=color, linestyle=style, label=label)
            dd_axis.plot(nav.index, nav / nav.cummax() - 1, color=color, linestyle=style, label=label)
            display_metrics.append((label, pd.Series(benchmark_metrics[("test", name)])))
        for axis, title in [(nav_axis, "Daily Cumulative Return: Mean Normalized NAV"), (dd_axis, "Drawdown of Mean NAV")]:
            axis.set_title(title)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            locator = AutoDateLocator(minticks=4, maxticks=6)
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
            axis.set_xlim(baseline.index[0], baseline.index[-1])
            axis.legend(fontsize=9)
        table_axis.axis("off")
        table_columns = ["cumulative_return", "cagr", "sharpe", "mdd", "annualized_volatility", "transaction_cost", "turnover"]
        rows = [[label] + [f"{row[column]:,.1f}" if column == "transaction_cost" else
                          f"{row[column]:.2f}" if column == "sharpe" else f"{row[column]:.2%}"
                          for column in table_columns] for label, row in display_metrics]
        table = table_axis.table(cellText=rows, colLabels=["Strategy", "Return", "CAGR", "Sharpe", "MDD", "Annual Vol.", "Cost", "Turnover"],
                                 colWidths=[0.22] + [0.11] * 7, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.9)
        table_axis.set_title("Metrics: Seed Means for PPO (MDD / Sharpe Differ from Metrics of the Mean NAV Curve)", fontsize=12)

        for offset, version in enumerate(["v3", "v6"]):
            group = seeds.loc[seeds["version"].eq(version.upper()) & seeds["timesteps"].eq(200000) & seeds["split"].eq("test")].set_index("seed").loc[SEEDS]
            excess = group["excess_return"]
            positions = np.arange(3) + offset * 5
            ci_axis.scatter(positions, excess, color=VERSION_COLORS[version], s=45)
            margin = t.ppf(0.975, 2) * excess.std(ddof=1) / np.sqrt(3)
            ci_axis.errorbar(offset * 5 + 3, excess.mean(), yerr=margin, fmt="D",
                             color=VERSION_COLORS[version], capsize=7, label=f"{version.upper()} Mean / CI")
            values = []
            for split in ["validation", "test"]:
                points = seeds.loc[seeds["version"].eq(version.upper()) & seeds["timesteps"].eq(200000) & seeds["split"].eq(split)].set_index("seed").loc[SEEDS, "excess_return"]
                values.append(points)
            for seed in SEEDS:
                change_axis.plot([0, 1], [values[0].loc[seed], values[1].loc[seed]], color=VERSION_COLORS[version], alpha=0.25)
            change_axis.errorbar([0, 1], [value.mean() for value in values], yerr=[value.std(ddof=1) for value in values],
                                 color=VERSION_COLORS[version], marker="o", linewidth=2, capsize=5, label=version.upper())
        ci_axis.set_xticks([0, 1, 2, 3, 5, 6, 7, 8], [f"{version}\n{label}" for version in ["V3", "V6"] for label in ["S42", "S123", "S202", "Mean"]])
        ci_axis.set_title("Test Excess Return: Seeds and Mean with 95% t CI")
        change_axis.set(title="Excess Return: Validation to Test (Mean +/- SD)", xticks=[0, 1], xticklabels=["Validation", "Test"])
        for axis in [ci_axis, change_axis]:
            axis.axhline(0, color="0.3", linestyle=":")
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.legend(fontsize=9)
        save_figure(figure, "06_final_test_performance.png", "CAGR: calendar days; volatility / Sharpe: 252 days, risk-free rate 0%. CI: three seeds, df=2. Turnover includes entry.")

        labels = [f"{version.upper()}\nS{seed}" for version in ["v3", "v6"] for seed in SEEDS]
        figure, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained")
        figure.suptitle("Final Model Investment Policies | Daily Actual Holdings")
        for row, split in enumerate(["validation", "test"]):
            allocation = contributions.loc[contributions["split"].eq(split)].pivot(index=["version", "seed"], columns="asset", values="average_weight").loc[
                [(version.upper(), seed) for version in ["v3", "v6"] for seed in SEEDS], ASSETS]
            heatmap = axes[row, 0].imshow(allocation, vmin=0, vmax=0.4, cmap="Blues", aspect="auto")
            axes[row, 0].set(xticks=range(7), xticklabels=ASSETS, yticks=range(6), yticklabels=[label.replace("\n", " ") for label in labels],
                             title=f"{split.title()}: Average Holding Weights")
            axes[row, 0].grid(False)
            for y in range(6):
                for x in range(7):
                    value = allocation.iloc[y, x]
                    axes[row, 0].text(x, y, f"{value:.0%}", ha="center", va="center", fontsize=10,
                                      color="white" if value > 0.22 else "black")
            groups = pd.DataFrame({"Equity": allocation[TICKERS[:3]].sum(axis=1),
                                   "Bonds": allocation[TICKERS[3:]].sum(axis=1), "Cash": allocation["CASH"]})
            bottom = np.zeros(6)
            for name, color in zip(groups, ["#59a14f", "#4e79a7", "#9c9c9c"]):
                axes[row, 1].bar(range(6), groups[name], bottom=bottom, color=color, label=name)
                bottom += groups[name].to_numpy()
            axes[row, 1].set(title=f"{split.title()}: Equity / Bonds / Cash", xticks=range(6), xticklabels=labels, ylim=(0, 1))
            axes[row, 1].yaxis.set_major_formatter(PercentFormatter(1))
            axes[row, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
            distributions = [histories[(version, 200000, seed, split)].loc[
                lambda frame: frame["decision_date"].notna(), "turnover"].iloc[1:].to_numpy()
                for version in ["v3", "v6"] for seed in SEEDS]
            boxes = axes[row, 2].boxplot(distributions, tick_labels=labels, patch_artist=True,
                                         flierprops={"markersize": 3}, medianprops={"color": "black"})
            for box, version in zip(boxes["boxes"], ["v3"] * 3 + ["v6"] * 3):
                box.set_facecolor(VERSION_COLORS[version])
                box.set_alpha(0.6)
            axes[row, 2].axhline(0.5, color=VERSION_COLORS["v6"], linestyle=":", label="V6 50% limit")
            axes[row, 2].set_title(f"{split.title()}: Actual Weekly Turnover")
            axes[row, 2].yaxis.set_major_formatter(PercentFormatter(1))
            axes[row, 2].legend(fontsize=9)
        figure.colorbar(heatmap, ax=axes[:, 0], shrink=0.6, format=PercentFormatter(1))
        save_figure(figure, "07_investment_policies.png", "Holding averages exclude initial all-cash observation. Turnover distributions exclude the initial purchase.")

        figure, axes = plt.subplots(1, 2, figsize=(17, 6), layout="constrained")
        figure.suptitle("Exact Return Attribution | Actual Holdings, Adjusted Prices and Executed Trades")
        for axis, split in zip(axes, ["validation", "test"]):
            rows = contributions.loc[contributions["split"].eq(split)]
            gross = rows.pivot(index=["version", "seed"], columns="asset", values="gross_return_contribution").loc[
                [(version.upper(), seed) for version in ["v3", "v6"] for seed in SEEDS], ASSETS]
            gross["Costs"] = rows.groupby(["version", "seed"])["fee_return_contribution"].sum()
            positive, negative = np.zeros(6), np.zeros(6)
            for asset, color in zip(gross, ASSET_COLORS + ["#333333"]):
                values = gross[asset].to_numpy()
                axis.bar(range(6), values, bottom=np.where(values >= 0, positive, negative), color=color, label=asset)
                positive += np.maximum(values, 0)
                negative += np.minimum(values, 0)
            axis.scatter(range(6), gross.sum(axis=1), color="black", marker="D", s=30, label="Net Return", zorder=4)
            axis.set(title=split.title(), xticks=range(6), xticklabels=labels, ylabel="Contribution to Initial NAV")
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.axhline(0, color="0.4", linewidth=0.8)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=9, fontsize=10, frameon=False)
        save_figure(figure, "08_return_attribution.png", "P&L / initial NAV captures compounding through actual position sizes. Fees shown separately; dividends embedded in adjusted prices.")
    else:
        notes.append("Final model sources incomplete: Test performance and investment policy figures skipped")

    print(means[["cumulative_return", "turnover", "transaction_cost", "seed_count"]].round(4).to_string())
    corrected = validation.loc[validation["version"].isin(["V5", "V6", "V7", "V8"])]
    print(f"V5-V8 Validation: {len(corrected)} verified seed results; checkpoint / reward / NAV / executed turnover match.")
    notes.append("V1: different split; evaluation CSV and investment history unavailable; only training-record returns shown")
    print("Missing / interpretation notes:")
    for note in notes:
        print(f"- {note}")
    print(f"Saved: {OUTPUT_DIR}")
