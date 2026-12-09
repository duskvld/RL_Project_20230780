from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from environment import PortfolioEnv


TOTAL_TIMESTEPS = 200_000
SEEDS = [42, 123, 202]
VALIDATION_INTERVAL = 5_120
PROGRESS_INTERVAL_SECONDS = 300
TRAIN_END = "2022-12-31"
VALIDATION_END = "2024-12-31"
VERSION = "v3"
TURNOVER_LIMIT = None
PPO_PARAMS = {
    "policy": "MlpPolicy",
    "n_steps": 128,
    "batch_size": 32,
    "n_epochs": 5,
    "policy_kwargs": {"net_arch": [64, 64]},
    "learning_rate": 0.0001,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "device": "cpu",
}
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "modeling" / "models"


def train(seed):
    train_data = pd.read_csv(
        PROJECT_DIR / "data" / "train.csv", index_col="date", parse_dates=True
    )
    validation_data = pd.read_csv(
        PROJECT_DIR / "data" / "validation.csv", index_col="date", parse_dates=True
    )
    train_env = PortfolioEnv(train_data, TRAIN_END, turnover_limit=TURNOVER_LIMIT)
    validation_env = PortfolioEnv(validation_data, VALIDATION_END, turnover_limit=TURNOVER_LIMIT)
    model = PPO(env=train_env, seed=seed, **PPO_PARAMS)
    runs_dir = PROJECT_DIR / "modeling" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(mkdtemp(prefix=f"{VERSION}_seed_{seed}_{TOTAL_TIMESTEPS}_", dir=runs_dir))
    best_reward = -np.inf
    history = []
    last_report = monotonic()
    train_turnover_exceptions = 0

    def report_progress(_locals, _globals):
        nonlocal last_report, train_turnover_exceptions
        train_turnover_exceptions += sum(info["turnover_exception"] for info in _locals["infos"])
        now = monotonic()
        if now - last_report >= PROGRESS_INTERVAL_SECONDS:
            progress = min(100.0, 100 * model.num_timesteps / TOTAL_TIMESTEPS)
            print(
                f"Seed {seed} 학습 진행: {progress:.1f}% "
                f"({model.num_timesteps:,}/{TOTAL_TIMESTEPS:,} Step)",
                flush=True,
            )
            last_report = now
        return True

    print(f"Seed {seed} 학습 시작: 0.0% (0/{TOTAL_TIMESTEPS:,} Step)", flush=True)
    print(f"학습 결과 저장: {model_dir}", flush=True)

    while model.num_timesteps < TOTAL_TIMESTEPS:
        # 같은 모델과 optimizer를 유지하며 업데이트가 끝난 후에만 평가한다.
        model.learn(
            total_timesteps=min(
                VALIDATION_INTERVAL, TOTAL_TIMESTEPS - model.num_timesteps
            ),
            reset_num_timesteps=False,
            log_interval=None,
            callback=report_progress,
        )

        observation, _ = validation_env.reset(seed=seed)
        validation_reward = 0.0
        validation_turnover_exceptions = 0
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = validation_env.step(action)
            validation_reward += reward
            validation_turnover_exceptions += info["turnover_exception"]
            done = terminated or truncated

        history.append({
            "timesteps": model.num_timesteps,
            "train_episode_reward_mean": float(np.mean([
                episode["r"] for episode in model.ep_info_buffer
            ])),
            "validation_reward": validation_reward,
            "validation_ppo_cumulative_return": info["ppo_return"],
            "validation_benchmark_cumulative_return": info["benchmark_return"],
            "train_turnover_exceptions": train_turnover_exceptions,
            "validation_turnover_exceptions": validation_turnover_exceptions,
        })
        if validation_reward > best_reward:
            best_reward = validation_reward
            model.save(model_dir / "best_model.zip")
        pd.DataFrame(history).to_csv(model_dir / "training_history.csv", index=False)

    print(f"Seed {seed} 학습 완료: 100.0% ({model.num_timesteps:,} Step)", flush=True)
    model.get_env().close()
    validation_env.close()


if __name__ == "__main__":
    for seed in SEEDS:
        train(seed)
