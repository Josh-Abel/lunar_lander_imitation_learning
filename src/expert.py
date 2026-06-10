import argparse
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from config import (
    BEST_MODEL_DIR,
    ENV_NAME,
    EVAL_FREQ,
    EXPERT_MODEL_PATH,
    N_ENVS,
    N_EVAL_EPISODES,
    N_EVAL_SEEDS,
    PPO_HYPERPARAMS,
    SUCCESS_REWARD_THRESHOLD,
    TOTAL_TIMESTEPS,
    VIDEOS_DIR,
)


def make_env(env_name: str, rank: int, seed: int):
    def _init():
        env = gym.make(id=env_name)
        env = Monitor(env=env)
        env.reset(seed=seed + rank)
        return env

    return _init


def create_training_envs(n_envs: int, seed: int) -> SubprocVecEnv:
    return SubprocVecEnv(
        env_fns=[make_env(env_name=ENV_NAME, rank=i, seed=seed) for i in range(n_envs)]
    )


def create_eval_env(seed: int) -> DummyVecEnv:
    return DummyVecEnv(env_fns=[make_env(env_name=ENV_NAME, rank=0, seed=seed)])


def create_ppo(env: SubprocVecEnv) -> PPO:
    return PPO(env=env, **PPO_HYPERPARAMS)


def save_expert(model: PPO, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path=str(path))
    print(f"Model saved to {path}.zip")


def load_expert(path: Path = EXPERT_MODEL_PATH) -> PPO:
    model = PPO.load(path=str(path), device="cpu")
    print(f"Model loaded from {path}.zip")
    return model


def train_expert(
    total_timesteps: int = TOTAL_TIMESTEPS,
    n_envs: int = N_ENVS,
    model_path: Path = EXPERT_MODEL_PATH,
    best_model_dir: Path = BEST_MODEL_DIR,
    eval_freq: int = EVAL_FREQ,
    n_eval_episodes: int = N_EVAL_EPISODES,
) -> PPO:
    vec_env = create_training_envs(n_envs=n_envs, seed=0)
    eval_env = create_eval_env(seed=0)
    try:
        model = create_ppo(env=vec_env)
        eval_callback = EvalCallback(
            eval_env=eval_env,
            best_model_save_path=str(best_model_dir),
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            verbose=1,
        )
        model.learn(total_timesteps=total_timesteps, callback=eval_callback)
        save_expert(model=model, path=model_path)
        return model
    finally:
        eval_env.close()
        vec_env.close()


def evaluate_expert(model: PPO, n_episodes: int, seed: int = 0) -> dict:
    eval_env = create_eval_env(seed=seed)
    try:
        episode_rewards, episode_lengths = evaluate_policy(
            model=model,
            env=eval_env,
            n_eval_episodes=n_episodes,
            deterministic=True,
            return_episode_rewards=True,
        )
    finally:
        eval_env.close()
    return {"rewards": np.array(episode_rewards), "lengths": np.array(episode_lengths)}


def summarize_seeded_runs(all_rewards, all_lengths, n_episodes: int, n_seeds: int) -> dict:
    seed_means = np.array([rewards.mean() for rewards in all_rewards])
    seed_stds = np.array([rewards.std() for rewards in all_rewards])
    seed_successes = np.array(
        [(rewards > SUCCESS_REWARD_THRESHOLD).mean() for rewards in all_rewards]
    )
    seed_lengths = np.array([lengths.mean() for lengths in all_lengths])

    pooled_rewards = np.concatenate(all_rewards)
    pooled_lengths = np.concatenate(all_lengths)

    return {
        "pooled_rewards": pooled_rewards,
        "pooled_lengths": pooled_lengths,
        "seed_means": seed_means,
        "seed_stds": seed_stds,
        "seed_successes": seed_successes,
        "seed_lengths": seed_lengths,
        "cross_seed_mean_reward": float(seed_means.mean()),
        "cross_seed_std_reward": float(seed_means.std()),
        "cross_seed_mean_of_std": float(seed_stds.mean()),
        "cross_seed_std_of_std": float(seed_stds.std()),
        "cross_seed_mean_success": float(seed_successes.mean()),
        "cross_seed_std_success": float(seed_successes.std()),
        "cross_seed_mean_length": float(seed_lengths.mean()),
        "cross_seed_std_length": float(seed_lengths.std()),
        "mean_reward": float(pooled_rewards.mean()),
        "std_reward": float(pooled_rewards.std()),
        "mean_length": float(pooled_lengths.mean()),
        "std_length": float(pooled_lengths.std()),
        "success_rate": float((pooled_rewards > SUCCESS_REWARD_THRESHOLD).mean()),
        "cross_seed_std": float(seed_means.std()),
        "n_episodes_per_seed": n_episodes,
        "n_seeds": n_seeds,
    }


def evaluate_expert_multi_seed(model: PPO, n_episodes: int, n_seeds: int) -> dict:
    all_rewards, all_lengths = [], []
    for seed in range(n_seeds):
        result = evaluate_expert(model, n_episodes=n_episodes, seed=seed * 1000)
        rewards = result["rewards"]
        lengths = result["lengths"]
        all_rewards.append(rewards)
        all_lengths.append(lengths)
        print(
            f"seed={seed}: reward={rewards.mean():.1f} +/- {rewards.std():.1f} "
            f"success={(rewards > SUCCESS_REWARD_THRESHOLD).mean() * 100:.1f}% "
            f"mean_length={lengths.mean():.1f}",
            flush=True,
        )
    return summarize_seeded_runs(all_rewards, all_lengths, n_episodes, n_seeds)


def record_expert_episode(
    model: PPO, seed: int, filepath: Path, fps: int = 25
) -> float:
    env = gym.make(id=ENV_NAME, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    done = False
    frames = []
    total_reward = 0.0

    while not done:
        action, _ = model.predict(observation=obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action=action)
        done = terminated or truncated
        total_reward += float(reward)
        frames.append(env.render())

    env.close()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(uri=str(filepath), fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(im=frame)
    return total_reward


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and optionally evaluate the PPO expert.")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--n-envs", type=int, default=N_ENVS)
    parser.add_argument("--model-path", type=Path, default=EXPERT_MODEL_PATH)
    parser.add_argument("--best-model-dir", type=Path, default=BEST_MODEL_DIR)
    parser.add_argument("--eval-freq", type=int, default=EVAL_FREQ)
    parser.add_argument("--eval-episodes", type=int, default=N_EVAL_EPISODES)
    parser.add_argument("--eval-seeds", type=int, default=N_EVAL_SEEDS)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()

    model = train_expert(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        model_path=args.model_path,
        best_model_dir=args.best_model_dir,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
    )

    if not args.skip_eval:
        evaluate_expert_multi_seed(model, args.eval_episodes, args.eval_seeds)

    if args.record_video:
        reward = record_expert_episode(
            model, seed=0, filepath=VIDEOS_DIR / "expert_episode_0.mp4"
        )
        print(f"Recorded expert video with reward={reward:.1f}")


if __name__ == "__main__":
    main()
