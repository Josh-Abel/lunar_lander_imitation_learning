import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio
import matplotlib.pyplot as plt
import numpy as np

from config import (
    DATASET_SIZES,
    ENV_NAME,
    EXPERT_MODEL_PATH,
    MODELS_DIR,
    N_EVAL_EPISODES,
    N_EVAL_SEEDS,
    OUTPUTS_DIR,
    SUCCESS_REWARD_THRESHOLD,
    VIDEOS_DIR,
)
from expert import evaluate_expert_multi_seed, load_expert, summarize_seeded_runs
from imitation import load_model


def evaluate_imitation(model, n_episodes: int, seed_offset: int = 0) -> dict:
    rewards, lengths = [], []
    for episode in range(n_episodes):
        env = gym.make(ENV_NAME)
        obs, _ = env.reset(seed=episode + seed_offset)
        done = False
        total_reward = 0.0
        length = 0

        while not done:
            action = model.predict(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)
            length += 1

        env.close()
        rewards.append(total_reward)
        lengths.append(length)

    return {"rewards": np.array(rewards), "lengths": np.array(lengths)}


def evaluate_imitation_multi_seed(model, n_episodes: int, n_seeds: int) -> dict:
    all_rewards, all_lengths = [], []
    for seed in range(n_seeds):
        result = evaluate_imitation(model, n_episodes, seed_offset=seed * 10000)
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


def record_imitation_episode(model, seed: int, filepath: Path, fps: int = 25) -> float:
    env = gym.make(ENV_NAME, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    done = False
    frames = []
    total_reward = 0.0

    while not done:
        action = model.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += float(reward)
        frames.append(env.render())

    env.close()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(uri=str(filepath), fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(im=frame)
    return total_reward


def plot_eval_comparison(eval_results: dict, expert_mean: float | None, save_path: Path) -> None:
    sizes = sorted(eval_results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    x = range(len(sizes))
    means = [eval_results[k]["mean_reward"] for k in sizes]
    stds = [eval_results[k]["cross_seed_std"] for k in sizes]
    axes[0].bar(x, means, yerr=stds, color="#2ca02c", alpha=0.7, capsize=5)
    if expert_mean is not None:
        axes[0].axhline(
            y=expert_mean,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Expert ({expert_mean:.1f})",
        )
        axes[0].legend()
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"K={k}" for k in sizes])
    axes[0].set_ylabel("Mean Reward")
    axes[0].set_title("Average Reward")
    axes[0].grid(alpha=0.3, axis="y")

    successes = [eval_results[k]["success_rate"] * 100 for k in sizes]
    axes[1].bar(x, successes, color="#1f77b4", alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"K={k}" for k in sizes])
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_title("Success Rate (reward > 200)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(alpha=0.3, axis="y")

    mean_lengths = [eval_results[k]["mean_length"] for k in sizes]
    std_lengths = [eval_results[k]["std_length"] for k in sizes]
    axes[2].bar(x, mean_lengths, yerr=std_lengths, color="#ff7f0e", alpha=0.7, capsize=5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"K={k}" for k in sizes])
    axes[2].set_ylabel("Mean Episode Length")
    axes[2].set_title("Episode Length")
    axes[2].grid(alpha=0.3, axis="y")

    fig.suptitle("Imitation model evaluation", fontsize=13, y=1.01)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


def json_summary(result: dict) -> dict:
    keys = [
        "cross_seed_mean_reward",
        "cross_seed_std_reward",
        "cross_seed_mean_of_std",
        "cross_seed_std_of_std",
        "cross_seed_mean_success",
        "cross_seed_std_success",
        "cross_seed_mean_length",
        "cross_seed_std_length",
        "mean_reward",
        "std_reward",
        "mean_length",
        "std_length",
        "success_rate",
        "n_episodes_per_seed",
        "n_seeds",
    ]
    return {key: result[key] for key in keys if key in result}


def write_evaluation_summary(
    expert_result: dict | None, imitation_results: dict, path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "success_reward_threshold": SUCCESS_REWARD_THRESHOLD,
        "expert": json_summary(expert_result) if expert_result else None,
        "imitation": {str(k): json_summary(v) for k, v in imitation_results.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate expert and imitation policies.")
    parser.add_argument("--expert-model", type=Path, default=EXPERT_MODEL_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--videos-dir", type=Path, default=VIDEOS_DIR)
    parser.add_argument("--sizes", type=int, nargs="+", default=DATASET_SIZES)
    parser.add_argument("--episodes", type=int, default=N_EVAL_EPISODES)
    parser.add_argument("--seeds", type=int, default=N_EVAL_SEEDS)
    parser.add_argument("--skip-expert", action="store_true")
    parser.add_argument("--record-videos", action="store_true")
    args = parser.parse_args()

    expert_result = None
    expert_mean = None
    if not args.skip_expert:
        expert = load_expert(args.expert_model)
        expert_result = evaluate_expert_multi_seed(expert, args.episodes, args.seeds)
        expert_mean = expert_result["cross_seed_mean_reward"]

    imitation_results = {}
    for k in args.sizes:
        print(f"K={k}:")
        model = load_model(k, model_dir=args.model_dir)
        imitation_results[k] = evaluate_imitation_multi_seed(model, args.episodes, args.seeds)

        if args.record_videos and k in {50, 1000}:
            for seed in range(3):
                filepath = args.videos_dir / f"imitation_k{k}_episode_{seed}.mp4"
                reward = record_imitation_episode(model, seed=seed, filepath=filepath)
                print(f"Recorded {filepath} reward={reward:.1f}")

    plot_eval_comparison(
        imitation_results,
        expert_mean=expert_mean,
        save_path=args.outputs_dir / "part_b3_evaluation.png",
    )
    write_evaluation_summary(
        expert_result, imitation_results, args.outputs_dir / "evaluation_summary.json"
    )


if __name__ == "__main__":
    main()
