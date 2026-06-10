import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import (
    DATA_DIR,
    FEW_SHOT_EVAL_EPISODES,
    FEW_SHOT_EVAL_SEEDS,
    FEW_SHOT_K_VALUES,
    FEW_SHOT_STRATEGIES,
    KMEANS_SEED,
    MODELS_DIR,
    OUTPUTS_DIR,
)
from demonstrations import (
    load_bucket_state_action_pairs,
    load_datasets,
    merge_bucket_summary,
    select_action_balanced,
)
from evaluate import evaluate_imitation_multi_seed, json_summary
from imitation import train_imitation


STRATEGY_LABELS = {
    "truly_random": "Truly Random",
    "random": "Random (curated)",
    "kmeans": "KMeans",
    "kmeans_xflip": "KMeans + X-Flip",
}


def x_flip(states, actions):
    flipped_states = states.copy()
    flipped_states[:, 0] *= -1
    flipped_states[:, 2] *= -1
    flipped_states[:, 4] *= -1
    flipped_states[:, 5] *= -1
    flipped_states[:, 6], flipped_states[:, 7] = states[:, 7].copy(), states[:, 6].copy()

    flipped_actions = actions.copy()
    left = flipped_actions == 1
    right = flipped_actions == 3
    flipped_actions[left] = 3
    flipped_actions[right] = 1

    return (
        np.concatenate([states, flipped_states]),
        np.concatenate([actions, flipped_actions]),
    )


def select_random(states, actions, k: int, seed: int):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(states), size=k, replace=False)
    return states[idx], actions[idx]


def training_data_for_strategy(
    strategy: str,
    k: int,
    raw_states,
    raw_actions,
    curated_states,
    curated_actions,
    kmeans_datasets,
):
    if strategy == "truly_random":
        return select_random(raw_states, raw_actions, k, KMEANS_SEED)
    if strategy == "random":
        return select_random(curated_states, curated_actions, k, KMEANS_SEED)
    if strategy == "kmeans":
        return kmeans_datasets[k]["states"], kmeans_datasets[k]["actions"]
    if strategy == "kmeans_xflip":
        return x_flip(kmeans_datasets[k]["states"], kmeans_datasets[k]["actions"])
    raise ValueError(f"Unknown strategy: {strategy}")


def plot_few_shot_scaling(results: dict, expert_mean: float | None, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {
        "truly_random": "#999999",
        "random": "#e41a1c",
        "kmeans": "#1f77b4",
        "kmeans_xflip": "#2ca02c",
    }

    for strategy in FEW_SHOT_STRATEGIES:
        ks = sorted(results[strategy].keys())
        rewards = [results[strategy][k]["mean_reward"] for k in ks]
        stds = [results[strategy][k]["cross_seed_std_reward"] for k in ks]
        successes = [results[strategy][k]["success_rate"] * 100 for k in ks]

        axes[0].errorbar(
            ks,
            rewards,
            yerr=stds,
            marker="o",
            capsize=5,
            linewidth=2,
            color=colors[strategy],
            label=STRATEGY_LABELS[strategy],
        )
        axes[1].plot(
            ks,
            successes,
            marker="o",
            linewidth=2,
            color=colors[strategy],
            label=STRATEGY_LABELS[strategy],
        )

    if expert_mean is not None:
        axes[0].axhline(
            y=expert_mean, color="gray", linestyle="--", alpha=0.7, label="Expert"
        )
    axes[0].set_xlabel("Dataset Size (K)")
    axes[0].set_ylabel("Mean Reward")
    axes[0].set_title("Dataset Size vs. Average Reward")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Dataset Size (K)")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_title("Dataset Size vs. Success Rate")
    axes[1].set_ylim(0, 105)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Few-shot strategy comparison", fontsize=13, y=1.01)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


def run_few_shot(
    data_dir: Path = DATA_DIR,
    model_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    k_values=FEW_SHOT_K_VALUES,
    strategies=FEW_SHOT_STRATEGIES,
    n_eval_episodes: int = FEW_SHOT_EVAL_EPISODES,
    n_eval_seeds: int = FEW_SHOT_EVAL_SEEDS,
) -> dict:
    bucket_summary = load_bucket_state_action_pairs(data_dir=data_dir)
    raw_states, raw_actions = merge_bucket_summary(bucket_summary)
    kmeans_datasets = load_datasets(sizes=sorted(set(k_values + [1000])), data_dir=data_dir)
    curated = kmeans_datasets[1000]

    model_dir.mkdir(parents=True, exist_ok=True)
    results = {strategy: {} for strategy in strategies}

    for strategy in strategies:
        for k in k_values:
            train_states, train_actions = training_data_for_strategy(
                strategy,
                k,
                raw_states,
                raw_actions,
                curated["states"],
                curated["actions"],
                kmeans_datasets,
            )
            print(f"{strategy} K={k}: training_samples={len(train_states)}", flush=True)
            model, _ = train_imitation(train_states, train_actions.astype(int))
            model_path = model_dir / f"few_shot_{strategy}_k{k}.pt"
            torch.save(model.state_dict(), str(model_path))

            eval_result = evaluate_imitation_multi_seed(
                model, n_eval_episodes, n_eval_seeds
            )
            results[strategy][k] = json_summary(eval_result)
            results[strategy][k]["training_samples"] = int(len(train_states))
            results[strategy][k]["model_path"] = str(model_path)

    outputs_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        strategy: {str(k): value for k, value in strategy_results.items()}
        for strategy, strategy_results in results.items()
    }
    (outputs_dir / "few_shot_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    plot_few_shot_scaling(results, expert_mean=None, save_path=outputs_dir / "part_b5_scaling.png")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run few-shot imitation comparisons.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--k-values", type=int, nargs="+", default=FEW_SHOT_K_VALUES)
    parser.add_argument("--strategies", nargs="+", default=FEW_SHOT_STRATEGIES)
    parser.add_argument("--episodes", type=int, default=FEW_SHOT_EVAL_EPISODES)
    parser.add_argument("--seeds", type=int, default=FEW_SHOT_EVAL_SEEDS)
    args = parser.parse_args()

    run_few_shot(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        outputs_dir=args.outputs_dir,
        k_values=args.k_values,
        strategies=args.strategies,
        n_eval_episodes=args.episodes,
        n_eval_seeds=args.seeds,
    )


if __name__ == "__main__":
    main()
