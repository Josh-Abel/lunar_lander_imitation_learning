import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

from config import (
    ACTION_NAMES,
    DATA_DIR,
    DATASET_SIZES,
    ENV_NAME,
    EPISODES_PER_BUCKET,
    EXPERT_MODEL_PATH,
    KMEANS_SEED,
    OUTPUTS_DIR,
    REWARD_BUCKETS,
)
from expert import load_expert


def bucket_label(reward_min: float, reward_max: float) -> str:
    if reward_max == float("inf"):
        return f"{int(reward_min)}_plus"
    return f"{int(reward_min)}_{int(reward_max)}"


def collect_episode(model, seed: int) -> dict:
    env = gym.make(id=ENV_NAME)
    obs, _ = env.reset(seed=seed)
    done = False

    states, actions, rewards = [], [], []
    while not done:
        action, _ = model.predict(observation=obs, deterministic=True)
        action_int = int(np.asarray(action).item())
        next_obs, reward, terminated, truncated, _ = env.step(action=action_int)
        done = terminated or truncated

        states.append(obs)
        actions.append(action_int)
        rewards.append(float(reward))
        obs = next_obs

    env.close()
    return {
        "states": np.array(states),
        "actions": np.array(actions),
        "total_reward": float(np.sum(rewards)),
        "length": len(states),
        "seed": seed,
    }


def collect_buckets(
    model,
    reward_buckets=REWARD_BUCKETS,
    episodes_per_bucket: int = EPISODES_PER_BUCKET,
) -> dict:
    buckets = {}
    for reward_min, reward_max in reward_buckets:
        label = bucket_label(reward_min, reward_max)
        buckets[label] = {
            "reward_min": reward_min,
            "reward_max": reward_max,
            "episodes": [],
        }

    seed = 0
    discarded = 0
    n_buckets = len(buckets)

    def print_status() -> None:
        fills = " ".join(
            f"{label}:{len(bucket['episodes']):>4}/{episodes_per_bucket}"
            for label, bucket in buckets.items()
        )
        done_count = sum(
            1 for bucket in buckets.values() if len(bucket["episodes"]) >= episodes_per_bucket
        )
        pct = (
            sum(min(len(bucket["episodes"]), episodes_per_bucket) for bucket in buckets.values())
            / (episodes_per_bucket * n_buckets)
            * 100
        )
        print(
            f"[{pct:5.1f}%] seeds={seed:,} discarded={discarded:,} "
            f"done={done_count}/{n_buckets} | {fills}",
            flush=True,
        )

    while any(len(bucket["episodes"]) < episodes_per_bucket for bucket in buckets.values()):
        episode = collect_episode(model=model, seed=seed)
        seed += 1

        placed = False
        for bucket in buckets.values():
            if len(bucket["episodes"]) >= episodes_per_bucket:
                continue
            if bucket["reward_min"] <= episode["total_reward"] < bucket["reward_max"]:
                bucket["episodes"].append(episode)
                placed = True
                break

        if not placed:
            discarded += 1
        if seed % 100 == 0:
            print_status()

    print_status()
    print(f"Done. Total episodes run: {seed:,}, discarded: {discarded:,}", flush=True)
    return buckets


def save_bucket_state_action_pairs(
    buckets: dict,
    data_dir: Path = DATA_DIR,
    episodes_per_bucket: int = EPISODES_PER_BUCKET,
) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for label, bucket in buckets.items():
        episodes = bucket["episodes"][:episodes_per_bucket]
        all_states = np.concatenate([episode["states"] for episode in episodes])
        all_actions = np.concatenate([episode["actions"] for episode in episodes])
        total_rewards = np.array([episode["total_reward"] for episode in episodes])
        episode_lengths = np.array([episode["length"] for episode in episodes])

        filepath = data_dir / f"part_b1_sa_pairs_{label}.npz"
        np.savez(
            file=str(filepath),
            states=all_states,
            actions=all_actions,
            total_rewards=total_rewards,
            episode_lengths=episode_lengths,
        )

        summary[label] = {
            "n_episodes": len(episodes),
            "n_samples": int(len(all_states)),
            "mean_reward": float(total_rewards.mean()),
            "mean_length": float(episode_lengths.mean()),
            "states": all_states,
            "actions": all_actions,
            "filepath": str(filepath),
        }
        print(
            f"Saved {label}: {len(all_states):,} samples from "
            f"{len(episodes)} episodes -> {filepath.name}",
            flush=True,
        )
    return summary


def load_bucket_state_action_pairs(
    data_dir: Path = DATA_DIR,
    reward_buckets=REWARD_BUCKETS,
) -> dict:
    summary = {}
    for reward_min, reward_max in reward_buckets:
        label = bucket_label(reward_min, reward_max)
        filepath = data_dir / f"part_b1_sa_pairs_{label}.npz"
        data = np.load(str(filepath))
        summary[label] = {
            "n_episodes": int(len(data["total_rewards"])),
            "n_samples": int(len(data["states"])),
            "mean_reward": float(data["total_rewards"].mean()),
            "mean_length": float(data["episode_lengths"].mean()),
            "states": data["states"],
            "actions": data["actions"],
            "filepath": str(filepath),
        }
        print(
            f"Loaded {label}: {len(data['states']):,} samples from "
            f"{len(data['total_rewards'])} episodes",
            flush=True,
        )
    return summary


def merge_bucket_summary(summary: dict):
    all_states = np.concatenate([summary[label]["states"] for label in summary])
    all_actions = np.concatenate([summary[label]["actions"] for label in summary]).astype(int)
    return all_states, all_actions


def select_action_balanced(states, actions, k: int, seed: int = KMEANS_SEED):
    per_action = k // 4
    remainder = k - per_action * 4

    scaler = StandardScaler()
    scaled = scaler.fit_transform(states[:, :6])

    selected_states, selected_actions = [], []
    for action in range(4):
        n_target = per_action + (1 if action < remainder else 0)
        action_mask = actions == action
        action_scaled = scaled[action_mask]
        action_indices = np.where(action_mask)[0]

        if len(action_indices) == 0:
            raise ValueError(f"No samples found for action {action}")

        n_clusters = min(n_target, len(action_indices))
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=seed,
            batch_size=min(5000, len(action_indices)),
        )
        labels = kmeans.fit_predict(action_scaled)

        picked_local = []
        for cluster in range(n_clusters):
            members = labels == cluster
            if members.sum() == 0:
                continue
            cluster_indices = action_indices[members]
            dists = np.linalg.norm(
                action_scaled[members] - kmeans.cluster_centers_[cluster], axis=1
            )
            picked_local.append(cluster_indices[dists.argmin()])

        while len(picked_local) < n_target:
            candidates = [idx for idx in action_indices if idx not in set(picked_local)]
            if not candidates:
                break
            picked_scaled = scaled[np.array(picked_local)]
            candidate_scaled = scaled[np.array(candidates)]
            min_dists = np.min(
                np.linalg.norm(
                    candidate_scaled[:, None, :] - picked_scaled[None, :, :], axis=2
                ),
                axis=1,
            )
            picked_local.append(candidates[min_dists.argmax()])

        for idx in picked_local:
            selected_states.append(states[idx])
            selected_actions.append(actions[idx])

    return np.array(selected_states), np.array(selected_actions)


def build_and_save_datasets(
    states,
    actions,
    sizes=DATASET_SIZES,
    seed: int = KMEANS_SEED,
    data_dir: Path = DATA_DIR,
) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for k in sizes:
        selected_states, selected_actions = select_action_balanced(states, actions, k, seed)
        if len(selected_states) != k:
            raise RuntimeError(f"Expected {k} samples, got {len(selected_states)}")

        filepath = data_dir / f"part_b1_dataset_k{k}.npz"
        np.savez(str(filepath), states=selected_states, actions=selected_actions)
        action_dist = np.bincount(selected_actions.astype(int), minlength=4)
        datasets[k] = {
            "states": selected_states,
            "actions": selected_actions,
            "filepath": str(filepath),
            "action_distribution": {
                ACTION_NAMES[i]: int(action_dist[i]) for i in range(len(ACTION_NAMES))
            },
        }
        print(
            f"K={k:>4}: saved {len(selected_states)} pairs -> {filepath.name} "
            f"actions={datasets[k]['action_distribution']}",
            flush=True,
        )
    return datasets


def load_datasets(sizes=DATASET_SIZES, data_dir: Path = DATA_DIR) -> dict:
    datasets = {}
    for k in sizes:
        filepath = data_dir / f"part_b1_dataset_k{k}.npz"
        data = np.load(str(filepath))
        datasets[k] = {
            "states": data["states"],
            "actions": data["actions"].astype(int),
            "filepath": str(filepath),
        }
        action_dist = np.bincount(datasets[k]["actions"], minlength=4)
        print(
            f"K={k:>4}: loaded {len(data['states'])} pairs from {filepath.name} "
            f"actions={dict(zip(ACTION_NAMES, action_dist))}",
            flush=True,
        )
    return datasets


def write_summary(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        label: {
            key: value
            for key, value in info.items()
            if key not in {"states", "actions"}
        }
        for label, info in summary.items()
    }
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect expert demonstrations and build action-balanced datasets."
    )
    parser.add_argument("--expert-model", type=Path, default=EXPERT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--episodes-per-bucket", type=int, default=EPISODES_PER_BUCKET)
    parser.add_argument("--sizes", type=int, nargs="+", default=DATASET_SIZES)
    parser.add_argument(
        "--skip-collection",
        action="store_true",
        help="Load existing bucket .npz files instead of collecting from the expert.",
    )
    parser.add_argument(
        "--skip-dataset-build",
        action="store_true",
        help="Only collect/load buckets; do not build KMeans datasets.",
    )
    args = parser.parse_args()

    if args.skip_collection:
        summary = load_bucket_state_action_pairs(data_dir=args.data_dir)
    else:
        model = load_expert(args.expert_model)
        buckets = collect_buckets(model, episodes_per_bucket=args.episodes_per_bucket)
        summary = save_bucket_state_action_pairs(
            buckets, data_dir=args.data_dir, episodes_per_bucket=args.episodes_per_bucket
        )

    write_summary(summary, args.outputs_dir / "demonstration_summary.json")

    if not args.skip_dataset_build:
        states, actions = merge_bucket_summary(summary)
        build_and_save_datasets(states, actions, sizes=args.sizes, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
