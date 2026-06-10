import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from config import (
    DATA_DIR,
    DATASET_SIZES,
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    HIDDEN_SIZE,
    LEARNING_RATE,
    MODELS_DIR,
    OUTPUTS_DIR,
    TRAIN_EPOCHS,
    TRAIN_SEED,
    VAL_SPLIT,
    WEIGHT_DECAY,
)
from demonstrations import load_datasets


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int = 8, n_actions: int = 4, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, x):
        return self.net(x)

    def predict(self, obs) -> int:
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            return int(self.forward(x).argmax(dim=1).item())


def train_imitation(
    states,
    actions,
    seed: int = TRAIN_SEED,
    epochs: int = TRAIN_EPOCHS,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    val_split: float = VAL_SPLIT,
    patience: int = EARLY_STOPPING_PATIENCE,
    min_delta: float = EARLY_STOPPING_MIN_DELTA,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_samples = len(states)
    n_val = max(1, int(n_samples * val_split))
    indices = np.random.permutation(n_samples)
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    x_train = torch.tensor(states[train_idx], dtype=torch.float32)
    y_train = torch.tensor(actions[train_idx], dtype=torch.long)
    x_val = torch.tensor(states[val_idx], dtype=torch.float32)
    y_val = torch.tensor(actions[val_idx], dtype=torch.long)

    model = PolicyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_train_loss = float("inf")
    patience_counter = 0
    stopped_epoch = epochs

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()

        train_loss = loss.item()
        train_losses.append(train_loss)
        train_accs.append((logits.argmax(dim=1) == y_train).float().mean().item())

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_losses.append(loss_fn(val_logits, y_val).item())
            val_accs.append((val_logits.argmax(dim=1) == y_val).float().mean().item())

        if train_loss < best_train_loss - min_delta:
            best_train_loss = train_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            stopped_epoch = epoch + 1
            break

    model.eval()
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "stopped_epoch": stopped_epoch,
    }
    return model, history


def save_model(model: PolicyNet, k: int, model_dir: Path = MODELS_DIR) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    filepath = model_dir / f"imitation_k{k}.pt"
    torch.save(model.state_dict(), str(filepath))
    print(f"Saved model K={k} -> {filepath}")
    return filepath


def load_model(k: int, model_dir: Path = MODELS_DIR) -> PolicyNet:
    filepath = model_dir / f"imitation_k{k}.pt"
    model = PolicyNet()
    model.load_state_dict(torch.load(str(filepath), map_location="cpu"))
    model.eval()
    return model


def save_history(history: dict, k: int, outputs_dir: Path = OUTPUTS_DIR) -> Path:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    filepath = outputs_dir / f"training_history_k{k}.npz"
    np.savez(
        str(filepath),
        train_losses=np.array(history["train_losses"]),
        val_losses=np.array(history["val_losses"]),
        train_accs=np.array(history["train_accs"]),
        val_accs=np.array(history["val_accs"]),
        stopped_epoch=np.array(history["stopped_epoch"]),
    )
    return filepath


def plot_training_curves(results: dict, save_path: Path) -> None:
    sizes = sorted(results.keys())
    fig, axes = plt.subplots(2, len(sizes), figsize=(4 * len(sizes), 7), sharex=False)
    if len(sizes) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, k in enumerate(sizes):
        result = results[k]

        ax = axes[0, col]
        ax.plot(result["train_losses"], label="Train", color="#1f77b4", alpha=0.8)
        ax.plot(result["val_losses"], label="Val", color="#d62728", linewidth=2)
        if result["stopped_epoch"] < TRAIN_EPOCHS:
            ax.axvline(
                x=result["stopped_epoch"],
                color="green",
                linestyle="--",
                alpha=0.7,
                label=f"Stopped ({result['stopped_epoch']})",
            )
        ax.set_title(f"K = {k}")
        ax.set_ylabel("Loss" if col == 0 else "")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)

        ax = axes[1, col]
        ax.plot(result["train_accs"], label="Train", color="#1f77b4", alpha=0.8)
        ax.plot(result["val_accs"], label="Val", color="#d62728", linewidth=2)
        if result["stopped_epoch"] < TRAIN_EPOCHS:
            ax.axvline(
                x=result["stopped_epoch"], color="green", linestyle="--", alpha=0.7
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy" if col == 0 else "")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)

    fig.suptitle("Training and validation curves by dataset size", fontsize=13, y=1.01)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


def train_all_datasets(
    sizes=DATASET_SIZES,
    data_dir: Path = DATA_DIR,
    model_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict:
    datasets = load_datasets(sizes=sizes, data_dir=data_dir)
    results = {}

    for k in sizes:
        dataset = datasets[k]
        model, history = train_imitation(
            dataset["states"], dataset["actions"].astype(int)
        )
        save_model(model, k, model_dir=model_dir)
        save_history(history, k, outputs_dir=outputs_dir)
        results[k] = history
        print(
            f"K={k:>4}: stopped={history['stopped_epoch']} "
            f"train_loss={history['train_losses'][-1]:.4f} "
            f"val_loss={history['val_losses'][-1]:.4f} "
            f"train_acc={history['train_accs'][-1]:.3f} "
            f"val_acc={history['val_accs'][-1]:.3f}",
            flush=True,
        )

    plot_training_curves(results, outputs_dir / "part_b2_training_curves.png")
    return results


def write_training_summary(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    for k, result in results.items():
        best_idx = int(np.argmin(result["val_losses"]))
        summary[str(k)] = {
            "stopped_epoch": int(result["stopped_epoch"]),
            "best_val_epoch": best_idx,
            "train_loss_at_best_val": float(result["train_losses"][best_idx]),
            "val_loss_at_best_val": float(result["val_losses"][best_idx]),
            "train_acc_at_best_val": float(result["train_accs"][best_idx]),
            "val_acc_at_best_val": float(result["val_accs"][best_idx]),
        }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train supervised imitation policies.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--sizes", type=int, nargs="+", default=DATASET_SIZES)
    args = parser.parse_args()

    results = train_all_datasets(
        sizes=args.sizes,
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        outputs_dir=args.outputs_dir,
    )
    write_training_summary(results, args.outputs_dir / "imitation_training_summary.json")


if __name__ == "__main__":
    main()
