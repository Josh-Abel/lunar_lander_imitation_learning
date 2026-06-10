from pathlib import Path

ENV_NAME = "LunarLander-v3"

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
VIDEOS_DIR = Path("videos")

EXPERT_MODEL_PATH = MODELS_DIR / "ppo_lunarlander_expert"
BEST_MODEL_DIR = MODELS_DIR / "best_expert"

N_ENVS = 24
TOTAL_TIMESTEPS = 5_000_000
EVAL_FREQ = 10_000
N_EVAL_EPISODES = 500
N_EVAL_SEEDS = 5
EXPERT_THRESHOLD = 250
SUCCESS_REWARD_THRESHOLD = 200

PPO_HYPERPARAMS = {
    "policy": "MlpPolicy",
    "n_steps": 1024,
    "batch_size": 64,
    "n_epochs": 4,
    "gamma": 0.999,
    "gae_lambda": 0.98,
    "ent_coef": 0.01,
    "verbose": 1,
    "device": "cpu",
}

EPISODES_PER_BUCKET = 1000
REWARD_BUCKETS = [
    (250.0, 260.0),
    (260.0, 270.0),
    (270.0, 280.0),
    (280.0, 290.0),
    (290.0, 300.0),
    (300.0, float("inf")),
]

DATASET_SIZES = [50, 100, 500, 1000]
KMEANS_SEED = 42
ACTION_NAMES = ["Do nothing", "Left engine", "Main engine", "Right engine"]

HIDDEN_SIZE = 16
TRAIN_EPOCHS = 2000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
VAL_SPLIT = 0.1
TRAIN_SEED = 42
EARLY_STOPPING_PATIENCE = 300
EARLY_STOPPING_MIN_DELTA = 1e-3

FEW_SHOT_K_VALUES = [50, 100]
FEW_SHOT_EVAL_SEEDS = 5
FEW_SHOT_EVAL_EPISODES = 500
FEW_SHOT_STRATEGIES = ["truly_random", "random", "kmeans", "kmeans_xflip"]
