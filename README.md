# Lunar Lander Imitation Learning

This repository implements a reinforcement learning to imitation learning pipeline for LunarLander-v3:

`expert PPO agent -> expert demonstrations -> supervised imitation policy -> online evaluation`

The repository keeps the working pipeline, result summaries, and small useful figures. Large generated files such as trained model weights, `.npz` datasets, logs, and videos are intentionally ignored.

## Environment

- Environment: `LunarLander-v3`
- Observation space: 8 continuous state features
- Action space: 4 discrete actions
- Success definition used in evaluation: episode reward `> 200`
- Expert threshold used in this project: mean reward `>= 250`

## Expert RL Agent Setup

The expert was trained with PPO from Stable-Baselines3 using RL Zoo-style hyperparameters:

| Setting | Value |
| --- | --- |
| Policy | `MlpPolicy` |
| Parallel environments | 24 |
| Total timesteps | 5,000,000 |
| `n_steps` | 1024 |
| `batch_size` | 64 |
| `n_epochs` | 4 |
| `gamma` | 0.999 |
| `gae_lambda` | 0.98 |
| `ent_coef` | 0.01 |
| Device | CPU |

![PPO expert training curve](assets/part_a_training_curve.png)

## Demonstration Data Collection

The trained expert policy was run deterministically in `LunarLander-v3`. Episodes were bucketed by total reward:

- `250-260`
- `260-270`
- `270-280`
- `280-290`
- `290-300`
- `300+`

The data collection run used 1,000 episodes per bucket, producing 6,000 expert episodes and 1,235,565 state-action pairs. From that pool, action-balanced KMeans selection was used to build datasets of size `K = 50, 100, 500, 1000`.

## Imitation Model Architecture

The imitation policy is a small supervised classifier:

```text
8 input state features -> Linear(16) -> ReLU -> Linear(16) -> ReLU -> Linear(4)
```

Training setup:

- Loss: cross-entropy
- Optimizer: Adam
- Learning rate: `1e-3`
- Weight decay: `1e-3`
- Split: 90% train / 10% validation
- Max epochs: 2,000
- Early stopping: train-loss plateau with patience 300

![Training and validation curves](assets/part_b2_training_curves.png)

## Dataset Size Experiments

Each KMeans-selected dataset was used to train a separate imitation policy. Online evaluation was run in the environment, not only on held-out state-action pairs.

| Agent | Reward mean +/- cross-seed std | Success rate | Mean length |
| --- | ---: | ---: | ---: |
| Expert PPO | 283.5 +/- 0.69 | 98.4% | 218.2 |
| Imitation K=50 | 261.7 +/- 1.51 | 89.0% | 246.3 |
| Imitation K=100 | 249.7 +/- 3.29 | 85.8% | 220.8 |
| Imitation K=500 | 277.7 +/- 1.31 | 95.5% | 222.0 |
| Imitation K=1000 | 274.4 +/- 2.77 | 93.7% | 229.4 |

![Imitation evaluation](assets/part_b3_evaluation.png)

![Dataset size effect](assets/part_b4_dataset_size_effect.png)

![Reward distributions](assets/part_b4_reward_distributions.png)

![Variance scaling](assets/part_b4_variance_scaling.png)

## Few-Shot Imitation Results

The few-shot experiment compared data selection strategies at `K=50` and `K=100`.

| Strategy | K | Train samples | Mean reward | Std | Success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Truly Random | 50 | 50 | -164.3 | 4.5 | 3.4% |
| Truly Random | 100 | 100 | 133.4 | 4.0 | 45.9% |
| Random (curated) | 50 | 50 | 40.2 | 1.6 | 6.2% |
| Random (curated) | 100 | 100 | 209.9 | 3.1 | 68.7% |
| KMeans | 50 | 50 | 261.7 | 1.5 | 89.0% |
| KMeans | 100 | 100 | 249.7 | 3.3 | 85.8% |
| KMeans + X-Flip | 50 | 100 | 243.4 | 2.0 | 86.7% |
| KMeans + X-Flip | 100 | 200 | 249.8 | 2.8 | 86.3% |

![Few-shot strategy comparison](assets/part_b5_scaling.png)

## Evaluation Method

The reported results used:

- 5 evaluation seeds
- 500 episodes per seed
- deterministic expert and imitation policies
- success rate measured as the fraction of episodes with reward `> 200`
- cross-seed reward mean and cross-seed standard deviation

## Videos / GIFs

Generated videos are not committed to keep the repository lightweight. A successful result video is available here:

[Successful Lunar Lander result](https://youtu.be/qF47yJEUcMg?si=RDL8FahszESGEfbm)

The evaluation script can regenerate local videos into `videos/`.

## How to Run

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train the PPO expert:

```bash
python src/train_expert.py
```

Collect expert demonstrations and build KMeans datasets:

```bash
python src/demonstrations.py
```

Train imitation models for `K = 50, 100, 500, 1000`:

```bash
python src/train_imitation.py
```

Evaluate expert and imitation policies:

```bash
python src/evaluate.py
```

Record evaluation videos while evaluating:

```bash
python src/evaluate.py --record-videos
```

Run few-shot strategy comparisons:

```bash
python src/few_shot.py
```

For faster smoke tests, reduce episode counts:

```bash
python src/evaluate.py --episodes 5 --seeds 1 --skip-expert
```

## Repository Layout

```text
lunar_lander_imitation_learning/
  README.md
  requirements.txt
  .gitignore
  src/
    config.py
    expert.py
    train_expert.py
    demonstrations.py
    imitation.py
    train_imitation.py
    evaluate.py
    few_shot.py
  assets/
    part_a_training_curve.png
    part_b2_training_curves.png
    part_b3_evaluation.png
    part_b4_dataset_size_effect.png
    part_b4_reward_distributions.png
    part_b4_variance_scaling.png
    part_b5_scaling.png
  data/
  models/
  outputs/
  videos/
```

## Limitations

- The local source files used to prepare this repository did not include trained model weights, generated `.npz` datasets, local logs, or video files.
- Results in this README come from completed experiment runs, not from freshly rerunning the cleaned scripts in this repository.
- The expert training run is computationally expensive because the PPO setup uses 5M timesteps.
- Imitation learning is behavioral cloning only; it does not correct covariate shift with DAgger or online expert queries.

## Future Work

- Add downloadable release artifacts for trained weights and small sample datasets.
- Add a lightweight smoke-test dataset for CI.
- Add DAgger or another interactive imitation-learning baseline.
- Add more seeds for few-shot training strategy variance, not only evaluation variance.
