<div align="center">

# 🥋 Kung-Fu Master RL: Double DQN vs PPO

**Deep reinforcement learning agents for the Atari 2600 game Kung-Fu Master, with reward shaping read from the game's RAM.**

[Presentation (PDF)](docs/presentation.pdf) · [Results](#results) · [How it works](#how-it-works) · [Run it](#run-it) · [Credits](#credits)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-ALE-0081A5)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-6A1B9A)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![The trained agents playing: Double DQN on the left, PPO on the right](docs/images/gameplay_dqn_vs_ppo.gif)

<sub>The trained agents playing <code>ALE/KungFuMaster-v5</code> (3x speed): <b>Double DQN</b> on the left, <b>PPO</b> on the right.</sub>

</div>

Team project for the *Symbolic and Evolutionary Artificial Intelligence* course at the University of Pisa (2025/26), by
**Andrea Zanin** ([AndreaZanin02](https://github.com/AndreaZanin02)), **Mahammed Hasen Muhummed** and **Jad Mahmoud**.
This is a copy of the final version; the original repository, with the full history, is
[AndreaZanin02/KungFuMaster](https://github.com/AndreaZanin02/KungFuMaster).

<img align="right" width="190" height="240" alt="Image" src="https://github.com/user-attachments/assets/9f4e1ddf-be7e-4765-b6e0-d37bbc033805" />

The project trains two agents on the Atari 2600 classic **Kung-Fu Master** (`ALE/KungFuMaster-v5`): a fully custom
**Double DQN** written in PyTorch and a parallelized **PPO** setup with Stable-Baselines3, and compares them.

The core of the project goes beyond standard environment wrappers: it reverse-engineers the game's RAM to extract hidden
game states (boss health, player lives, milestones) for dynamic reward shaping, and adds a custom image preprocessing
pipeline that helps the agent see critical threats such as throwing knives.

<br clear="right"/>

## What's inside

| Part | What it does |
|---|---|
| **Custom Double DQN** | A CNN-based Double DQN built from scratch, with a pre-allocated circular replay buffer, sized to run on laptops with 16 GB of RAM without disk swapping |
| **PPO with Stable-Baselines3** | A second training pipeline that runs PPO on 8 parallel environments with `SubprocVecEnv` |
| **ALE RAM reverse-engineering** | `TEST_RamExploration.py` maps the 128-byte Atari RAM and finds the bytes for player health, lives, boss health, X coordinate and milestone progression |
| **Dynamic reward shaping** | `KungFuMasterRewardShaper` replaces the score-based reward with a dense signal based on real game progress: damage dealt to bosses, penalties for taking damage, milestone exploration bonuses |
| **Targeted frame preprocessing** | `KungFuPreprocessing` and `MaskFasciaGioco` mask the non-playable UI areas and use OpenCV dilation to highlight incoming knives before the grayscale conversion |
| **Comparison and statistics** | `compare_models.py` plays 50 games per agent, one seed per game, and runs Shapiro-Wilk, Welch's t-test and Mann-Whitney U |

## Results

Both agents were configured for 15M steps and stopped at **3M steps** for time budget, so the comparison uses the same
step budget. Each trained policy then played **50 evaluation games** with 50 different environment seeds
(deterministic actions, 3 lives per game).

| Metric | Double DQN | PPO |
|---|---:|---:|
| Mean evaluation score | **21,916** | 10,312 |
| Standard deviation | 5,429.60 | 5,108.45 |
| Max evaluation score | **27,500** | 19,000 |
| Max training score (1 life) | 20,620 | 10,826 |
| Training episodes | 5,667 | ~5,865 |

The score distributions are not normal (Shapiro-Wilk), so the Mann-Whitney U test is the valid one:
**p = 2.10e-11, DQN significantly outperforms PPO** (Welch's t-test: p = 1.46e-18). Raw scores and tests are in
[`results/raw_scores.csv`](results/raw_scores.csv) and [`results/statistical_comparison.csv`](results/statistical_comparison.csv).

![Evaluation scores of the two agents over 50 games](docs/images/evaluation_scores.png)

| Double DQN learning curve | PPO learning curve |
|---|---|
| ![DQN learning curve](docs/images/dqn_learning_curve.png) | ![PPO learning curve](docs/images/ppo_learning_curve.png) |
| Slow start while ε is high, then a breakthrough around step 1.6M; the 100-episode average climbs to ~5,000 by 3M. | Faster, smoother rise in the first 1M steps, then a plateau around 5,000 with small oscillating gains. |

Both agents reliably beat the floor-1 boss, but neither progressed beyond floor 1. Full training logs, metadata, the
trained models and gameplay videos are in [`results/`](results).

## How it works

### RAM-based reward shaping

Standard Atari environments only reward the agent when the score goes up. That is unbalanced: each basic enemy gives
100 or 200 points and they spawn in infinite waves, while completing the level only grants 2000 points. A passive
"minion farmer" can score much more than an agent that actually advances.

This project reads the ALE RAM to build a dense signal. By exploring the memory, the team identified:

| RAM byte | Meaning |
|---|---|
| **6** | Screen milestone (corridor position) |
| **29** | Player lives |
| **75** | Player health |
| **76** | Boss health |

The agent learns defensive behaviour (penalised for losing health) and aggressive boss tactics (rewarded per HP of
damage dealt to the boss), instead of blindly chasing score points. The RAM is used only to compute the reward: the
agents still see pixels only. The shaping weights differ between the two algorithms: with the DQN step penalty, PPO's
policy collapsed to doing nothing, so PPO uses no step penalty and softer penalties (details in the
[presentation](docs/presentation.pdf)).

### Preprocessing pipeline

![Preprocessing pipeline](docs/images/preprocessing_pipeline.png)

To help the CNN focus on lethal threats, `TEST_FramePreprocessing.py` validates a custom pipeline. It uses
`cv2.inRange` and `cv2.dilate` to isolate the RGB value `[74, 74, 74]` (the colour of the throwing knives), so the
knives appear as bright white pixels in the final 84x84 grayscale observation instead of vanishing when the frame is
downsampled, which improves the agent's reaction to projectiles.

## Repository structure

| Path | Contents |
|---|---|
| `src/agent.py` | PyTorch implementation of the Double DQN agent and replay buffer |
| `src/train_dqn.py`, `src/train_ppo.py` | Main entry points for the training loops |
| `src/evaluate.py` | Standalone script for model evaluation and behaviour analysis |
| `src/compare_models.py` | DQN vs PPO evaluation on 50 seeds with statistical tests |
| `src/utils.py` | Custom environment wrappers, reward shaper and preprocessing |
| `src/config.py` | Dataclasses with the hyperparameters for different hardware (fast testing, 16 GB RAM, 64 GB RAM) |
| `src/logger.py`, `src/plot_results.py` | Metric tracking and training curve plots |
| `src/TEST_*.py` | Diagnostic scripts for manual RAM debugging and visual pipeline testing |
| `results/` | Trained models, training metrics, gameplay videos, evaluation scores |
| `docs/presentation.pdf` | Project presentation |

## Run it

```bash
git clone https://github.com/Jadino27/KungFuMaster.git
cd KungFuMaster
pip install -r requirements.txt

cd src
python train_dqn.py --seed 42 --total-timesteps 15000000   # Double DQN
python train_ppo.py --seed 42 --n-envs 8                     # PPO
python compare_models.py                                     # evaluate the models in results/ on 50 seeds
```

## Built with

Python, PyTorch, Gymnasium with the Arcade Learning Environment (`ale-py`), Stable-Baselines3, OpenCV, NumPy, pandas,
SciPy, Matplotlib and MoviePy.

## Credits

Team project for the *Symbolic and Evolutionary Artificial Intelligence* course, University of Pisa, 2025/26, by
**Andrea Zanin** ([AndreaZanin02](https://github.com/AndreaZanin02)), **Mahammed Hasen Muhummed** and **Jad Mahmoud**.
The original repository, with the full history, is [AndreaZanin02/KungFuMaster](https://github.com/AndreaZanin02/KungFuMaster).
Released under the [MIT License](LICENSE).
