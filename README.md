# Reinforcement Learning Racing Agent using PPO

This project implements a custom racing environment using **Gymnasium** and trains an autonomous racing agent using **Proximal Policy Optimization (PPO)** from Stable-Baselines3.

The objective is to enable the agent to navigate a racing track, pass checkpoints, and reach the finish line while maximizing cumulative rewards.

---

##  Project Overview

The project consists of two versions of the racing environment:

###  `racing_env.py`
- Initial implementation of the custom racing environment.
- Basic reward function based on forward progress, checkpoints, and finishing the race.
- Used as the baseline environment for training and experimentation.

###  `racing_env1.py`
An improved version of the environment with better reward shaping and training logic.

Enhancements include:
- Improved reward structure for continuous forward progress.
- Reduced checkpoint rewards to discourage stopping after checkpoints.
- Increased finish reward to motivate completing the track.
- Stronger penalties for going off-track.
- Time penalty to encourage faster completion.
- Stuck detection mechanism to terminate episodes when the agent remains stationary.
- Maximum episode length to avoid infinite training episodes.
- Better PPO-compatible environment for stable learning.

---

## Technologies Used

- Python
- Gymnasium
- Stable-Baselines3
- PyTorch
- Pygame
- TensorBoard

---

## Features

- Custom racing track generation
- Checkpoint-based navigation
- Reward shaping
- PPO reinforcement learning
- TensorBoard training visualization
- Model saving and loading
- Environment rendering using Pygame


---

##  Challenges Faced

During training, the agent learned to stop after reaching certain checkpoints instead of completing the race. This occurred because the checkpoint rewards created a **local optimum**, where remaining stationary became more rewarding than attempting difficult turns.

To improve learning, the reward function was redesigned by:
- Increasing rewards for continuous forward progress.
- Reducing checkpoint rewards.
- Adding penalties for staying stationary.
- Introducing stuck detection and maximum episode limits.

These improvements encouraged the agent to continue driving instead of stopping midway through the track.


##  Learning Outcomes

Through this project, I gained hands-on experience with:

- Reinforcement Learning fundamentals
- Proximal Policy Optimization (PPO)
- Designing custom Gymnasium environments
- Reward engineering and shaping
- Episode termination strategies
- Hyperparameter tuning
- TensorBoard visualization
- Training and evaluating RL agents

---

##  Author

**Divisha Tapadiya**
