# EmbodiedVision AI: Visual Policy Learning and Action-Conditioned World Modeling

**Author:** Lohit Chandu Golli  
**Research Area:** Embodied AI, Reinforcement Learning, Computer Vision and Predictive World Models  
**Date:** November 30, 2026  
**Status:** Independent Research Prototype  
**Version:** 1.0

## Abstract

Embodied artificial intelligence requires agents to perceive their surroundings, select appropriate actions, and adapt to environmental interactions. This study investigates visual policy learning, episodic environmental memory, and action-conditioned predictive modeling within a partially observable MiniGrid simulation.

A convolutional neural network integrated with Proximal Policy Optimization (PPO) achieved a 100% task success rate across 100 seeded evaluation episodes following 102,400 training timesteps. Random and heuristic exploration baselines achieved success rates of 6% and 33%, respectively.

An action-conditioned world model trained using simulated observation-action transitions achieved an 89.24% reduction in single-step prediction mean squared error compared with a persistence baseline across 2,000 held-out transitions.

Environmental memory ablation revealed that the implemented memory-assisted exploration strategy reduced task success and increased computational overhead. These findings highlight both the potential of learned visual policies and the limitations of simplistic memory-based exploration.

## 1. Introduction

Embodied AI investigates intelligent systems capable of perceiving and interacting with their environments. Unlike static prediction tasks, embodied agents must make sequential decisions while accounting for the consequences of their actions.

EmbodiedVision AI provides a lightweight experimental framework for investigating visual representation learning, reinforcement learning, environmental memory, predictive world modeling, and multimodal architectures.

The project emphasizes reproducibility, modular implementation, quantitative evaluation, and computational accessibility.

## 2. Research Questions

- RQ1: Can a CNN-based reinforcement learning policy outperform random and heuristic exploration in a partially observable environment?
- RQ2: Does episodic visual memory improve rule-based exploration?
- RQ3: Can an action-conditioned world model outperform a persistence baseline when predicting future observations?
- RQ4: How can visual and textual representations be integrated into an embodied policy architecture?

The first three questions are investigated experimentally. The fourth is addressed through architectural implementation and functional validation rather than trained policy evaluation.

## 3. System Architecture

The framework consists of the following components:

- MiniGrid simulation environment
- Random and heuristic exploration agents
- Episodic environmental memory
- Memory-assisted exploration policy
- CNN visual perception encoder
- PPO actor-critic policy
- Action-conditioned latent transition model
- RGB image reconstruction decoder
- GRU-based mission text encoder
- Multimodal vision-language fusion architecture
- Automated training and evaluation pipelines

The components are implemented using Python, PyTorch, Gymnasium, MiniGrid, and Stable-Baselines3.

## 4. Experimental Methodology

### 4.1 Simulation Environment

Experiments use MiniGrid-DoorKey-5x5-v0, a partially observable grid environment requiring an agent to collect a key, unlock a door, and navigate to a goal.

Environment configuration:

| Parameter | Value |
|---|---|
| Grid dimensions | 5 × 5 |
| RGB observation dimensions | 56 × 56 × 3 |
| Discrete actions | 7 |
| Maximum episode length | 200 steps |
| Visual embedding dimension | 128 |

### 4.2 Baseline Agents

Four non-learning configurations are evaluated:

1. Uniform random exploration.
2. Rule-based heuristic exploration.
3. Reasoning policy with memory disabled.
4. Reasoning policy with memory enabled.

Each configuration is evaluated across 100 episodes using environment seeds 30000–30099.

### 4.3 Reinforcement Learning

The PPO agent uses a custom CNN feature extractor connected to actor and critic networks.

| Hyperparameter | Value |
|---|---|
| Training timesteps | 102,400 |
| Learning rate | 0.0003 |
| Batch size | 64 |
| Rollout length | 2,048 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| PPO clipping range | 0.2 |
| Entropy coefficient | 0.01 |
| Training seed | 42 |

The trained policy is evaluated deterministically across 100 episodes using the same evaluation seed range as the baseline agents.

### 4.4 Action-Conditioned World Model

The predictive model consists of a CNN observation encoder, learned action embeddings, a residual latent transition network, and an RGB image decoder.

Training minimizes a combination of next-observation prediction loss and current-observation reconstruction loss.

The persistence baseline predicts that the next observation remains identical to the current observation.

Dataset distribution:

| Dataset | Transitions |
|---|---:|
| Training | 5,561 |
| Validation | 2,000 |
| Held-out testing | 2,000 |
| Total | 9,561 |

Training, validation, and testing use non-overlapping environment seed ranges. These ranges do not guarantee unique environment layouts.

The model is trained for 10 epochs using Adam optimization, a batch size of 32, and a learning rate of 0.001. The checkpoint with the lowest validation prediction MSE is retained.

### 4.5 Multimodal Architecture

The multimodal policy combines a CNN visual encoder with a GRU-based natural language mission encoder.

Visual and textual embeddings are concatenated and projected into a shared representation connected to action and value prediction heads.

Functional tests validate tensor dimensions, gradient propagation, and language ablation. The multimodal policy has not yet undergone task-specific training.

## 5. Experimental Results

### 5.1 Agent Performance

| Agent | Episodes | Success Rate | Mean Reward | Mean Steps |
|---|---:|---:|---:|---:|
| Random | 100 | 6% | 0.0294 | 194.81 |
| Heuristic | 100 | 33% | 0.1527 | 173.40 |
| Memory Disabled | 100 | 32% | 0.1409 | 175.81 |
| Memory Enabled | 100 | 4% | 0.0344 | 193.24 |
| PPO | 100 | 100% | 0.9557 | 9.84 |

The PPO agent achieved a 94-percentage-point improvement over random exploration and a 67-percentage-point improvement over heuristic exploration.

Mean episode length decreased by approximately 94.95% relative to the random baseline, including unsuccessful episodes.

The PPO training process completed in approximately 530.62 seconds on a GitHub-hosted CPU runner.

### 5.2 World Model Prediction Performance

| Metric | Result |
|---|---:|
| Best validation MSE | 0.00197609 |
| Best checkpoint epoch | 7 |
| Held-out test MSE | 0.00160699 |
| Persistence baseline test MSE | 0.01493263 |
| Relative MSE reduction | 89.24% |
| Held-out test transitions | 2,000 |

The trained predictive model substantially reduced single-step pixel reconstruction error relative to the persistence baseline.

This result demonstrates predictive learning within the tested simulation setting. It does not establish long-horizon prediction accuracy or successful model-based planning.

### 5.3 Environmental Memory Ablation

| Metric | Memory Disabled | Memory Enabled |
|---|---:|---:|
| Success rate | 32% | 4% |
| Mean reward | 0.140855 | 0.034420 |
| Mean episode length | 175.81 | 193.24 |
| Mean action selection latency | 0.007279 ms | 0.543684 ms |

The implemented memory mechanism reduced success by 28 percentage points and increased action selection latency by approximately 74.7 times.

A possible explanation is that repeated-observation detection interferes with useful exploration while repeated hashing and linear memory searches increase computational overhead.

Further experiments are required to isolate these effects.

## 6. Software Validation and Reproducibility

Nine automated tests passed successfully, covering:

- Simulation environment compatibility
- Random policy reproducibility
- Heuristic action validity
- Environmental memory capacity
- Memory ablation functionality
- CNN encoder validation
- World model validation
- Text encoder validation
- Multimodal policy validation

Experimental environment:

- Python 3.11.18
- CPU-based PyTorch
- GitHub-hosted Linux runner
- Four logical CPU cores
- AMD EPYC processor

Experiment source commit:

`dec1c29db97bc93313072fa0cdfce24ab6614abd`

Training configurations, dependency versions, hardware information, evaluation records, and trained checkpoints are retained as experimental artifacts.

## 7. Discussion

The experimental results indicate that learned visual policies can outperform simple exploration strategies within the selected MiniGrid task.

The predictive world model demonstrates that action-conditioned latent representations can improve next-observation prediction relative to a simple persistence baseline.

The memory ablation experiment also provides an important negative result: adding environmental memory does not automatically improve agent performance. Memory retrieval efficiency and the decision rules that consume retrieved information are important considerations.

These findings motivate further investigation into learned memory representations, efficient retrieval, action-conditioned planning, and multimodal policy optimization.

## 8. Limitations

- Only one PPO and world model training seed was evaluated.
- The simulation environment is small and structurally constrained.
- Different environment seeds may produce identical or similar layouts.
- Generalization to larger or substantially different environments remains untested.
- The world model is evaluated primarily on single-step pixel prediction.
- World model predictions are not yet integrated into policy planning.
- The multimodal architecture remains untrained.
- The persistence baseline does not establish whether action conditioning itself provides the measured improvement.
- Pixel-level MSE does not necessarily measure semantic or physical consistency.
- No real-world robotics experiments were conducted.
- The study has not undergone peer review.

## 9. Future Research

Future development will investigate:

1. Multi-seed reinforcement learning experiments.
2. Generalization across larger and more complex environments.
3. Efficient hash-indexed and learned environmental memory.
4. Recurrent and transformer-based memory architectures.
5. Action-conditioned versus action-free prediction ablation.
6. Multi-step predictive world model evaluation.
7. Model-based planning using predicted latent states.
8. Vision-language policy training in diverse BabyAI environments.
9. Continual learning and adaptation to changing environments.
10. GPU-accelerated experimentation.

## 10. Conclusion

EmbodiedVision AI establishes a reproducible experimental framework for investigating visual policy learning and predictive world modeling.

The initial experiments demonstrate successful PPO-based navigation and improved single-step visual prediction within a constrained simulation environment. Environmental memory experiments reveal limitations that motivate additional research.

The framework provides a foundation for future investigation into embodied intelligence, multimodal learning, environmental memory, and action-conditioned planning.

## References

1. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
2. Ha, D., & Schmidhuber, J. (2018). World Models. arXiv:1803.10122.
3. Hafner, D., et al. (2019). Learning Latent Dynamics for Planning from Pixels. Proceedings of the International Conference on Machine Learning.
4. Chevalier-Boisvert, M., et al. (2023). MiniGrid & MiniWorld: Modular & Customizable Reinforcement Learning Environments for Goal-Oriented Tasks. Advances in Neural Information Processing Systems.
5. Raffin, A., et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. Journal of Machine Learning Research, 22(268), 1–8.

---

This project is an independent research prototype and is not affiliated with or endorsed by NVIDIA.
