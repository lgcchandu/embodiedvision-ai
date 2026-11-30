# EmbodiedVision AI

### Visual Policy Learning, Predictive World Modeling & Multimodal Embodied Intelligence

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![RL](https://img.shields.io/badge/Reinforcement%20Learning-PPO-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![CI](https://github.com/lgcchandu/embodiedvision-ai/actions/workflows/ci.yml/badge.svg)
![Research](https://img.shields.io/badge/Research-Independent-purple)

An independent AI research framework investigating visual perception, reinforcement learning, environmental memory, action-conditioned world models, and multimodal architectures in simulated environments.

## Research Highlights

| Metric | Experimental Result |
|---|---:|
| PPO Task Success Rate | 100% |
| PPO Evaluation Episodes | 100 |
| Reinforcement Learning Timesteps | 102,400 |
| Improvement Over Random Baseline | 94 percentage points |
| Improvement Over Heuristic Baseline | 67 percentage points |
| World Model Prediction MSE Reduction | 89.24% |
| Simulation Dataset Transitions | 9,561 |
| Total Agent Evaluation Episodes | 500 |
| Automated Tests | 9/9 Passed |

These findings represent an initial single-training-seed study within the MiniGrid-DoorKey-5x5 simulation environment.

## Research Objectives

- Investigate visual representation learning for embodied agents.
- Compare learned policies against non-learning exploration baselines.
- Evaluate the impact of episodic environmental memory.
- Learn action-conditioned predictive representations of environmental dynamics.
- Develop lightweight vision-language policy architectures.
- Establish reproducible AI experimentation pipelines.

## System Architecture

```mermaid
flowchart TD
    A[MiniGrid Environment] --> B[RGB Observation]
    A --> C[Mission Instruction]
    B --> D[CNN Vision Encoder]
    C --> E[GRU Text Encoder]
    D --> F[PPO Actor-Critic Policy]
    D --> G[Multimodal Fusion]
    E --> G
    G --> H[Multimodal Policy]
    F --> I[Agent Action]
    H --> I
    I --> A
    B --> J[Environmental Memory]
    J --> K[Memory-Assisted Exploration]
    K --> I
    D --> L[Latent Transition Model]
    I --> L
    L --> M[RGB Image Decoder]
    M --> N[Predicted Future Observation]
```

The diagram represents the modular research architecture. The PPO, memory-assisted, multimodal, and world model components are separate experimental implementations rather than a single jointly trained system.

## Experimental Results

### 1. Reinforcement Learning

A custom convolutional vision encoder was integrated with Proximal Policy Optimization using PyTorch and Stable-Baselines3.

| Agent | Episodes | Success Rate | Mean Reward | Mean Steps |
|---|---:|---:|---:|---:|
| Random | 100 | 6% | 0.0294 | 194.81 |
| Heuristic | 100 | 33% | 0.1527 | 173.40 |
| Memory Disabled | 100 | 32% | 0.1409 | 175.81 |
| Memory Enabled | 100 | 4% | 0.0344 | 193.24 |
| **PPO** | **100** | **100%** | **0.9557** | **9.84** |

The PPO agent completed all 100 evaluation episodes successfully following 102,400 training timesteps.

Training was conducted using a GitHub-hosted CPU runner in approximately 8 minutes and 51 seconds.

### Baseline Agent Performance

![Baseline Success Rate](results/figures/success_rate.png)

The original figure compares the four non-learning baseline configurations. PPO results are reported separately in the table above.

### Mean Cumulative Reward

![Mean Reward](results/figures/mean_reward.png)

### Episode Length

![Mean Episode Length](results/figures/mean_episode_length.png)

## 2. Action-Conditioned World Model

The predictive world model learns to estimate the next visual observation from a current RGB image and a discrete agent action.

### Architecture

- CNN observation encoder
- 128-dimensional latent representation
- Learned action embeddings
- Residual latent transition network
- Convolutional RGB image decoder
- Prediction and reconstruction objectives

### Dataset

| Split | Transitions |
|---|---:|
| Training | 5,561 |
| Validation | 2,000 |
| Held-out Test | 2,000 |
| Total | 9,561 |

### Prediction Performance

| Metric | Result |
|---|---:|
| Best Validation Epoch | 7 |
| Best Validation MSE | 0.00197609 |
| Held-out Test MSE | 0.00160699 |
| Persistence Baseline MSE | 0.01493263 |
| Relative MSE Reduction | 89.24% |

![World Model Training](results/figures/world_model_training.png)

The world model substantially reduced single-step prediction error relative to the persistence baseline.

Multi-step prediction accuracy and model-based planning remain future research objectives.

## 3. Environmental Memory Ablation

Environmental memory was evaluated using identical episode seed ranges for memory-enabled and memory-disabled exploration policies.

| Metric | Without Memory | With Memory |
|---|---:|---:|
| Success Rate | 32% | 4% |
| Mean Reward | 0.140855 | 0.034420 |
| Mean Episode Length | 175.81 | 193.24 |
| Action Selection Latency | 0.007279 ms | 0.543684 ms |

![Action Selection Latency](results/figures/mean_latency_ms.png)

The implemented memory strategy reduced success by 28 percentage points and increased action selection latency by approximately 74.7 times.

This negative experimental finding motivates further investigation into efficient memory retrieval, learned memory representations, and memory-aware decision-making.

## 4. Multimodal Vision-Language Architecture

A lightweight multimodal policy combines visual observations and natural language mission instructions.

### Components

- CNN visual encoder
- Mission tokenizer
- GRU language encoder
- Multimodal feature fusion
- Action prediction head
- State value prediction head
- Language ablation capability

The architecture passed functional and gradient validation tests. Task-specific multimodal training has not yet been conducted.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Reinforcement Learning | Stable-Baselines3, PPO |
| Computer Vision | CNN, RGB Image Processing |
| Natural Language Processing | Tokenization, GRU |
| Simulation | Gymnasium, MiniGrid |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Experiment Configuration | YAML |
| Testing | Pytest |
| CI/CD | GitHub Actions |
| Experiment Tracking | TensorBoard, JSON, CSV |
| Computing | CPU, Optional CUDA Support |

## Repository Structure

```text
embodiedvision-ai/
├── .github/workflows/
│   ├── ci.yml
│   └── research.yml
├── agents/
├── configs/
├── datasets/
├── environments/
├── evaluation/
├── models/
├── research/
│   └── research_report.md
├── results/
│   ├── figures/
│   └── Experimental results and metadata
├── tests/
├── training/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/lgcchandu/embodiedvision-ai.git
cd embodiedvision-ai
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Automated Tests

```bash
python -m pytest tests/ -v
```

### Validate the Simulation

```bash
python -m environments.gridworld
```

### Benchmark Baseline Agents

```bash
python -m evaluation.evaluate_agents --episodes 100 --seed 30000
```

### Train the PPO Agent

```bash
python -m training.train_ppo --timesteps 102400 --seed 42
```

### Generate World Model Datasets

```bash
python -m datasets.generate_transitions --episodes 30 --seed 42 --split train

python -m datasets.generate_transitions --episodes 10 --seed 10000 --split validation

python -m datasets.generate_transitions --episodes 10 --seed 20000 --split test
```

### Train the World Model

```bash
python -m training.train_world_model --epochs 10 --batch-size 32 --seed 42
```

### Evaluate World Model Predictions

```bash
python -m evaluation.evaluate_world_model
```

### Generate Research Figures

```bash
python -m evaluation.visualize_results
```

## Reproducible Research

The repository includes two automated GitHub Actions workflows:

- **CI Workflow:** Dependency installation, syntax checks, automated tests, baseline smoke testing, and figure generation.
- **Research Workflow:** Baseline benchmarking, PPO training and evaluation, world model dataset generation, predictive model training, and held-out evaluation.

Experimental metadata includes:

- Random seeds
- Training configurations
- Dependency versions
- Hardware information
- Source commit hash
- Evaluation records
- Training convergence metrics

For browser-based execution, navigate to the Actions tab and manually run the research workflow.

## Research Documentation

- [Full Research Report](research/research_report.md)
- [Experimental Results](results/)
- [Research Figures](results/figures/)
- [Agent Benchmark Results](results/agent_summary.csv)
- [PPO Evaluation](results/ppo_evaluation.json)
- [World Model Evaluation](results/world_model_test.json)
- [GitHub Actions](https://github.com/lgcchandu/embodiedvision-ai/actions)

## Research Limitations

- Experiments use a single model training seed.
- Evaluation is restricted to a small simulated environment.
- Different environment seeds do not guarantee unique layouts.
- The multimodal policy remains untrained.
- World model evaluation focuses on single-step pixel prediction.
- Action conditioning has not been independently ablated.
- World model-based planning remains unimplemented.
- Real-world robotics performance has not been evaluated.
- Findings have not undergone peer review.

## Future Research Directions

- [ ] Multi-seed reinforcement learning experiments
- [ ] Generalization to larger simulation environments
- [ ] Efficient environmental memory retrieval
- [ ] Learned recurrent memory architectures
- [ ] Action-free versus action-conditioned prediction ablation
- [ ] Multi-step world model evaluation
- [ ] Latent-space model-based planning
- [ ] Multimodal policy training in BabyAI environments
- [ ] Continual learning and environmental adaptation
- [ ] GPU-accelerated experimentation

## References

1. Schulman et al. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347

2. Ha and Schmidhuber (2018). World Models. https://arxiv.org/abs/1803.10122

3. Hafner et al. (2019). Learning Latent Dynamics for Planning from Pixels. https://arxiv.org/abs/1811.04551

4. Chevalier-Boisvert et al. (2023). MiniGrid & MiniWorld: Modular & Customizable Reinforcement Learning Environments for Goal-Oriented Tasks.

5. Raffin et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. Journal of Machine Learning Research.

## Author

**Lohit Chandu Golli**

PhD Student — Technology & Artificial Intelligence

M.S. Computer Science — Northern Arizona University

Research Interests:

- Embodied Artificial Intelligence
- Agentic AI
- Reinforcement Learning
- Predictive World Models
- Multimodal Learning
- Computer Vision
- Intelligent Systems

GitHub: https://github.com/lgcchandu

## License

This project is released under the MIT License.

See [LICENSE](LICENSE) for details.

---

This is an independent research prototype. It is not affiliated with, sponsored by, or endorsed by NVIDIA or any other organization mentioned in the research context.
