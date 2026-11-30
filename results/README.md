# Experimental Results

This directory contains measured experimental outputs from the initial EmbodiedVision AI research study conducted on November 30, 2026.

## Key Findings

| Metric | Result |
|---|---:|
| PPO task success rate | 100% |
| PPO evaluation episodes | 100 |
| PPO training timesteps | 102,400 |
| Random baseline success rate | 6% |
| Heuristic baseline success rate | 33% |
| World model test MSE | 0.00160699 |
| Persistence baseline MSE | 0.01493263 |
| Relative prediction error reduction | 89.24% |
| Automated tests passed | 9/9 |

## Provenance

Source commit: `dec1c29db97bc93313072fa0cdfce24ab6614abd`

Results were generated through the EmbodiedVision AI Research Experiments GitHub Actions workflow.

## Limitations

These results represent an initial single-training-seed simulation study. They do not establish real-world robotics performance, broad generalization, or statistically robust improvements across training seeds.

For methodology and detailed interpretation, see the [research report](../research/research_report.md).
