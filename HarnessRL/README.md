# HarnessRL

The official repository for "HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL".

[Paper (arXiv)](https://arxiv.org/abs/2610.26426)

## News
- [2026.12] Our paper has been accepted to ICLR 2027.
- [2026.10] Paper released on [arXiv](https://arxiv.org/abs/2610.26426).

## Overview

In open-ended RL (medical QA, science, creative writing, role-play, and instruction following), policy behavior changes throughout training while rubric-based setups remain fixed. Auditing a 500-step rubric-based GRPO run shows that 61.6% of rollout pairs carry broken learning signals: blind criteria where all rollouts fail (12.0%), saturated tasks where all rollouts pass (15.6%), and spurious criteria where rubric scores diverge from true response quality (34.0%).

HarnessRL treats the training setup as a co-evolving harness $\mathcal{H}_t = (p_t, g_t, c_t)$ covering task sampling, rollout guidance, and rubric criteria. A dual-index memory stores per-task history and cross-task reference trajectories, and a Just-in-Time (JIT) Critic checks proposed harness edits on the current frozen policy before committing them.

![Overview of HarnessRL](assets/motivation.png)

## Method

At each update step, the Harness Evolver attributes failures from memory, proposes edits to sampling weights, temporary rollout guidance, or rubrics, and validates them with the JIT Critic inside calibrated acceptance bands. Temporary guidance is withdrawn once mastered and removed completely at evaluation time.

![HarnessRL Pipeline](assets/pipeline-elegant.png)

## Main Results

Results on Qwen3.5-4B and Qwen3.5-9B across five open-ended domains (In-Domain) and five out-of-distribution benchmarks (MedQA, GPQA-Diamond, WritingBench, RoleBench, IFBench):

| Method | Qwen3.5-4B ID | Qwen3.5-4B OOD | Qwen3.5-9B ID | Qwen3.5-9B OOD |
| :--- | :---: | :---: | :---: | :---: |
| GRPO (static rubric) | 57.8 | 43.9 | 63.6 | 51.4 |
| RuscaRL | 60.8 | 44.3 | 65.8 | 51.7 |
| SkillRL | 60.4 | 44.6 | 65.4 | 52.0 |
| EvoRubric | 60.7 | 46.2 | 65.9 | 53.5 |
| AMARIS | 60.9 | 46.5 | 66.0 | 53.8 |
| AMARIS++ | 61.5 | 47.0 | 66.6 | 54.2 |
| **HarnessRL** | **64.5** | **49.8** | **69.5** | **57.3** |

Although HarnessRL uses 1.6x more compute per step than vanilla GRPO, it reaches its peak OOD checkpoint at step 250 in 17.5 cluster hours, compared to 20.4 cluster hours (step 475) for GRPO.

![Training Efficiency](assets/fig-efficiency.png)

## Code Release

Training code and evaluation scripts are being prepared for release.

## Citation

If you find this work helpful, please cite:

```bibtex
@inproceedings{wang2027harnessrl,
  title={HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL},
  author={Wang, Xiaoqiang and Lin, Ting-En and Wu, Yuchuan and Zhang, Pinyi and Kang, Caixin and Li, Ling and Qiu, Bingxue and Ye, Jieping and Li, Yongbin and Liu, Bang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://arxiv.org/abs/2610.26426}
}
```
