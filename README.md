# Schema-Native Small Language Models

**Closing the Constrained-Decoding Gap via Grammar-to-Weights Distillation and Failure-Mined GRPO**

*Aqeel Abbas Shah — COMSATS University Islamabad*

[![Qwen2.5-1.5B LoRA](https://img.shields.io/badge/HuggingFace-Qwen2.5--1.5B--LoRA-yellow)](https://huggingface.co/AqeelShah/schema-native-qwen2.5-1.5b-lora)
[![SmolLM2-1.7B LoRA](https://img.shields.io/badge/HuggingFace-SmolLM2--1.7B--LoRA-yellow)](https://huggingface.co/AqeelShah/schema-native-smollm2-1.7b-lora)
[![Dataset](https://img.shields.io/badge/Dataset-JSONSchemaBench-blue)](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

Sub-2B Small Language Models (SLMs) struggle to satisfy real-world JSON Schemas involving regular expressions (`pattern`), numeric/length bounds, and recursive `$ref`/combinators. Inference-time constrained decoding (e.g., XGrammar) helps, but on frozen tiny models it still misses 10.0%–14.3% of schemas, triggers repetition loops, and increases tail latency.

We introduce a **zero-API, single-GPU (24 GB NVIDIA L4)** two-stage post-training pipeline:
1. **Grammar-to-Weights Self-Distillation (SFT):** Harvests 1,307 verified, loop-free, non-stubbed JSON outputs from offline XGrammar decoding on SHA-256 deduplicated `JSONSchemaBench` training schemas (0% test leakage) to warm-start completion-only QLoRA SFT.
2. **Failure-Mined High-Exploration GRPO:** Mines SFT failures to eliminate zero-variance RL groups (`57.7% -> 27.0%`) and optimizes a deterministic partial-credit `jsonschema` reward with anti-stubbing regularization ($G=8, \tau=1.05, \beta=0.01$).

## Pretrained LoRA Adapters

- **Qwen2.5-1.5B-Instruct LoRA:** [AqeelShah/schema-native-qwen2.5-1.5b-lora](https://huggingface.co/AqeelShah/schema-native-qwen2.5-1.5b-lora)
- **SmolLM2-1.7B-Instruct LoRA:** [AqeelShah/schema-native-smollm2-1.7b-lora](https://huggingface.co/AqeelShah/schema-native-smollm2-1.7b-lora)

## Main Results (300 Frozen Stratified Test Schemas, 75/Tier)

| Model & Method | Mask | Simple | Bounds | `$ref`/Comb. | Regex | **Overall Valid** | JSON Valid | Loops | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B** Base (T4) | None | 84.0% | 78.7% | 58.7% | 36.0% | 64.3% | 96.7% | 4 | 8.47s |
| **Qwen2.5-1.5B** M3 SFT (L4) | None | 89.3% | 92.0% | 64.0% | 56.0% | 75.3% | 97.3% | 2 | 3.76s |
| **Qwen2.5-1.5B** M4 Naive GRPO (L4) | None | 89.3% | 92.0% | 68.0% | 56.0% | 76.3% | 98.0% | 2 | 3.73s |
| **Qwen2.5-1.5B M4b Mined GRPO (Ours)** | **None** | **89.3%** | **86.7%** | **80.0%** | **78.7%** | **83.7%** | **98.0%** | **2** | **3.47s** |
| **Qwen2.5-1.5B** Base + XGrammar (T4) | XGrammar | 93.3% | 96.0% | 80.0% | 90.7% | 90.0% | 94.3% | 8 | 8.48s |
| **Qwen2.5-1.5B M4b + XGrammar (Hybrid)** | **XGrammar** | **94.7%** | **98.7%** | **90.7%** | **97.3%** | **95.3%** | **98.0%** | **2** | **3.85s** |
| **SmolLM2-1.7B** Base (L4) | None | 34.7% | 56.0% | 34.7% | 29.3% | 38.7% | 82.0% | 10 | 9.95s |
| **SmolLM2-1.7B Ours (SFT + Mined GRPO)** | **None** | **89.3%** | **86.7%** | **65.3%** | **64.0%** | **76.3%** | **96.7%** | **3** | **3.97s** |
| **SmolLM2-1.7B** Base + XGrammar (L4) | XGrammar | 92.0% | 92.0% | 72.0% | 86.7% | 85.7% | 91.3% | 8 | 6.30s |
| **SmolLM2-1.7B Ours + XGrammar (Hybrid)** | **XGrammar** | **96.0%** | **98.7%** | **74.7%** | **97.3%** | **91.7%** | **96.0%** | **5** | **4.28s** |

![Tier-by-Tier Schema Compliance](figures/fig1_tier_compliance.png)
![GRPO Training Dynamics](figures/fig2_grpo_dynamics.png)
![Efficiency and Stability Gains](figures/fig3_latency_pareto.png)

## Repository Structure

```text
├── notebooks/
│   ├── 00_smoke_test.ipynb              # Environment & XGrammar sanity check
│   ├── 01_baseline_eval.ipynb           # Frozen 300-schema manifest & Qwen baselines
│   ├── 02_data_prep_self_distill.ipynb  # SHA-256 deduplication & zero-API distillation
│   ├── 03_sft_warmup_and_eval.ipynb     # Completion-only QLoRA SFT warmup
│   ├── 04_grpo_pilot.ipynb              # Naive GRPO pilot (zero-variance diagnosis)
│   ├── 04b_grpo_hard_mined.ipynb        # Failure-Mined High-Exploration GRPO + Hybrid eval
│   └── 05b_smollm2_generalization.ipynb # Full SmolLM2-1.7B cross-architecture replication
├── data/
│   └── test_300_manifest.json           # Frozen stratified 300-schema evaluation manifest
├── results/                             # Verified JSON evaluation & training telemetry logs
└── figures/                             # High-resolution paper figures
```

## Citation

```bibtex
@misc{shah2026schemanative,
  title={Schema-Native Small Language Models: Closing the Constrained-Decoding Gap via Grammar-to-Weights Distillation and Failure-Mined GRPO},
  author={Aqeel Abbas Shah},
  year={2026},
  howpublished={COMSATS University Islamabad; GitHub: https://github.com/runtimeaqeel/schema-native-slms}
}
```
