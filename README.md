# Cure-SFT: Diagnostic-Guided Data Curation for Instruction Tuning （ICML 2026）

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-Comming_Soon-b31b1b?style=flat-square)]()
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg?style=flat-square)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)]()

</div>

## Overview

![](images/Framework.jpg)

Our study puts forth a coarse-to-fine, diagnostic-guided method for instruction data curation to simultaneously maintain data quality, diversity, and distributional consistency by explicitly disentangling semantic redundancy from quality defects. We target a specific category of training instances designated as "fixable" samples—data fragments that retain core semantic value but exhibit localized deficiencies. At the heart of our research is the hypothesis that instruction data quality is not a binary "usable" versus "unusable" state, but rather a multi-state structure where valuable yet imperfect data can be repaired rather than simply discarded or uniformly rewritten.

---

## Repository Structure

```
Cure-SFT/
├── README.md
└── Code/
    ├── requirements.txt
    └── src/
        ├── train_alpaca.py              # LoRA fine-tuning
        ├── data_curation/
        │   ├── geometric_sampler.py     # Stage 1: Diverse subset selection
        │   ├── diagnostic_triage.py     # Stage 2: LLM quality diagnosis
        │   ├── target_remediation.py    # Stage 3: Targeted response repair
        │   └── merge_data.py            # Stage 4: Final dataset assembly
        └── eval/
            ├── eval_generation.py       # Batch evaluation on test sets
            └── generate_alpaca.py       # AlpacaEval benchmark generation
```

---

## Installation

### Requirements

- Python 3.10+
- CUDA-compatible GPU(s)
  - **Data curation** (Stages 2–3): ≥2 GPUs with ~48GB VRAM each (for Qwen2.5-72B-AWQ)
  - **Training**: Single GPU with ≥24GB VRAM (4-bit QLoRA)

### Setup

```bash
# Clone the repository
git clone https://github.com/As1yk/Cure-SFT.git

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Step-by-Step Pipeline

All scripts are designed to be run sequentially. Each stage's output feeds into the next.

#### Prerequisites

Prepare a raw instruction dataset in JSON format with fields `instruction`, `input`, and `output`:

```json
[
  {
    "instruction": "Explain the concept of gravity.",
    "input": "",
    "output": "Gravity is a force that attracts objects..."
  }
]
```

#### Stage 1: Geometric Sampling

Select a diverse, representative subset from the raw dataset.

```bash
python src/data_curation/geometric_sampler.py \
    --dataset_path train_dataset/alpaca_data.json \
    --output_path alpaca/data/geo_sampled.json \
    --total_samples 520 \
    --n_clusters 228 \
    --min_cluster_size 5
```

#### Stage 2: Diagnostic Triage

```bash
python src/data_curation/diagnostic_triage.py \
    --input_path alpaca/data/geo_sampled.json \
    --model_name Qwen2.5-72B-Instruct-AWQ \
    --output_keep alpaca/data/data_keep.jsonl \
    --output_fix alpaca/data/data_to_fix.jsonl \
    --output_drop alpaca/data/data_dropped.jsonl \
    --gpus 2 \
    --quantization awq_marlin
```

**Outputs:**
- `data_keep.jsonl` — Elite samples (all near-perfect scores)
- `data_to_fix.jsonl` — Reclamation targets (need refinement)
- `data_dropped.jsonl` — Hard failures (discarded)
- `triage_stats.png` — Distribution visualization

#### Stage 3: Targeted Remediation

```bash
python src/data_curation/target_remediation.py \
    --input_path alpaca/data/data_to_fix.jsonl \
    --model_name Qwen2.5-72B-Instruct-AWQ \
    --output_path alpaca/data/data_refined.jsonl \
    --gpus 2 \
    --quantization awq_marlin \
    --max_len 4096
```

#### Stage 4: Merge

```bash
python src/data_curation/merge_data.py \
    --keep_path alpaca/data/data_keep.jsonl \
    --refined_path alpaca/data/data_refined.jsonl \
    --output_path alpaca/data/cure-sft.jsonl
```

#### Stage 5: Training

```bash
python src/train.py
```

**Training configuration:**
- **Base model:** Meta-Llama-3-8B
- **Method:** 4-bit QLoRA (rank=16, alpha=16)
- **LoRA targets:** All attention + MLP projections
- **Epochs:** 3
- **Learning rate:** 2e-4
- **Effective batch size:** 64
- **Max sequence length:** 2048

#### Stage 6: Evaluation

Generate responses for evaluation benchmarks.

```bash
# Batch evaluation on all test sets in test_dataset/
python src/eval/eval_generation.py

# Evaluate a single dataset
python src/eval/eval_generation.py --dataset vicuna_eval.jsonl

# Generate for AlpacaEval benchmark
python src/eval/generate_alpaca.py
```

## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@InProceedings{pmlr-v306-fu26f,
  title     = {Cure-{SFT}: Diagnostic-Guided Data Curation for Instruction Tuning},
  author    = {Fu, Yuankang and Gong, Xinrong and Gong, Chen and Zhang, Tong and Yang, Kaixiang},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {31833--31853},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
}
```


