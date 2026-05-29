# Step-Level Diagnosis of Perspective-Taking in VLMs

This repository contains the code used for the internship research project:
**"Step-Level Diagnosis of Perspective-Taking in VLMs"** (25W Interns' Exit Talk, Minseo Kim).

---

## Research Overview

Visual perspective-taking is the ability to reason about how scenes and object relations change under viewpoint transformation. While VLMs perform well on general visual understanding, they struggle with viewpoint-based spatial reasoning.

Most prior work only measures **final accuracy**, which makes it impossible to identify *where* in the multi-step reasoning process the failure occurs.

This project decomposes perspective-taking into discrete steps and diagnoses bottlenecks at each step:

```
[Step 1] Extract front-view spatial relations from image
    ↓
[Step 2-1] Implicitly reuse extracted spatial relations
    ↓
[Step 2-2] Apply viewpoint transformation (180°, 90°L, 90°R)
    ↓
[Step 3] Select answer based on transformed relations
```

### Key Findings

**Bottleneck 1** — Failure in implicit reuse of front-view relations (Step 2-1):
- Models extract front-view relations correctly (Step 1: ~90%+ accuracy)
- But performance drops sharply when models must apply transformation without being told the front-view relations (Step 2-1+2-2 combined: ~40–50%)
- When front-view relations are explicitly provided, performance recovers (Step 2-2 alone: ~95%+)

**Bottleneck 2** — Condition-dependent failures within viewpoint transformation:
- Coarse breakdown by viewpoint angle or relation type shows no clear pattern
- Fine-grained analysis (viewpoint × relation) reveals a consistent drop for `90°R → LEFT` across all models (14–33%)
- Bottlenecks depend on specific *combinations* of transformation angle and relation type

---

## Benchmark

All experiments use **[SpinBench](https://github.com/ZhangYuyou-10/SpinBench)** — a diagnostic benchmark for visual perspective-taking that provides:
- Clearly defined viewpoint transformations: `T ∈ {90°L, 180°, 90°R}`
- Spatial relation queries: `Q ∈ {LEFT, CLOSER}`
- Up to 6 questions per scene (all viewpoint × relation combinations)
- Controlled variables and reduced dataset bias

**Models evaluated:** InternVL2.5-8B, InternVL3-8B, Qwen2.5-VL-7B-Instruct

---

## Repository Structure

```
Step-Level_Diagnosis_of_Perspective-Taking_in_VLMs/
├── eval/
│   ├── run_benchmark.py               # Main evaluation script (standard & reasoning modes)
│   ├── vl_benchmark_evaluator.py      # VLM inference engine (lmdeploy-based)
│   ├── run_benchmark_front_grounding.py  # Experiment A+B: front-view grounding + rule-based transformation
│   └── model_config.py                # Model TP and backend configuration
│
├── analysis/
│   ├── visualize_3cond.py             # Visualize 3-condition experiment (Bottleneck 1 diagnosis)
│   ├── analyze_premise_comparison.py  # Fine-grained 6-condition breakdown (Bottleneck 2 diagnosis)
│   ├── analyze_by_category.py         # Category-level accuracy summary
│   └── split_by_category.py           # Split benchmark data by task category
│
├── requirements.txt
└── README.md
```

---

## Experimental Setup

### Bottleneck 1: Implicit Reuse of Front-View Relations

Three conditions evaluated on the same front-view image:

| Condition | What is tested | Maps to step |
|-----------|---------------|--------------|
| **Case 1** (front-view grounding) | Extract spatial relations from image | Step 1 |
| **Case 2** (normal perspective-taking) | Answer viewpoint transformation questions without explicit relations | Step 2-1 + 2-2 |
| **Case 3** (explicit premise) | Answer viewpoint transformation questions *with* front-view relations provided in prompt | Step 2-2 only |

**Run Case 2 (standard evaluation):**
```bash
CUDA_VISIBLE_DEVICES=0 python eval/run_benchmark.py \
    --model_path OpenGVLab/InternVL2_5-8B \
    --tp 1 \
    --test_file data/split_by_category/perspective_taking_wo_premise.jsonl \
    --output_dir results/cond2 \
    --output_suffix cond2_nopremise_image
```

**Run Case 3 (with explicit premise):**
```bash
CUDA_VISIBLE_DEVICES=0 python eval/run_benchmark.py \
    --model_path OpenGVLab/InternVL2_5-8B \
    --tp 1 \
    --test_file data/split_by_category/perspective_taking_w_premise.jsonl \
    --output_dir results/cond3 \
    --output_suffix cond3_premise_image
```

**Run Case 1 (front-view grounding + rule-based transformation):**
```bash
CUDA_VISIBLE_DEVICES=0 python eval/run_benchmark_front_grounding.py \
    --model_path OpenGVLab/InternVL2_5-8B \
    --tp 1 \
    --test_file data/split_by_category/perspective_taking_wo_premise.jsonl \
    --output_dir results/grounding \
    --output_suffix grounding
```

**Visualize 3-condition comparison:**
```bash
python analysis/visualize_3cond.py \
    --cond1 results/grounding/InternVL2_5-8B_grounding.jsonl \
    --cond2 results/cond2/InternVL2_5-8B_cond2_nopremise_image.jsonl \
    --cond3 results/cond3/InternVL2_5-8B_cond3_premise_image.jsonl \
    --output results/3cond_comparison.html \
    --model_name InternVL2_5-8B
```

---

### Bottleneck 2: Fine-Grained Analysis by Viewpoint × Relation

Compares `with_premise` vs `without_premise` across all 6 fine-grained conditions:
- `{back, left, right} × {LEFT-query, CLOSER-query}`

```bash
python analysis/analyze_premise_comparison.py \
    --wpremise_dir  results/cond3 \
    --wopremise_dir results/cond2 \
    --output        results/premise_comparison.html
```

The output HTML shows:
- 6 fine-grained accuracy cells (viewpoint × relation)
- 3 by-viewpoint aggregations
- 2 by-relation aggregations
- Overall accuracy + delta (w\_premise − wo\_premise)

---

### Category-Level Summary

```bash
python analysis/analyze_by_category.py \
    --result_file results/cond2/InternVL2_5-8B_cond2_nopremise_image.jsonl
```

---

## Setup

```bash
conda create -n spinbench python=3.11
conda activate spinbench
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -r requirements.txt
pip install lmdeploy
```

Download the SpinBench dataset from [HuggingFace](https://huggingface.co/datasets/YuyouZhang/SpinBench) and place it under `data/`.

---

## Results Summary

| Model | Case 1 (Step 1) | Case 2 (Step 2-1+2-2) | Case 3 (Step 2-2) |
|-------|:--------------:|:--------------------:|:----------------:|
| InternVL2.5-8B | ~87% | ~43% | ~97% |
| InternVL3-8B | ~89% | ~49% | ~99% |
| Qwen2.5-VL-7B | ~97% | ~47% | ~97% |

Fine-grained breakdown (Case 2, `wo_premise`):

| | Back→LEFT | Back→CLOSER | 90°L→LEFT | 90°L→CLOSER | **90°R→LEFT** | 90°R→CLOSER |
|---|:---------:|:-----------:|:---------:|:-----------:|:-----------:|:-----------:|
| InternVL2.5-8B | 100% | 93.9% | 69.6% | 44.6% | **33.1%** | 80.4% |
| InternVL3-8B | 99.3% | 98.6% | 83.8% | 45.9% | **14.9%** | 86.5% |
| Qwen2.5-VL-7B | 93.9% | 100% | 85.1% | 79.7% | **14.9%** | 60.8% |

The `90°R → LEFT` condition is a consistent bottleneck across all models.

---
<!-- 
## Citation

This work uses SpinBench:
```bibtex
@article{zhang2025spinbench,
  title={SpinBench: Perspective and Rotation as a Lens on Spatial Reasoning in VLMs},
  author={Zhang, Yuyou and Corcodel, Radu and Hori, Chiori and Cherian, Anoop and Zhao, Ding},
  journal={arXiv preprint arXiv:2509.25390},
  year={2025}
}
``` -->
