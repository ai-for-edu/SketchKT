<div align="center">

<h1>SketchKT</h1>

<h3>Benchmarking Student Sketches for Temporal and Progress-Verified Knowledge Tracing</h3>

**KDD 2027** &mdash; 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (Datasets and Benchmarks Track)

Yuqiu Deng<sup>1,2</sup> &nbsp;&nbsp;
Chaoli Zhang<sup>3,&dagger;</sup> &nbsp;&nbsp;
Tianlong Xu<sup>4</sup> &nbsp;&nbsp;
Xinliang Zhou<sup>5</sup> &nbsp;&nbsp;
Haoyang Li<sup>1</sup> &nbsp;&nbsp;
[Qingsong Wen](https://sites.google.com/site/qingsongwen8)<sup>4,&dagger;</sup>

<sup>1</sup>Squirrel Ai Learning (Shanghai, China) &nbsp;&nbsp;
<sup>2</sup>The University of Hong Kong (Hong Kong, China)<br>
<sup>3</sup>Zhejiang Key Laboratory of Intelligent Education Technology and Application, Zhejiang Normal University (Jinhua, Zhejiang, China)<br>
<sup>4</sup>Squirrel Ai Learning (Bellevue, USA) &nbsp;&nbsp;
<sup>5</sup>Nanyang Technological University (Singapore)

<sup>&dagger;</sup>Corresponding authors

[![Paper](https://img.shields.io/badge/Paper-PDF-red?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](paper/SketchKT_KDD2027.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-ffd21e?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/datasets/wythedee/SketchKT)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-HuggingFace-ff9d00?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/wythedee/SketchKT-PVKT)
[![Code License](https://img.shields.io/badge/Code_License-MIT-green?style=for-the-badge)](LICENSE)
[![Data License](https://img.shields.io/badge/Data_License-CC_BY--NC_4.0-blue?style=for-the-badge)](https://huggingface.co/datasets/wythedee/SketchKT)

</div>

<p align="center">
  <img src="figs/overview.png" width="100%" alt="SketchKT Overview"/>
</p>

## ✨ Highlights

- 🎯 **First Student-Sketch KT Benchmark** &mdash; Links naturally generated handwritten mathematical sketches with structured learning records across **423,712 interactions** from **973 students**.
- 🔀 **Two Complementary Tasks** &mdash; **Progress-Verified KT (PVKT)** for single-interaction answer recovery and correctness verification from answer-masked sketches, and **Temporal KT** for longitudinal prediction augmented with aligned historical sketches.
- 🧠 **Strong VLM Baselines (PVKT)** &mdash; Two-stage SFT + evidence-aware RFT on Qwen3.5 boosts our 9B model to **76.40% BAcc** and **51.64% Exact** on the 304-item human-verified test set, surpassing GPT-5 on BAcc (+2.66 pp).
- 📈 **Consistent Temporal Gains Across 10 KT Backbones** &mdash; Injecting aligned historical sketches via a uniform 512-d trainable adapter improves **all 10** pyKT backbones, raising mean BAcc by **+4.65 pp** (62.07% &rarr; 66.72%) and ROC-AUC by **+6.08 pp** (67.29% &rarr; 73.37%), with strict correspondence controls confirming reliance on authentic visual pairing.

---

## 📖 Overview

**SketchKT** integrates free-form student scratch work&mdash;intermediate calculations, geometric figures, revisions, and partial derivations&mdash;into knowledge tracing. Instead of relying solely on binary correctness logs, SketchKT evaluates both how accurately models interpret visible student reasoning and how much historical sketches improve future performance prediction.

<table>
<tr>
<td width="50%" valign="top">

### 🔍 Progress-Verified KT (PVKT)
Given a math problem, knowledge concepts, reference answer (*TrueRef*; omitted in *NoRef*), and an **answer-masked student sketch**, generate:
1. Per-concept KC mastery states & sketch-grounded reasoning (`<think>`)
2. Recovered student answer (`<student_answer>`)
3. Final correctness verdict (`<answer>`)

**Metrics:** Balanced Accuracy (BAcc), Student-Answer Exact Match (Exact), F1

</td>
<td width="50%" valign="top">

### 📈 Temporal KT
Given a student's completed interaction history (questions, KCs, past responses) augmented with **aligned historical sketch embeddings** strictly from past steps ($i < t$, zero target-side visual leakage), predict correctness on the next target question $q_{u,t}$.

Evaluated across **10 established KT backbones** spanning recurrent (`DKT`, `DKT+`), memory (`DKVMN`, `SKVMN`), and attention (`AKT`, `SAINT`, `SAKT`, `SimpleKT`, `RobustKT`, `StableKT`) families.

**Metrics:** BAcc, ROC-AUC, F1, Precision (3-seed mean)

</td>
</tr>
</table>

<p align="center">
  <img src="figs/method.png" width="95%" alt="SketchKT Modeling Pipelines"/>
</p>

<details>
<summary><b>🔧 Two-Stage PVKT Training Pipeline (SFT + Evidence-Aware RFT)</b></summary>
<p align="center">
  <img src="figs/pvkt_training.png" width="70%" alt="PVKT Two-Stage Training"/>
</p>
</details>

---

## 📦 Dataset

The de-identified dataset is hosted on Hugging Face: **[wythedee/SketchKT](https://huggingface.co/datasets/wythedee/SketchKT)** (requires manual approval under CC BY-NC 4.0 and `DATA_USAGE.md`).

### Task Statistics

| Task | Split / Subset | Students | Windows / Examples | Interactions / Balance |
|------|----------------|---------:|-------------------:|-----------------------:|
| **PVKT** | Matched candidates | &mdash; | 5,404 | 2,702 correct / 2,702 incorrect |
| **PVKT** | Human-verified main test | &mdash; | 304 (285 groups) | 163 correct / 141 incorrect |
| **Temporal KT** | Training | 786 | 8,054 | 341,281 |
| **Temporal KT** | Validation | 87 | 993 | 41,699 |
| **Temporal KT** | Test | 100 | 953 | 40,732 |
| **Temporal KT** | **Total** | **973** | **10,000** | **423,712** |

### Download & Unpack

After your access request on Hugging Face is approved:

```bash
huggingface-cli login
huggingface-cli download wythedee/SketchKT \
    --repo-type dataset \
    --local-dir data/SketchKT

# Unpack Temporal KT sketch image shards (creates data/SketchKT/scratch_images/)
cd data/SketchKT
for f in scratch_archives/*.tar.gz; do tar -xzf "$f"; done
```

---

## 🏆 Benchmark Results

### Progress-Verified KT (304-Example Main Test Set, TrueRef, %)

| Rank | Model | #Params | BAcc &uarr; | Exact &uarr; | F1 &uarr; |
|:----:|-------|:-------:|:-----------:|:------------:|:---------:|
| 🥇 | **Ours (9B)** | 9B | **76.40** | **51.64** | 78.55 |
| 🥈 | GPT-5 | &mdash; | 73.74 | 51.32 | **80.62** |
| 🥉 | **Ours (4B)** | 4B | 71.77 | 48.03 | 74.32 |
| 4 | Qwen3.5-9B | 9B | 56.87 | 32.89 | 60.84 |
| 5 | Qwen3.6-35B-A3B | 35B | 56.49 | 43.09 | 70.02 |
| 6 | GPT-4o | &mdash; | 56.20 | 47.70 | 70.86 |
| 7 | Qwen3.5-4B | 4B | 51.19 | 25.00 | 45.88 |
| 8 | CLIP ViT-L/14 | 0.4B | 46.13 | &mdash; | 44.44 |
| 9 | CLIP ViT-B/32 | 0.15B | 40.66 | &mdash; | 33.94 |

### Temporal KT (10 pyKT Backbones, 3-Seed Mean, %)

| Backbone | No Sketch BAcc | + Historical Sketch BAcc | + Sketch ROC-AUC | + Sketch F1 | &Delta;BAcc &uarr; |
|----------|:--------------:|:------------------------:|:----------------:|:-----------:|:------------------:|
| **SimpleKT** | 62.58 | **69.56** | 75.74 | 78.30 | **+6.98** |
| **StableKT** | **63.81** | 69.41 | **75.92** | **79.40** | +5.60 |
| **SKVMN** | 62.67 | 68.18 | 74.82 | 77.65 | +5.51 |
| **AKT** | 63.38 | 67.69 | 75.34 | 78.55 | +4.31 |
| **DKVMN** | 61.97 | 67.63 | 74.64 | 77.35 | +5.66 |
| **RobustKT** | 62.58 | 67.43 | 75.26 | 78.25 | +4.85 |
| **SAINT** | 63.34 | 65.37 | 72.18 | 73.14 | +2.03 |
| **DKT** | 59.92 | 65.35 | 70.41 | 74.66 | +5.43 |
| **DKT+** | 60.27 | 63.40 | 69.44 | 76.02 | +3.12 |
| **SAKT** | 60.20 | 63.20 | 69.93 | 76.36 | +3.00 |
| *Average* | *62.07* | *66.72* | *73.37* | *76.97* | ***+4.65*** |

> **Bold** = best per column. Full feature ablations, correspondence controls, OCR/layout controls, and cold-start analyses are reported in the [paper](paper/SketchKT_KDD2027.pdf).

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/ai-for-edu/SketchKT.git
cd SketchKT
pip install -r requirements.txt
```

For pyKT backbone experiments, clone [pykt-toolkit](https://github.com/pykt-team/pykt-toolkit) and point `PYKT_ROOT` to it:

```bash
git clone https://github.com/pykt-team/pykt-toolkit.git third_party/pykt-toolkit
export PYKT_ROOT="$(pwd)/third_party/pykt-toolkit"
```

### 1. Progress-Verified KT (PVKT)

Download our official PVKT LoRA checkpoints from **[wythedee/SketchKT-PVKT](https://huggingface.co/wythedee/SketchKT-PVKT)** (`pvkt-9b-trueref`, `pvkt-9b-noref`, `pvkt-4b-trueref`, `pvkt-4b-noref`) and evaluate via vLLM directly on the Hugging Face test JSONL (`--reference-mode trueref` or `noref`):

```bash
huggingface-cli download wythedee/SketchKT-PVKT --local-dir checkpoints/SketchKT-PVKT

python -m pvkt.eval_vllm \
    --base-model Qwen/Qwen3.5-9B \
    --adapter-path checkpoints/SketchKT-PVKT/pvkt-9b-trueref \
    --dataset-path "data/SketchKT/Progress Verified KT/reviewed304_20261006/test.jsonl" \
    --reference-mode trueref \
    --output-jsonl outputs/pvkt_9b_predictions.jsonl \
    --metrics-json outputs/pvkt_9b_metrics.json
```

<details>
<summary><b>🔧 Complete Two-Stage PVKT Training Pipeline (SFT &rarr; Sampling &rarr; Rubric Filtering &rarr; RFT) &amp; CLIP Baseline</b></summary>

```bash
# Stage 1: LoRA SFT on teacher trajectories (rank 16, alpha 32, lr 1e-4)
MODEL_PATH=Qwen/Qwen3.5-9B \
TRAIN_JSONL=data/pvkt/sft_train.jsonl \
VAL_JSONL=data/pvkt/sft_valid.jsonl \
OUTPUT_DIR=outputs/pvkt_sft_9b \
bash pvkt/train_sft.sh

# Stage 2a: Sample K=16 trajectories per training interaction from the SFT policy (--reference-mode trueref or noref)
python -m pvkt.sample_rft_trajectories \
    --base-model Qwen/Qwen3.5-9B \
    --adapter-path outputs/pvkt_sft_9b/best_checkpoint \
    --dataset-path data/pvkt/rft_pool.jsonl \
    --reference-mode trueref \
    --num-generations 16 \
    --output-jsonl outputs/pvkt_rft_accepted_raw.jsonl \
    --candidates-jsonl outputs/pvkt_rft_candidates.jsonl \
    --summary-json outputs/pvkt_rft_sampling_summary.json

# Stage 2b: Score candidates against Criteria I-V (schema, verdict, consistency, grounding, non-copying)
python -m pvkt.rft_rubric_scorer \
    --source-jsonl data/pvkt/rft_pool.jsonl \
    --candidates-jsonl outputs/pvkt_rft_candidates.jsonl \
    --output-dir outputs/pvkt_rft_scored

# Stage 2c: Corpus-level selection (Criterion VI KC coverage) + SFT replay mixing
python -m pvkt.rft_select_trajectories \
    --source-jsonl data/pvkt/rft_pool.jsonl \
    --scored-candidates-jsonl outputs/pvkt_rft_scored/scored_candidates.jsonl \
    --sft-replay-jsonl data/pvkt/sft_train.jsonl \
    --max-per-kc 8 \
    --output-dir outputs/pvkt_rft_selected

# Stage 2d: Evidence-aware RFT fine-tuning (lr 2e-6)
MODEL_PATH=Qwen/Qwen3.5-9B \
SFT_ADAPTER=outputs/pvkt_sft_9b/best_checkpoint \
RFT_TRAIN_JSONL=outputs/pvkt_rft_selected/rft_mixed_train.jsonl \
RFT_VAL_JSONL=outputs/pvkt_rft_selected/rft_mixed_valid.jsonl \
OUTPUT_DIR=outputs/pvkt_rft_9b \
bash pvkt/train_rft.sh

# CLIP ViT-B/32 & ViT-L/14 classifier baseline (Table 4)
python -m pvkt.train_clip_classifier --help
```
</details>

### 2. Temporal KT

Precompute frozen 512-d CLIP ViT-B/32 sketch embeddings, export strictly causal (`i < t`) feature splits, verify zero target-side leakage, and run any of the 10 pyKT backbones (`dkt`, `dkt_plus`, `dkvmn`, `skvmn`, `sakt`, `saint`, `akt`, `simplekt`, `stablekt`, `robustkt`) with historical sketch features and correspondence controls:

```bash
# Step 1: Precompute frozen 512-d CLIP ViT-B/32 visual & question embeddings
python -m tkt.precompute_clip_embeddings \
    --dataset-dir data/temporal \
    --clip-model-name-or-path openai/clip-vit-base-patch32 \
    --output-dir data/cache/clip-vit-base-patch32

# Step 2: Export Temporal KT splits & strictly causal (zero-leakage) sidecars
python -m tkt.export_pykt_features --help

# Step 3: Train & evaluate any pyKT backbone with aligned historical sketches
python -m tkt.run_pykt_baseline \
    --pykt-root third_party/pykt-toolkit \
    --export-root data/temporal_export \
    --row-sidecar-root data/temporal_export/feature_sidecars \
    --image-embedding-cache data/cache/clip-vit-base-patch32/scratch_image_embeddings.pt \
    --model-alias simplekt \
    --model-name simplekt \
    --feature-setting image_masked \
    --control-mode strict_target_scratch_missing \
    --seed 42 \
    --output-dir outputs/tkt_simplekt_sketch_seed42

# Optional: Run correspondence controls (Table 8) or counterfactual zero-leakage check
python -m tkt.make_history_image_controls --help
python -m tkt.check_zero_leakage --help
```

<details>
<summary><b>🔧 Causal Decoder KT & Auxiliary KC-State Extraction</b></summary>

```bash
# Causal Decoder KT baseline
python -m tkt.train_causal_decoder_kt --help

# Extract structured KC-state labels from PVKT traces via vLLM
python -m scripts.extract_kc_state_vllm \
    --pvkt-predictions-jsonl outputs/pvkt_9b_predictions.jsonl \
    --public-inputs-jsonl data/temporal_pvkt_inputs.jsonl \
    --output-jsonl outputs/pvkt_kc_state_labels.jsonl \
    --model-path Qwen/Qwen3.6-35B-A3B

# Convert KC-state annotations into Temporal KT feedback features
python -m scripts.convert_kc_feedback --help
```
</details>

---

## 📁 Repository Structure

```text
SketchKT/
├── paper/
│   └── SketchKT_KDD2027.pdf          # KDD 2027 Camera-Ready paper
├── figs/
│   ├── overview.png                  # Benchmark overview (Figure 1)
│   ├── method.png                    # PVKT & Temporal KT pipelines (Figure 2)
│   └── pvkt_training.png             # Two-stage PVKT training (Figure 3)
├── pvkt/
│   ├── eval_vllm.py                  # vLLM evaluation (TrueRef/NoRef, HF JSONL, BAcc/Exact/F1)
│   ├── sample_rft_trajectories.py    # Stage 2a: K=16 trajectory sampling via vLLM
│   ├── rft_verifier.py               # Answer normalizer, XML parser & verifiable rubric checks
│   ├── rft_rubric_scorer.py          # Stage 2b: Rubric scoring (Criteria I-V)
│   ├── rft_select_trajectories.py    # Stage 2c: KC-coverage selection (Criterion VI) & SFT replay
│   ├── train_sft.sh                  # Stage 1: LoRA SFT script (ms-swift)
│   ├── train_rft.sh                  # Stage 2d: Evidence-aware RFT script
│   └── train_clip_classifier.py      # CLIP ViT-B/32 & ViT-L/14 classifier baseline
├── tkt/
│   ├── precompute_clip_embeddings.py # Frozen 512-d CLIP ViT-B/32 visual & text embeddings
│   ├── export_baselines.py           # Temporal KT split exporter
│   ├── export_pykt_features.py       # Zero-leakage modality & feature cache exporter for pyKT
│   ├── make_strict_sidecars.py       # Structural target-masking & permutation sidecar builder
│   ├── make_history_image_controls.py# Leakage-free correspondence & retention control builder
│   ├── check_zero_leakage.py         # Counterfactual target-image invariance audit script
│   ├── pykt_feature_settings.py      # 10 pyKT backbones, modality & control configs
│   ├── pykt_feature_adapter.py       # 512-d trainable historical-sketch adapter
│   ├── run_pykt_baseline.py          # Main Temporal KT training & evaluation runner
│   ├── train_causal_decoder_kt.py    # Causal decoder KT baseline
│   ├── train_factorized_kt.py        # Factorized KT baseline
│   ├── train_scratch_profile_kt.py   # Scratch-profile KT baseline
│   ├── train_hitskt_date.py          # Calendar-day HiTSKT comparison baseline
│   ├── selected_targets.py           # Target window utilities
│   ├── kc_utils.py                   # Knowledge-concept normalization utilities
│   └── resource_fingerprints.py      # Run & dataset fingerprinting
├── scripts/
│   ├── extract_kc_state_vllm.py      # PVKT thinking-text KC-state extractor
│   └── convert_kc_feedback.py        # KC-state to Temporal KT feature converter
├── requirements.txt
└── LICENSE
```

---

## 📄 Citation

If you find SketchKT useful in your research, please cite our KDD 2027 paper:

```bibtex
@inproceedings{deng2027sketchkt,
  title     = {SketchKT: Benchmarking Student Sketches for Temporal and
               Progress-Verified Knowledge Tracing},
  author    = {Deng, Yuqiu and Zhang, Chaoli and Xu, Tianlong and Zhou, Xinliang
               and Li, Haoyang and Wen, Qingsong},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge
               Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871577}
}
```

## ⚖️ License & Responsible Use

- **Code** in this repository is released under the [MIT License](LICENSE).
- **Dataset** hosted on [Hugging Face (`wythedee/SketchKT`)](https://huggingface.co/datasets/wythedee/SketchKT) is released separately under **CC BY-NC 4.0** and governed by `DATA_USAGE.md`, which prohibits re-identification and restricts use to non-commercial educational research.
