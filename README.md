# Object-Centric Action Dynamics with MeanFlow for High-Altitude UAV Navigation

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Jackmei1314/MeanFlowVLN)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-HA--DenseVLN%20Dataset-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Jackmei1314/MeanFlowVLNDataset)

Official implementation of **Object-Centric Action Dynamics with MeanFlow for High-Altitude UAV Navigation**.

---

## Comparative Baselines

[![GitHub Baselines](https://img.shields.io/badge/GitHub-MeanFlowVLN--Baselines-181717?logo=github)](https://github.com/jackmei1314/MeanFlowVLN-Baselines)
[![Hugging Face Baseline Weights](https://img.shields.io/badge/Hugging%20Face-Baseline%20Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Jackmei1314/MeanFlowVLN-Baselines)

Standalone implementations, unified training/evaluation scripts (`run.sh`), and released checkpoints for all comparative baselines evaluated on HA-DenseVLN (**AVDN-TF**, **AVDN-LSTM**, **TG-GAT**, **AerialVLN**, **HETT**, **SatNav / SwiftVLN**, **UrbanNav**, **TravelUAV**, and **Zero-shot VLM baselines**) are maintained in [MeanFlowVLN-Baselines](https://github.com/jackmei1314/MeanFlowVLN-Baselines), with consolidated weights hosted on [Hugging Face](https://huggingface.co/Jackmei1314/MeanFlowVLN-Baselines).

---

## Project Structure

```text
<workspace>/
├── datasets/                        # HA-DenseVLN dataset (downloaded from Hugging Face)
│   ├── annotations/
│   │   └── traj/
│   │       ├── train_data.json
│   │       ├── val_seen_data.json
│   │       ├── val_unseen_data.json
│   │       └── t_unseen_data.json
│   ├── train_images/                # Aerial map .tif images
│   └── labels/                      # Per-map object detection labels (.txt)
└── src/
    ├── logs_final/                  # Released checkpoints and training logs
    │   ├── ckpts/                   # best_val_unseen, last_model
    │   └── logs/                    # train.txt, training_args.json
    ├── third_party/
    │   ├── EUPE/                    # Local EUPE vision backbone repository
    │   └── pretrained_weights/      # EUPE-ViT-B.pt
    └── meanflowVLN/
        ├── main.py                  # Training and evaluation entry point
        ├── run.sh                   # Launch script (eval / train)
        ├── requirements.txt         # Python dependencies
        ├── README.md                # Project documentation
        ├── data/                    # Aerial map simulator and dataset loader
        ├── models/                  # Agent, EUPE/BERT backbones, joint decoder, MeanFlow & losses
        └── utils/                   # Argument parser, difficulty evaluation, metrics, logging, and visualization helpers
```

---

## Environment Setup

Verified environment: **Linux, Python 3.10.18, CUDA 12.8, PyTorch 2.7.1+cu128, Detectron2 0.6** (`conda` environment `Detectron2`).

### 1. Create Conda Environment
```bash
conda create -n Detectron2 python=3.10 -y
conda activate Detectron2
```

### 2. Install PyTorch
Install PyTorch matching your CUDA toolkit (example for CUDA 12.8):
```bash
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

### 3. Install Detectron2
```bash
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

### 4. Install Remaining Dependencies
```bash
cd src/meanflowVLN
pip install -r requirements.txt
```

> **Note:** `bert-base-uncased` is loaded via Hugging Face `transformers`. Ensure internet access or a local Hugging Face cache (`~/.cache/huggingface`) is available on the first run.

---

## Dataset Preparation

[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Jackmei1314%2FMeanFlowVLNDataset-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Jackmei1314/MeanFlowVLNDataset)

Download the dataset from Hugging Face (run from `src/meanflowVLN/`):

```bash
hf download Jackmei1314/MeanFlowVLNDataset \
    --repo-type dataset \
    --local-dir ../../datasets
```

By default, `utils/parser.py` and `run.sh` expect the dataset at `../../datasets` (relative to `src/meanflowVLN/`), matching the layout shown in [Project Structure](#project-structure).
If your dataset or pretrained weights are placed elsewhere, override them with `--root_dir`, `--REPO_DIR`, and `--weights_DIR` (or `DATASET_DIR=...` for `run.sh`).

---

## Pretrained Weights & Checkpoints

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Jackmei1314%2FMeanFlowVLN-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Jackmei1314/MeanFlowVLN)

Download the pretrained EUPE-ViT-B visual backbone and released MeanFlowVLN checkpoint from Hugging Face:

```bash
# Download EUPE-ViT-B weights -> ../third_party/pretrained_weights/EUPE-ViT-B.pt
hf download Jackmei1314/MeanFlowVLN \
    pretrained_weights/EUPE-ViT-B.pt \
    --local-dir ../third_party

# Download released checkpoint & logs -> ../logs_final/
hf download Jackmei1314/MeanFlowVLN \
    --include "logs_final/*" \
    --local-dir ..
```

---

## Training

Training consists of **two stages**:

1. **Stage 1 (Base Model Training)**: Train the VLN backbone and joint detection-action decoder with `--use_flow_query False`.
2. **Stage 2 (MeanFlow Query Training)**: Initialize from the Stage-1 checkpoint and enable `--use_flow_query True`, which freezes all base parameters and trains only the `flow_matching_query` (Improved MeanFlow) module.

> On the first training run, if `./tmp_teacher_obj_info_traj.json` does not exist, it will be automatically built from `datasets/labels/` before training begins.

### Stage 1: Base Model (`use_flow_query=False`)
```bash
conda activate Detectron2
cd src/meanflowVLN
GPU_ID=0 bash run.sh train_stage1
```
Or directly:
```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --output_dir ./logs_stage1 \
    --use_flow_query False
```

### Stage 2: MeanFlow Query Only (`use_flow_query=True`)
```bash
conda activate Detectron2
cd src/meanflowVLN
GPU_ID=0 bash run.sh train_stage2 ./logs_stage1/ckpts/best_val_unseen
```
Or directly:
```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --output_dir ./logs_stage2 \
    --resume_file ./logs_stage1/ckpts/best_val_unseen \
    --use_flow_query True
```

---

## Evaluation (Inference)

All default hyperparameters in `utils/parser.py` are pre-aligned to the `logs_final` configuration.
By default, inference evaluates all three splits (`val_seen`, `val_unseen`, `t_unseen`) and reports two sets of metrics for each split:

1. **Overall Navigation Performance** across the full split.
2. **Difficulty-Stratified Performance (`Easy` / `Medium` / `Hard`)** based on the paper-aligned `endpoint_same_ratio` criterion (ratio of target-class objects to all objects inside the ground-truth destination FoV polygon, partitioned into three balanced instruction-level tiers via `utils/difficulty_eval.py`).

Results are logged to `<output_dir>/logs/valid.txt` and saved as structured JSON to `<output_dir>/logs/eval_summary.json`.

### Option 1: Using `run.sh`
```bash
conda activate Detectron2
cd src/meanflowVLN
bash run.sh eval
```
To specify a GPU, custom checkpoint, or subset of splits:
```bash
GPU_ID=0 EVAL_SPLITS=val_seen,val_unseen,t_unseen bash run.sh eval ../logs_final/ckpts/best_val_unseen
```

### Option 2: Direct Python Command
```bash
conda activate Detectron2
cd src/meanflowVLN
CUDA_VISIBLE_DEVICES=0 python main.py \
    --output_dir ./logs_eval \
    --resume_file ../logs_final/ckpts/best_val_unseen \
    --eval_splits val_seen,val_unseen,t_unseen \
    --inference
```
Add `--is_show True` if you want to save rendered trajectory images under `<output_dir>/preds/pred_images/`.

### Reference Results (`../logs_final/ckpts/best_val_unseen`)

#### Overall Navigation Performance

| Split | Episodes | SPL (%) | SR (%) | Oracle SR (%) | GP (m) | Oracle GP (m) | TrajLen (m) | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_seen` | 960 | 39.70 | 42.60 | 49.38 | 252.60 | 270.36 | 343.24 | 0.463 |
| `val_unseen` | 937 | 30.81 | 33.30 | 43.65 | 232.66 | 263.97 | 359.39 | 0.383 |
| `t_unseen` | 1,732 | 22.38 | 23.96 | 36.61 | 233.58 | 262.25 | 348.38 | 0.330 |

#### Difficulty-Stratified Performance on `t_unseen` (`endpoint_same_ratio`)

| Difficulty | Episodes | SPL (%) | SR (%) | Oracle SR (%) | GP (m) | Oracle GP (m) | TrajLen (m) | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Easy | 577 | 28.70 | 30.50 | 40.90 | 231.51 | 260.24 | 345.25 | 0.370 |
| Medium | 577 | 26.43 | 28.42 | 39.51 | 254.23 | 278.11 | 361.87 | 0.370 |
| Hard | 578 | 12.03 | 12.98 | 29.41 | 215.04 | 248.42 | 338.04 | 0.251 |

> **Note:** Because the EUPE visual encoder uses `bfloat16` mixed-precision inference (`torch.autocast`), minor floating-point variations across PyTorch, CUDA, or GPU environments can occasionally affect 1–2 boundary episodes near the `0.6` early-stopping threshold, resulting in slight (±0.1–0.2% SR/SPL) fluctuations in individual difficulty tiers.
