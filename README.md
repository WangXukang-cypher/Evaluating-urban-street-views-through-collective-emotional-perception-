# Emotion-VLM for ACMMM

[中文说明 / Chinese Version](README_zh.md)

Emotion-conditioned Vision-Language Model (`Emotion-VLM`) for multimodal emotion distribution prediction and weakly supervised emotion-specific region localization.

The default `full` configuration is now upgraded to a stronger ACMMM-style variant with:

- modern `auto` VLM backbone (default: Qwen2.5-VL-3B-Instruct)
- explicit reasoning-token branch for verifiable Emotion CoT
- MHC-style multi-branch convolution
- cross-layer vertical attention
- coarse-to-fine emotion evidence re-grounding
- two-stage RL-aligned evidence optimization

## 1. Project Structure

```text
acmmm/
├─ train_data/
│  ├─ filtered_photo/
│  └─ emotion_score.csv
├─ configs/
│  ├─ image_only.yaml
│  ├─ image_prompt.yaml
│  └─ full.yaml
├─ emotion_vlm/
│  ├─ data/
│  ├─ models/
│  ├─ config.py
│  ├─ engine.py
│  ├─ evaluation.py
│  ├─ faithfulness.py
│  ├─ losses.py
│  ├─ metrics.py
│  ├─ pipeline.py
│  ├─ region.py
│  ├─ reporting.py
│  └─ visualize.py
├─ train.py
├─ evaluate.py
├─ inference.py
├─ explain.py
├─ config.yaml
├─ requirements.txt
└─ README.md
```

## 2. Task Definition

- Task A: `Image + Language -> 8D emotion distribution`
- Task B: `Emotion Query + Image -> emotion-specific heatmap / pseudo mask`
- Supervision is distribution-level only. Region maps are weakly supervised explanations, not ground-truth segmentation masks.

## 3. Implemented Components

### P0: Emotion prediction

- Grouped dataset parsing by main id from filenames such as `3_1.png`
- Label loading from `emotion_score.csv`
- Group-based train/val/test split without leakage
- Optional grouped K-fold split
- Baselines:
  - `image_only`
  - `image_prompt`
  - `full`
- Replaceable backbones:
  - `clip` via `CLIPModel`
  - `auto` adapter for Qwen3-VL / InternVL / LLaVA-style HuggingFace backbones
- Fusion:
  - `cross_attention`
  - `concat_mlp`
- Distribution head with KLDiv / MSE support

### P1: Emotion-conditioned weak localization

- Query-conditioned region head
- Similarity-based or cross-attention-based patch relevance
- Patch heatmap generation
- Bilinear upsampling to image heatmap
- Coarse-to-fine evidence token re-grounding

### Strong Full Model

- Dual-stream visual reasoning:
  - pluggable VLM semantic stream (`auto` / `clip`)
  - Emotion-ResNet detail stream
- Vertical attention pyramid for cross-layer fusion
- Reinforced selector that chooses evidence retention ratios
- Explicit reasoning tokens and rationale scoring branch
- Refined emotion distribution prediction from grounded local evidence

### P2: Pseudo mask and faithfulness

- Pseudo mask thresholding:
  - `percentile`
  - `fixed`
  - `otsu`
- SAM refinement placeholder interface
- Region consistency loss
- Sparsity loss
- Diversity loss
- Optional presence loss
- Faithfulness evaluation:
  - deletion test
  - keep-only test
  - stability test
- RL-shaped selector reward for faithful evidence selection
- Stage-2 RL fine-tuning with configurable reward decomposition

## 4. Dataset Assumptions

- Images are read from `train_data/filtered_photo`
- Labels are read from `train_data/emotion_score.csv`
- Main id is extracted from the filename stem before `_`
- One main id corresponds to one 8D crowd emotion distribution

## 5. Install

```bash
pip install -r requirements.txt
```

If you want LoRA, keep `peft` installed. If you only use the default CLIP setting, `torch`, `transformers`, `Pillow`, `PyYAML`, `numpy`, and `tqdm` are the required core packages.

## 6. Training

### Full model

```bash
python train.py --config configs/full.yaml
```

The default `full.yaml` runs two stages:

- Stage 1: supervised training (`train.epochs`)
- Stage 2: RL-focused fine-tuning (`rl.stage2_epochs`)

### Two-GPU training (DataParallel)

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py --config configs/full.yaml
```

Toggle with `train.multi_gpu.enabled=true/false`.

For `model.backbone.type=auto` (Qwen2.5-VL / InternVL / LLaVA), use DDP instead of DataParallel:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py --config configs/full.yaml
```

For limited GPU memory, prefer:

- `data.batch_size=1`
- `train.grad_accum_steps>=4`
- `model.lora.enabled=true`
- `train.optimizer.foreach=false`

### Full model without RL selector

```bash
python train.py --config configs/full.yaml --override rl.enabled=false
```

### Full model without detail stream

```bash
python train.py --config configs/full.yaml --override model.detail_stream.enabled=false
```

### Image-only baseline

```bash
python train.py --config configs/image_only.yaml
```

### Image + global prompt baseline

```bash
python train.py --config configs/image_prompt.yaml
```

### With grouped K-fold

```bash
python train.py --config configs/full.yaml --override data.split.num_folds=5 data.split.fold_index=0 output.dir=outputs/full_fold0
```

### With frozen backbone

```bash
python train.py --config configs/full.yaml --override model.freeze_backbone=true
```

### Switch backbone to a HuggingFace VLM

```bash
python train.py --config configs/full.yaml --override model.backbone.type=auto model.backbone.name=Qwen/Qwen2.5-VL-3B-Instruct
```

The generic `auto` adapter is intended for Qwen-VL / InternVL / LLaVA style backbones that expose image/text hidden states through HuggingFace. Large VLM training depends on local GPU memory and model-specific remote code.
When using `auto` backbones like Qwen2.5-VL, keep `model.detail_stream.enabled=false` unless your processor returns image-like `[B,C,H,W]` tensors.

## 7. Evaluation

```bash
python evaluate.py --checkpoint outputs/full/best.pt --split test
```

Saved metrics include:

- Emotion prediction:
  - `kl_divergence`
  - `js_divergence`
  - `mse`
  - `top1_accuracy`
- Region faithfulness:
  - `deletion_score`
  - `keep_only_score`
  - `stability_score`

## 8. Inference

```bash
python inference.py --checkpoint outputs/full/best.pt --image train_data/filtered_photo/3_1.png --output-dir outputs/infer_3
```

Outputs:

- predicted 8D emotion distribution
- explicit rationale tokens per emotion
- per-emotion heatmaps
- per-emotion overlay visualizations

## 9. Explainability

```bash
python explain.py --checkpoint outputs/full/best.pt --image train_data/filtered_photo/3_1.png --emotion 喜悦 --output-dir outputs/explain_3
```

Batch directory mode:

```bash
python explain.py --checkpoint outputs/full/best.pt --image train_data/filtered_photo --output-dir outputs/explain_all
```

Outputs for each image:

- raw heatmap
- overlay image
- pseudo mask
- deletion mask
- `result.json`

## 10. Core Research Contributions Reflected in Code

1. Emotion-conditioned localization through query-conditioned region maps and coarse-to-fine evidence re-grounding.
2. Dual-stream multimodal perception via CLIP semantic tokens and Emotion-ResNet detail tokens with vertical attention.
3. Weakly supervised region learning via region consistency, refinement consistency, sparsity, and diversity regularization.
4. Reinforcement-aligned evidence selection and faithfulness-oriented evaluation through deletion / keep-only / stability tests.
5. Explicit reasoning-token branch with rationale export for verifiable emotion reasoning.

## 11. Important Notes

- The default configuration uses `Qwen/Qwen2.5-VL-3B-Instruct` via the `auto` adapter.
- The `auto` backbone path is provided so the project can be upgraded to Qwen3-VL / InternVL / LLaVA style models, but exact hidden-state behavior depends on the selected HuggingFace implementation.
- Region masks are pseudo masks for explanation and analysis only.
- No pixel-level ground truth is assumed anywhere in this codebase.
