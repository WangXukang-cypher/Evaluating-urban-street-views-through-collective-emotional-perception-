# Emotion-VLM for ACMMM

[English Version](README.md)

面向 ACMMM 论文实验的情绪视觉语言模型 `Emotion-VLM`，用于：

- 多模态情绪分布预测
- 弱监督情绪相关区域定位
- 显式情绪推理与可解释性分析

默认 `full` 配置已经实现较完整的论文方案，包括：

- `auto` 视觉语言主干（默认 `Qwen2.5-VL-3B-Instruct`）
- 显式 reasoning token 分支
- 多分支卷积细节建模
- 跨层垂直注意力融合
- 粗到细情绪证据再定位
- 两阶段 RL 对齐的证据选择优化

## 1. 项目结构

```text
acmmm/
├─ configs/
│  ├─ image_only.yaml
│  ├─ image_prompt.yaml
│  ├─ full.yaml
│  └─ experiments/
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
├─ metadata/
├─ train.py
├─ evaluate.py
├─ inference.py
├─ explain.py
├─ run_experiments.py
├─ summarize_experiments.py
├─ test_METHOD.md
├─ test_METHOD_zh.md
├─ README.md
└─ README_zh.md
```

## 2. 任务定义

- 任务 A：`Image + Language -> 8 维情绪分布`
- 任务 B：`Emotion Query + Image -> 情绪相关热图 / 伪掩码`

监督信号只有图像级情绪分布，没有像素级分割标注。因此区域定位部分属于弱监督解释分支，不是严格意义上的语义分割任务。

## 3. 已实现模块

### 3.1 情绪分布预测

- 按主 ID 聚合图像样本，如 `3_1.png -> 3`
- 从 `emotion_score.csv` 读取 8 维情绪标签
- 按组划分 train/val/test，避免同一主 ID 泄漏
- 支持 grouped K-fold
- 内置三种主要配置：
  - `image_only`
  - `image_prompt`
  - `full`
- 可切换 backbone：
  - `clip`
  - `auto`（适配 Qwen-VL / InternVL / LLaVA 风格模型）
- 支持 `cross_attention` 和 `concat_mlp` 融合
- 支持 KLDiv / MSE 分布损失

### 3.2 情绪条件区域定位

- query-conditioned region head
- patch 级相关性热图
- 双线性上采样到原图分辨率
- 粗到细证据重定位

### 3.3 完整模型

- 双流视觉建模：
  - VLM 语义流
  - Emotion-ResNet 细节流
- 垂直注意力金字塔
- 强化学习证据保留比例选择器
- 显式 reasoning token 分支
- 基于局部证据重估全局情绪分布

### 3.4 可解释性与 faithful 评测

- 伪掩码阈值策略：
  - `percentile`
  - `fixed`
  - `otsu`
- faithfulness 指标：
  - `deletion_score`
  - `keep_only_score`
  - `stability_score`
- 支持 RL 形式的 faithful reward

## 4. 数据假设

- 图像目录：`train_data/filtered_photo`
- 标签文件：`train_data/emotion_score.csv`
- 主 ID 由文件名下划线前部分提取
- 一个主 ID 对应一个 8 维群体情绪分布

如果你有帖子类别元数据，也可以额外加入：

- `main_id -> category`

用于：

- 按类别评测
- leave-one-category-out 泛化实验

## 5. 安装

```bash
pip install -r requirements.txt
```

如果要使用 LoRA，需要安装 `peft`。如果只跑默认 CLIP 版本，核心依赖主要是：

- `torch`
- `transformers`
- `Pillow`
- `PyYAML`
- `numpy`
- `tqdm`

## 6. 训练

### 6.1 完整模型

```bash
python train.py --config configs/full.yaml
```

默认 `full.yaml` 为两阶段训练：

- Stage 1：监督训练
- Stage 2：RL-focused fine-tuning

### 6.2 双卡训练

对于普通 backbone：

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py --config configs/full.yaml
```

对于 `auto` 类型 backbone，建议使用 DDP：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py --config configs/full.yaml
```

### 6.3 常用配置切换

关闭 RL：

```bash
python train.py --config configs/full.yaml --override rl.enabled=false
```

关闭 detail stream：

```bash
python train.py --config configs/full.yaml --override model.detail_stream.enabled=false
```

跑 `image_only`：

```bash
python train.py --config configs/image_only.yaml
```

跑 `image_prompt`：

```bash
python train.py --config configs/image_prompt.yaml
```

跑 grouped K-fold：

```bash
python train.py --config configs/full.yaml --override data.split.num_folds=5 data.split.fold_index=0 output.dir=outputs/full_fold0
```

切换 backbone：

```bash
python train.py --config configs/full.yaml --override model.backbone.type=auto model.backbone.name=Qwen/Qwen2.5-VL-3B-Instruct
```

## 7. 评测

```bash
python evaluate.py --checkpoint outputs/full/best.pt --split test
```

默认保存：

- 情绪分布指标：
  - `kl_divergence`
  - `js_divergence`
  - `mse`
  - `top1_accuracy`
- 区域 faithful 指标：
  - `deletion_score`
  - `keep_only_score`
  - `stability_score`

如果提供了类别元数据，还会自动输出按类别分组的评测结果。

## 8. 推理

```bash
python inference.py --checkpoint outputs/full/best.pt --image train_data/filtered_photo/3_1.png --output-dir outputs/infer_3
```

输出包括：

- 预测的 8 维情绪分布
- 每个情绪的显式 rationale token
- 每个情绪的热图
- 可视化 overlay 图

## 9. 解释性导出

```bash
python explain.py --checkpoint outputs/full/best.pt --image train_data/filtered_photo/3_1.png --emotion 喜悦 --output-dir outputs/explain_3
```

也支持目录批处理。

输出通常包括：

- 原始热图
- overlay 图
- 伪掩码
- deletion mask
- `result.json`

## 10. 批量论文实验

项目已经支持用实验清单批量运行 baseline、消融和类别泛化实验。

运行默认主实验与消融：

```bash
python run_experiments.py --plan configs/experiments/baselines_and_ablations.yaml
```

汇总结果：

```bash
python summarize_experiments.py --plan configs/experiments/baselines_and_ablations.yaml
```

你也可以参考：

- [test_METHOD.md](test_METHOD.md)
- [test_METHOD_zh.md](test_METHOD_zh.md)

## 11. 代码中体现的论文贡献

1. 基于情绪 query 的弱监督情绪区域定位。
2. 语义流与细节流结合的双流视觉建模。
3. 通过 consistency / sparsity / diversity 进行弱监督区域学习。
4. 通过 deletion / keep-only / stability 和 RL reward 对证据选择进行 faithful 对齐。
5. 通过显式 reasoning token 分支提升情绪推理的可解释性。

## 12. 注意事项

- 默认完整配置使用 `Qwen/Qwen2.5-VL-3B-Instruct`
- `auto` backbone 的 token 行为依赖具体 HuggingFace 模型实现
- region mask 是解释性伪掩码，不是像素级真值
- 当前工程不假设任何像素级 ground truth
