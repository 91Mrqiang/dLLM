# KDE-DFM (`dLLM`)

KDE 加权的离散流匹配 / 掩码扩散语言模型（dLLM / MDLM）后训练实验代码库，面向四任务推理基准（**GSM8K**、**MATH500**、**Countdown**、**Sudoku**），支持 **Masked Diffusion SFT 冷启动**、**Flow-GRPO 基线** 与 **KDE-CE 目标模块**。

---

## 一、研究框架

对每个 prompt 采样 $G$ 条 rollout 终态与奖励 $\{(y_i, r_i)\}_{i=1}^G$，在可见位置上用离散核构造后验软标签，仅在 masked 位置做监督更新：

1. **离散核**：在可见位置计算归一化 Hamming 核 $K_i$（[kernels.py](kde_dfm/targets/kernels.py)）；
2. **组内优势**：$A_i = \mathrm{clip}\!\left(\frac{r_i - \bar r}{\mathrm{std}(r) + \varepsilon}, -c, c\right)$（[kde.py](kde_dfm/targets/kde.py)）；
3. **KDE 权重与软标签**：$\alpha_i = \mathrm{softmax}(\log K_i + \beta A_i)$，$\hat p = \sum_i \alpha_i \delta_{y_i}$，经平滑后仅在 masked 位置计算损失（[loss.py](kde_dfm/targets/loss.py)）；
4. **基线对照**：支持 **SFT**（[train_sft.py](kde_dfm/train_sft.py)）与 **Flow-GRPO**（[train_flow_grpo.py](kde_dfm/train_flow_grpo.py)、[flow_grpo.py](kde_dfm/targets/flow_grpo.py)，含 clipped PPO ratio 与 Schulman `k3` KL 正则）。

---

## 二、目录结构

```text
.
├── kde_dfm/
│   ├── data/
│   │   ├── datasets.py          # 四任务 JSONL 读取与统一 reward 评分
│   │   └── mixture.py           # 四任务等量混合采样与 manifest
│   ├── models/
│   │   ├── sflm.py              # S-FLM (167.9M DDiT MDLM) 适配与 LoRA/checkpoint 加载
│   │   └── llada.py             # LLaDA-8B-Instruct (4-bit NF4 QLoRA) 与低显存采样算子
│   ├── rewards/                 # math / countdown / sudoku 精确验证器
│   ├── rollouts/collect.py      # 组 rollout 数据结构与 JSONL 落盘
│   ├── targets/
│   │   ├── flow_grpo.py         # Flow-GRPO 损失与融合 masked_sequence_log_prob
│   │   ├── kernels.py           # Hamming / hard / semantic 核
│   │   ├── kde.py               # advantage、log-domain alpha、KDE 后验与 ESS
│   │   └── loss.py              # masked KDE-CE 与归一化
│   ├── analysis/
│   │   ├── phase0.py            # 组奖励方差与核带宽/ESS 诊断
│   │   └── leak_free.py         # visible/target mask 互斥防泄漏校验
│   ├── eval/evaluate.py         # 支持 4 卡 DDP 的四任务评测 + 20 例 case study 导出
│   ├── train_sft.py             # 4 卡 DDP Masked Diffusion SFT 冷启动训练
│   ├── train_flow_grpo.py       # 4 卡 DDP 多轮 Flow-GRPO 训练
│   └── train.py                 # 统一训练入口
├── configs/
│   ├── train/
│   │   ├── sft_sflm.yaml            # S-FLM 4xA30 全参数 Masked Diffusion SFT
│   │   ├── flow_grpo_sflm_sft.yaml  # 基于 SFT 基座的 S-FLM 4xA30 Flow-GRPO
│   │   ├── flow_grpo_llada.yaml     # LLaDA-8B-Instruct 4xA30 QLoRA Flow-GRPO
│   │   └── main.yaml                # LLaDA-8B-Instruct 4xA30 KDE-CE 主配置
│   └── eval/
│       ├── sflm_sft_a30.yaml        # SFT 及后训练 S-FLM 4xA30 全量评测（原生格式）
│       └── sflm_a30.yaml            # 原始 TinyGSM S-FLM 基座 4xA30 评测
├── scripts/
│   ├── prepare_datasets.py              # 生成基础四任务集 (mixture_v1.0)
│   ├── prepare_sft_datasets.py          # 生成严格零泄漏 train/val/test (mixture_v1.1_sft)
│   ├── run_sflm_sft_flow_grpo_4xa30.sh  # 4xA30 一键流程：SFT -> 评测 -> Flow-GRPO -> 评测
│   └── download_model.ps1               # S-FLM TinyGSM 检查点下载与 SHA256 校验
├── tests/                       # 单元测试（rewards / mixture / targets / flow_grpo / sft）
├── checkpoints/                 # 模型权重与本地 tokenizer（不进 Git）
├── data/                        # 数据集目录（不进 Git）
├── runs/                        # 训练与评测输出（不进 Git）
└── logs/                        # 服务器运行日志归档
```

---

## 三、环境安装与数据准备

```bash
# 安装可编辑包及训练依赖（PyTorch / Transformers / PEFT / BitsAndBytes / PyYAML）
pip install -e ".[train]"

# 构建严格无泄漏的 train / val / test 四任务数据集（data/mixture_v1.1_sft）
# 需先存在 data/mixture_v1.0（若无，先运行 python scripts/prepare_datasets.py）
python scripts/prepare_sft_datasets.py
```

`data/mixture_v1.1_sft` 切分规模（已做 `train / val / test` 严格去重隔离，`MATH` 训练集来自 `DigitalLearningGmbH/MATH-lighteval` 并剔除与 `MATH-500` 测试集重叠）：

| 任务 | `train` | `val` | `test` |
| --- | ---: | ---: | ---: |
| **GSM8K** | 6,973 | 500 | 1,319 |
| **MATH500** | 6,997 | 500 | 500 |
| **Countdown** | 8,000 | 500 | 500 |
| **Sudoku** | 8,000 | 500 | 500 |

---

## 四、4× NVIDIA A30 运行指南

### 1. S-FLM（168M）路线 A：SFT 冷启动 → Flow-GRPO（快速算法验证平台）

> 原始 `checkpoints/base/sflm/tinygsm/mdlm.ckpt` 仅在 TinyGSM 上预训练，直接做 RL 会触发奖励饥饿（0/3200 正奖励）；因此先在 `mixture_v1.1_sft` 上做 8 epoch 全参数 Masked Diffusion SFT 冷启动，再以 SFT `best` 权重为基座挂载 LoRA 跑 Flow-GRPO / KDE-CE。

```bash
# 一键跑完完整流程（数据检查 -> SFT -> SFT全量评测 -> Flow-GRPO -> Flow-GRPO全量评测）
bash scripts/run_sflm_sft_flow_grpo_4xa30.sh all

# 也可分阶段单独执行：
bash scripts/run_sflm_sft_flow_grpo_4xa30.sh prepare-data
bash scripts/run_sflm_sft_flow_grpo_4xa30.sh sft
bash scripts/run_sflm_sft_flow_grpo_4xa30.sh eval-sft
bash scripts/run_sflm_sft_flow_grpo_4xa30.sh flow-grpo
bash scripts/run_sflm_sft_flow_grpo_4xa30.sh eval-flow-grpo
```

所有评测都会在输出目录下自动生成：`summary.md`、`metrics.json`、`predictions.jsonl` 以及 20 条样本的 `case_study_20.md`。

### 2. LLaDA-8B-Instruct 主模型（4×A30 4-bit NF4 QLoRA）

```bash
# 配置与数据集 dry-run 校验（CPU）
python -m kde_dfm.train_flow_grpo --config configs/train/flow_grpo_llada.yaml --dry-run

# 4 卡 DDP 启动 LLaDA-8B Flow-GRPO
torchrun --nproc_per_node=4 -m kde_dfm.train_flow_grpo \
  --config configs/train/flow_grpo_llada.yaml \
  --output-dir runs/flow_grpo_llada_4xa30
```

---

## 五、本地快速校验

```bash
# 运行全部 16 项单元测试（含零泄漏、奖励、KDE 核、Flow-GRPO 梯度一致性与 SFT 校验）
python -m unittest discover -s tests -v

# 配置 dry-run 校验（无需 GPU）
python -m kde_dfm.train_sft --config configs/train/sft_sflm.yaml --dry-run
python -m kde_dfm.train_flow_grpo --config configs/train/flow_grpo_sflm_sft.yaml --dry-run
python -m kde_dfm.eval.evaluate --config configs/eval/sflm_sft_a30.yaml --dry-run
```
