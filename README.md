# KDE-DFM (`dLLM`)

KDE 加权的离散流匹配 / 掩码扩散语言模型（dLLM / MDLM）后训练实验代码库，面向推理基准（**GSM8K**、**MATH500**、**Countdown**、**Sudoku**），完整支持 **Masked Diffusion SFT**、**Token 级 Flow-GRPO** 与 **分歧位置核 KDE-CE**，并内置零样本 NFE × `max_length` 网格复现工具与 300 DPI 训练/帕累托可视化套件。

---

## 一、核心算法与代码特性

对每个 prompt 采样 $G$ 条 rollout 终态与精确验证奖励 $\{(y_i, r_i)\}_{i=1}^G$，支持两套严格控制变量的 dLLM 后训练方法：

1. **分歧位置核 KDE-CE（[train_kde.py](kde_dfm/train_kde.py)、[kernels.py](kde_dfm/targets/kernels.py)、[kde.py](kde_dfm/targets/kde.py)）**：
   - **分歧位置核（`kernel_scope: disagreement / full_disagreement`）**：自动剔除组内所有样本一致的共享模板（如 TinyGSM 复述题干 docstring、数独已知数字、`<answer>` 标签），仅在产生分歧的解空间位置计算归一化 Hamming 距离，避免自由代码/多解任务上的距离稀释与错位模糊；
   - **精确稀疏交叉熵（`sparse_masked_kde_ce`）**：在不实例化稠密 `[M, V]` 目标张量的前提下计算精确软标签交叉熵（节省 >99% 目标显存）；
   - **非锚点 PAD/EOS 屏蔽（`exclude_non_anchor_pad`）**：对短兄弟样本提前结束产生的 `PAD/EOS` 投票按位置置零并重归一化，防止截断锚点内容；
   - **按题均衡加权（`prompt_balance`）**：确保每道有效题（无论 1/8 难题还是 7/8 简单题）贡献相等的梯度权重。
2. **Token 级 Flow-GRPO（[train_flow_grpo.py](kde_dfm/train_flow_grpo.py)、[flow_grpo.py](kde_dfm/targets/flow_grpo.py)）**：
   - 支持 `granularity: token`（逐遮蔽 token 重要性比值 $r_m$、DAPO 非对称裁剪 `clip_eps_high` 与无偏逐 token Schulman $k_3$ KL）与 `granularity: sequence`；
   - 共享轮级余弦学习率调度（`compute_round_lr`）、每轮全量 held-out `val` 自动选优保存 `checkpoints/best`。
3. **S-FLM（168M TinyGSM MDLM）与 LLaDA-8B 适配（[sflm.py](kde_dfm/models/sflm.py)、[llada.py](kde_dfm/models/llada.py)）**：
   - 支持 `mdlm.ckpt` 130 个 **EMA 影子权重**恢复（`use_ema: true`）、显式 `[BOS]` 前缀（`prepend_bos: true`）、固定总画布长度（`max_total_length: 256/512`）、**Attention + MLP 48 层 LoRA** 挂载，以及官方 `sandbox_gsm8k` 安全 Python 沙箱执行验证器（[evaluate.py](kde_dfm/eval/evaluate.py)）。

---

## 二、已验证的 1× NVIDIA A800 80GB 基准结果

### 1. S-FLM (`mdlm.ckpt` EMA) 零样本 `NFE × max_length` 复现（无微调，`low_confidence`, `T=0.0`）

| `max_length` | `NFE` | GSM8K (`N=1,319`) | MATH500 (`N=500`) | Countdown (`N=500`) | Sudoku (`N=500`) |
|---:|---:|---:|---:|---:|---:|
| 256 | 32 | 32.68% | 1.60% | 0.00% | 0.00% |
| **256** | **64** | **36.47%** | 2.60% | 0.00% | 0.00% |
| 256 | 128 | 34.42% | 3.20% | 0.00% | 0.00% |
| 512 | 32 | 20.47% | 1.60% | 0.00% | 0.00% |
| 512 | 64 | 33.51% | 3.40% | 0.00% | 0.00% |
| **512** | **128** | **39.12%** | **3.60%** | 0.00% | 0.00% |

### 2. 三任务单任务独立 LoRA 终极对决（48 层 Attention+MLP LoRA，全量 500 题 Val 选优）

| 任务（测试集规模） | 方法 | **Test `pass@1`** | 相对 Base 增益 | **Stoch `pass@1`** | **Test `pass@4`** | **Format Valid** |
|---|---|---:|---:|---:|---:|---:|
| **GSM8K** (`N=1,319`, `256/64`) | Zero-Shot Base (EMA) | 35.25% | — | 32.13% | 48.50% | **72.02%** |
| **GSM8K** (`N=1,319`, `256/64`) | Flow-GRPO v2 (`token`) | **39.20%** | **+3.95%** | **34.25%** | 47.00% | 71.87% |
| **GSM8K** (`N=1,319`, `256/64`) | **KDE-CE v2** (`full_disagree, h=0.03`) | 38.06% | +2.81% | 33.50% | **49.00%** | 70.36% |
| **Sudoku** (`N=500`, SFT Base) | SFT Base | 27.20% | — | 25.25% | 37.00% | **100.0%** |
| **Sudoku** (`N=500`, SFT Base) | Flow-GRPO v3 (`token`) | 27.60% | +0.40% | 23.50% | 39.00% | 99.8% |
| **Sudoku** (`N=500`, SFT Base) | **KDE-CE v2** (`disagree, h=0.12`) | **28.20%** | **+1.00%** | **26.25%** | **46.00%** | **100.0%** |
| **Countdown** (`N=500`, SFT Base) | SFT Base | 39.20% | — | 37.00% | 52.00% | **100.0%** |
| **Countdown** (`N=500`, SFT Base) | Flow-GRPO v3 (`token`) | 39.60% | +0.40% | **40.50%** | 52.00% | **100.0%** |
| **Countdown** (`N=500`, SFT Base) | **KDE-CE v2** (`full_disagree, h=0.03`) | **40.60%** | **+1.40%** | 39.75% | **52.00%** | **100.0%** |
| **三任务 Macro Avg** | **Base（Zero-Shot / SFT）** | 33.88% | — | 31.46% | 45.83% | **90.67%** |
| **三任务 Macro Avg** | **Flow-GRPO v2/v3** | 35.47% | +1.58% | 32.75% | 46.00% | 90.56% |
| **三任务 Macro Avg** | **KDE-CE v2** | **35.62%** | **+1.74%** | **33.17%** | **49.00%** | 90.12% |

---

## 三、目录结构

```text
.
├── kde_dfm/
│   ├── data/                    # 四任务 JSONL 读取、任务子集与平衡采样
│   ├── models/
│   │   ├── sflm.py              # S-FLM (168M DDiT MDLM) EMA/BOS/48-LoRA 适配
│   │   └── llada.py             # LLaDA-8B-Instruct (4-bit NF4 QLoRA) 与低显存采样算子
│   ├── rewards/                 # math / countdown / sudoku 精确验证器
│   ├── rollouts/collect.py      # 组 rollout 数据结构与 JSONL 落盘
│   ├── targets/
│   │   ├── flow_grpo.py         # Token/Sequence 级 Flow-GRPO 损失与融合 log-prob
│   │   ├── kernels.py           # Hamming / hard / semantic 核
│   │   ├── kde.py               # advantage、log-domain alpha、KDE 后验与 ESS
│   │   └── loss.py              # masked KDE-CE 与归一化
│   ├── analysis/                # 组方差、核带宽/ESS 诊断与防泄漏校验
│   ├── eval/evaluate.py         # 多任务全量评测 + sandbox_gsm8k + 20 例 case study
│   ├── train_sft.py             # Masked Diffusion SFT 冷启动训练
│   ├── train_flow_grpo.py       # 多轮 Flow-GRPO（支持 token 级 PPO/KL 与 cosine LR）
│   ├── train_kde.py             # 多轮 KDE-CE（分歧位置核、PAD 屏蔽、按题均衡）
│   └── train.py                 # 统一训练入口
├── configs/
│   ├── train/
│   │   ├── flow_grpo_gsm8k_native_v2_a800.yaml  # GSM8K 原生 TinyGSM Flow-GRPO v2 (48 LoRA)
│   │   ├── kde_ce_gsm8k_native_v2_a800.yaml     # GSM8K 原生 TinyGSM KDE-CE v2 (48 LoRA)
│   │   ├── flow_grpo_sudoku_v3_a800.yaml        # Sudoku Flow-GRPO v3 (48 LoRA)
│   │   ├── kde_ce_sudoku_v2_a800.yaml           # Sudoku KDE-CE v2 (48 LoRA)
│   │   ├── flow_grpo_countdown_v3_a800.yaml     # Countdown Flow-GRPO v3 (48 LoRA)
│   │   ├── kde_ce_countdown_v2_a800.yaml        # Countdown KDE-CE v2 (48 LoRA)
│   │   ├── sft_sflm.yaml                        # S-FLM SFT 冷启动配置
│   │   ├── flow_grpo_llada.yaml / main.yaml     # LLaDA-8B-Instruct QLoRA 配置
│   │   └── ...                                  # v1 对照与多任务消融配置
│   └── eval/
│       ├── sflm_gsm8k_native_a800.yaml          # GSM8K 原生 256/64 全量评测
│       ├── sflm_sudoku_a800.yaml                # Sudoku 全量评测
│       ├── sflm_countdown_a800.yaml             # Countdown 全量评测
│       └── sflm_sft_a30.yaml / sflm_a30.yaml    # 多任务评测配置
├── scripts/
│   ├── repro_sflm_gsm8k_nfe.py                  # GSM8K 零样本少步解码 NFE×length 复现
│   ├── repro_sflm_tasks_nfe.py                  # MATH500/Countdown/Sudoku 零样本网格评测
│   ├── plot_training_curves.py                  # 300 DPI 训练仪表盘、头对头曲线、帕累托与柱状图
│   ├── run_flow_grpo_gsm8k_v2_a800.sh           # A800 一键跑 GSM8K Flow-GRPO v2 + 评测 + 出图
│   ├── run_kde_ce_gsm8k_v2_a800.sh              # A800 一键跑 GSM8K KDE-CE v2 + 评测 + 对比图
│   ├── run_sudoku_countdown_v2_a800.sh          # A800 一键跑 Sudoku & Countdown v2 四组 + 出图
│   ├── prepare_datasets.py / prepare_sft_datasets.py
│   └── run_a800.sh / run_single_task_a800.sh
├── tests/                       # 28 项单元测试（rewards/mixture/targets/flow_grpo/kde/sft/plots）
├── checkpoints/                 # 模型权重与本地 tokenizer（不进 Git）
├── data/                        # 数据集目录（不进 Git）
└── runs/                        # 训练、评测与图像输出（不进 Git）
```

---

## 四、环境安装与运行指南（1× A800 80GB）

```bash
# 1. 安装依赖
pip install -e ".[train]"

# 2. 构建严格无泄漏数据集（data/mixture_v1.1_sft）
python scripts/prepare_datasets.py
python scripts/prepare_sft_datasets.py

# 3. 零样本 NFE x max_length 网格复现
python scripts/repro_sflm_gsm8k_nfe.py --lengths 256 512 --nfes 4 8 16 32 64 128 256
python scripts/repro_sflm_tasks_nfe.py --tasks math500 countdown sudoku --lengths 256 512 --nfes 32 64 128

# 4. GSM8K 原生 TinyGSM（256/64）Flow-GRPO v2 与 KDE-CE v2
bash scripts/run_flow_grpo_gsm8k_v2_a800.sh
bash scripts/run_kde_ce_gsm8k_v2_a800.sh

# 5. Sudoku & Countdown v2 四组完整对比（基于 SFT 基座）
bash scripts/run_sudoku_countdown_v2_a800.sh
```

---

## 五、本地快速校验（CPU，无需大显存）

```bash
# 运行全部 28 项单元测试
python -m unittest discover -s tests -v

# 配置 dry-run 校验
python -m kde_dfm.train_flow_grpo --config configs/train/flow_grpo_gsm8k_native_v2_a800.yaml --dry-run
python -m kde_dfm.train_kde --config configs/train/kde_ce_gsm8k_native_v2_a800.yaml --dry-run
```
