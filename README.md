# dLLM
KDE on dLLM — KDE 加权的离散流匹配 / 掩码扩散语言模型后训练。

本仓库实现 **KDE 加权的离散流匹配 / 掩码扩散语言模型后训练** 研究骨架。

## 研究目标（按实验方案）

对每个 prompt 采样 `G` 条 rollout，并利用同组终态和奖励构造去噪目标：

1. 在可见 token 上计算归一化 Hamming 距离/核；
2. 用组内标准化奖励得到 advantage `A_i`；
3. 计算 `alpha_i = softmax(log K_i + beta * A_i)`；
4. 将 `sum_i alpha_i * delta(y_i)` 作为 clean 数据后验估计；
5. 只在 masked token 位置计算 KDE-CE，并按需加入 KL 正则项；
6. 与 SFT、RFT、RWR（无核）、Flow-GRPO 做四任务对照和消融。

两个重要极限：`h -> 0` 退化为自身一热标签；`h -> infinity` 退化为 RWR。`beta = 0` 时退化为纯一致性蒸馏。

## 模型说明

- 实验方案中的主模型仍是 **LLaDA-8B-Instruct + 4-bit NF4 QLoRA**；Dream-7B 用于跨模型验证。
- 当前下载的 `tinygsm/mdlm.ckpt` 是 S-FLM 仓库提供的 TinyGSM MDLM 基线检查点（SmolLM-135M tokenizer，约 2.5 GiB），适合先用于数据、采样记录、目标计算和训练闭环的小规模联调，不应误称为 LLaDA-8B。
- 检查点位置：`checkpoints/base/sflm/tinygsm/mdlm.ckpt`。
- 当前状态：已下载并通过官方 LFS SHA256 校验，大小 `2,688,828,376` bytes（2.504 GiB）。
- Tokenizer：`HuggingFaceTB/SmolLM-135M`；该 checkpoint 仓库不包含 tokenizer 文件，需要单独加载。

## 目录

```text
.
├── kde_dfm/
│   ├── data/mixture.py          # 四任务等量混合与固定 seed
│   ├── models/llada.py          # LLaDA 4-bit + LoRA 适配接口
│   ├── models/sflm.py           # 已下载 S-FLM/MDLM 检查点适配
│   ├── rollouts/collect.py      # G 条 rollout 采集和 JSONL 落盘
│   ├── targets/kernels.py       # Hamming / hard / semantic 核接口
│   ├── targets/kde.py           # advantage、alpha、KDE 后验
│   ├── targets/loss.py          # masked KDE-CE 与归一化
│   ├── rewards/                 # math / countdown / sudoku 奖励
│   ├── train.py                 # 多轮采样-目标-训练入口
│   ├── eval/evaluate.py         # greedy pass@1 / pass@k 入口
│   └── analysis/                # Phase 0 诊断与图表
├── configs/                     # 主实验、短 run、评测配置
├── scripts/download_model.ps1   # 可复现下载与 SHA256 校验
├── tests/
├── checkpoints/                 # 大型检查点（不进 Git）
├── artifacts/                   # 中间分析产物（不进 Git）
├── runs/                        # 训练输出（不进 Git）
└── logs/                        # 运行日志
```

## 关键实现约定

- token 张量形状统一为 `[G, L]`，mask 为 `[L]` 或 `[G, L]` 的布尔张量；`True` 表示参与核/损失的位置。
- 奖励、advantage、KDE 权重均使用 `[G]`。
- `alpha` 在 log-domain 计算，输出前重新归一化，并记录 ESS（有效样本数）。
- 软标签先按 `(1-epsilon) * p_hat + epsilon / |V|` 平滑，再只投影到 masked 位置。
- 主配置与短 run 配置分开，所有随机源必须显式固定 seed。

## 注意事项 / 待定接口

- 方案中 `K_i` 的公式含 `y_k`，但未明确 `k` 是参考样本还是对组内所有样本求和。骨架默认提供“组内 pairwise KDE 密度”，同时保留 reference-conditioned 接口，便于做 A1 消融。
- `L_KL` 的具体参考分布和 KL 方向尚未在方案中定义，当前仅预留在 `targets/loss.py`，默认由配置关闭。
- 方案一处写“3 轮”，Pipeline 又写“2 轮训练、每轮 2 epochs”；因此提供 `configs/train/main.yaml`（3 rounds）与 `configs/train/smoke.yaml`（2 rounds）两套配置。

## 快速检查

```powershell
python -m unittest discover -s tests -v
python -m kde_dfm.train --help
```
