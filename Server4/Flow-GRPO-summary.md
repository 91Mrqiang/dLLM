# S-FLM Flow-GRPO Evaluation Report

- **Model**: `runs/sft_sflm_4xa30/checkpoints/best` + adapter `runs/flow_grpo_sflm_sft_4xa30/checkpoints/round_5` (bfloat16, `NVIDIA A30` x 1)
- **Sampling**: `denoising_steps=128`, `max_new_tokens=192`, `remasking=low_confidence`, `batch_size=16`
- **Peak VRAM**: `1409.8 MB` | **Total Wall Time**: `1234.3 s`

## Per-Task Metrics

| Task | N | pass@1 | text_pass@1 | code_exec_pass@1 | pass@4 (stoch) | format_valid | avg_tokens | latency (s/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **gsm8k** | 1319 | 0.0136 | 0.0136 | 0.0000 | 0.0400 | 0.9522 | 192.0 | 0.38 |
| **math500** | 500 | 0.0040 | 0.0040 | 0.0000 | 0.0000 | 0.9120 | 220.5 | 0.59 |
| **countdown** | 500 | 0.2860 | 0.2860 | 0.0000 | 0.2600 | 1.0000 | 64.0 | 0.36 |
| **sudoku** | 500 | 0.1720 | 0.1720 | 0.0000 | 0.3600 | 0.9720 | 128.0 | 0.50 |
| **Macro Avg** | 2819 | **0.1189** | 0.1189 | 0.0000 | 0.1650 | 0.9591 | 151.1 | 0.46 |
