# S-FLM Flow-GRPO Evaluation Report

- **Model**: `runs/sft_sflm_4xa30/checkpoints/best` + adapter `runs/flow_grpo_sflm_sft_4xa30/checkpoints/round_2` (bfloat16, `NVIDIA A30` x 1)
- **Sampling**: `denoising_steps=128`, `max_new_tokens=256`, `remasking=low_confidence`, `batch_size=16`
- **Peak VRAM**: `2084.9 MB` | **Total Wall Time**: `1729.6 s`

## Per-Task Metrics

| Task | N | pass@1 | text_pass@1 | code_exec_pass@1 | pass@4 (stoch) | format_valid | avg_tokens | latency (s/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **gsm8k** | 1319 | 0.0243 | 0.0243 | 0.0000 | 0.1200 | 0.9067 | 305.0 | 0.50 |
| **math500** | 500 | 0.0060 | 0.0060 | 0.0000 | 0.0200 | 0.7880 | 405.6 | 0.78 |
| **countdown** | 500 | 0.0880 | 0.0880 | 0.0000 | 0.1800 | 1.0000 | 257.3 | 0.59 |
| **sudoku** | 500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0840 | 256.0 | 0.76 |
| **Macro Avg** | 2819 | **0.0296** | 0.0296 | 0.0000 | 0.0800 | 0.6947 | 306.0 | 0.66 |
