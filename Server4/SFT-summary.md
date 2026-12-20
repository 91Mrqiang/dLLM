# S-FLM Baseline Evaluation Report

- **Model**: `runs/sft_sflm_4xa30/checkpoints/best` (bfloat16, `NVIDIA A30` x 1)
- **Sampling**: `denoising_steps=128`, `max_new_tokens=256`, `remasking=low_confidence`, `batch_size=16`
- **Peak VRAM**: `2077.8 MB` | **Total Wall Time**: `1333.1 s`

## Per-Task Metrics

| Task | N | pass@1 | text_pass@1 | code_exec_pass@1 | pass@4 (stoch) | format_valid | avg_tokens | latency (s/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **gsm8k** | 1319 | 0.0227 | 0.0227 | 0.0000 | 0.1000 | 0.8112 | 305.0 | 0.39 |
| **math500** | 500 | 0.0120 | 0.0120 | 0.0000 | 0.0600 | 0.6720 | 405.6 | 0.59 |
| **countdown** | 500 | 0.0480 | 0.0480 | 0.0000 | 0.0800 | 1.0000 | 257.3 | 0.45 |
| **sudoku** | 500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0860 | 256.0 | 0.59 |
| **Macro Avg** | 2819 | **0.0207** | 0.0207 | 0.0000 | 0.0600 | 0.6423 | 306.0 | 0.51 |
