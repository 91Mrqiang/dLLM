# S-FLM Baseline Evaluation Report

- **Model**: `runs/sft_sflm_4xa30/checkpoints/best` (bfloat16, `NVIDIA A30` x 1)
- **Sampling**: `denoising_steps=128`, `max_new_tokens=192`, `remasking=low_confidence`, `batch_size=16`
- **Peak VRAM**: `1402.7 MB` | **Total Wall Time**: `914.5 s`

## Per-Task Metrics

| Task | N | pass@1 | text_pass@1 | code_exec_pass@1 | pass@4 (stoch) | format_valid | avg_tokens | latency (s/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **gsm8k** | 1319 | 0.0303 | 0.0303 | 0.0000 | 0.0200 | 0.9431 | 192.0 | 0.29 |
| **math500** | 500 | 0.0040 | 0.0040 | 0.0000 | 0.0000 | 0.8500 | 220.5 | 0.46 |
| **countdown** | 500 | 0.3100 | 0.3100 | 0.0000 | 0.5400 | 1.0000 | 64.0 | 0.24 |
| **sudoku** | 500 | 0.2900 | 0.2900 | 0.0000 | 0.4800 | 1.0000 | 128.0 | 0.35 |
| **Macro Avg** | 2819 | **0.1586** | 0.1586 | 0.0000 | 0.2600 | 0.9483 | 151.1 | 0.33 |
