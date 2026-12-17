# Analysis plan

The experiment plan calls for leak-free diagnostics and figures 2-5. Keep each
analysis reproducible from immutable rollout JSONL and run metadata.

- Phase 0: reward calibration, parser failure rate, group reward variance, kernel
  bandwidth scan, ESS distribution, and masked-position count.
- Main figures: method comparison, bandwidth/beta sensitivity, sample efficiency,
  and pass@1 versus pass@k collapse.
- Leak-free controls: compare terminal-state kernels against trajectory snapshots
  and verify that visible/hidden token information is separated consistently.
- Store only aggregate artifacts in `artifacts/`; large raw outputs belong in
  ignored run directories.
