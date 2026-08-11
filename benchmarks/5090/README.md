# RTX 5090 results

- GPU: NVIDIA GeForce RTX 5090 (driver 595.84), CUDA 12.8, torch 2.7.1, triton 3.3.1
- Measured 2026-08-11 with `bench_speed.py` (CUDA-graph timing, paired config selection, 31 paired reps)
- Workloads A1-A7 at batch 1 and 128; the rival column is the fastest baseline per case

| file | condition |
| --- | --- |
| `bench_speed.json` / `.log` | baselines as published (`peel_first=False, store_lse=True`); json rebuilt from the log, so it lacks the config fields |
| `bench_speed_eq.json` / `.log` | equalized baselines (`--equalize`: `peel_first=True, store_lse=False`) |
