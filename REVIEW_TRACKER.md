# Reviewer experiments: tracker

This file tracks the experiments requested in the review of our W8A8 DiT-XL/2 work. Each item has a
checkbox, the code that implements it, and where its results are. A ticked item is measured, and its
results are in the listed folder. The numbers below are copied from the full tables in
[fusion/results_review/tables.md](fusion/results_review/tables.md), which
[review_tables.py](fusion/scripts/review_tables.py) builds from the raw results.

All GPU experiments run on Google Colab, on an **A100-SXM4-40GB** and an **L4**, with torch 2.14.1 + CUDA 13.0,
Triton 3.8.0 and CUTLASS v4.8.1. One CFG step means one `forward_with_cfg` call at model batch 2 × B. The timing is
the median of 50 CUDA-event measurements after 10 warmups. The PSNR check samples 16 images with paired noise, runs
50 DDPM steps with CFG 1.5, and compares the decoded images with FP32. FID, sFID, IS, Precision and Recall come from
the ADM evaluator on 10,000 images per variant (batch 32, 50 DDPM steps, CFG 1.5, `sd-vae-ft-ema`).

| # | Reviewer request | Status |
|---|---|---|
| 1 | Isolate the contribution of CUDA Graphs | ✅ done (A100, L4) |
| 2 | Compare against vLLM-Omni and TensorRT | ✅ done: vLLM-Omni checked (no DiT-XL/2 support); TensorRT and torchao measured on A100 and L4 |
| 3 | Runtime and quality in one table | ✅ done (A100, L4) |
| 4 | Complete 10,000-image FID, repeat over multiple seeds | ✅ done: three seeds at 10,000 images; L4 now also at 10,000 |
| 5 | Group-wise W4A8: memory savings vs quality | ✅ done, including two 10,000-image FIDs |
| 6 | Actual memory footprint vs FP16 (adaLN copy) | ✅ done (A100, L4) |
| 7 | Batch 1: latency, CUDA Graphs ablation, frameworks, memory | ✅ done (A100, L4) |

**How it was run.** VM setup: [colab_setup.sh](fusion/scripts/colab_setup.sh). Experiment driver, with one resumable
stage per item: [review_experiments.sh](fusion/scripts/review_experiments.sh), plus
[review_extra.sh](fusion/scripts/review_extra.sh) for the W4A8 64-column variants. The laptop side used
[colab_pack.sh](fusion/scripts/colab_pack.sh) to package the code and
[colab_watch.sh](fusion/scripts/colab_watch.sh) to keep the session alive and download each finished stage. Raw
per-GPU results are in [fusion/results_review/a100/](fusion/results_review/a100/) and
[fusion/results_review/l4/](fusion/results_review/l4/). Each finished stage's archive is in `pkg/` there, and its
contents are unpacked next to it.

---

## 1. CUDA Graphs ablation

Code: the scaffold tokens `compile` and `graph` in [latency_bench.py](fusion/src/fc1bench/latency_bench.py)
(stage `latency`). Results: `fusion/results_review/{a100,l4}/latency/summary.csv`, and section 1 of
[tables.md](fusion/results_review/tables.md), which also lists batches 8 and 16 and the 50-step sampling times.

- [x] FP16 eager (`sdpa_pure16`)
- [x] Compiled FP16 without CUDA Graphs (`sdpa_pure16_compile`)
- [x] FP16 with CUDA Graphs, no compile (`sdpa_graph_pure16`)
- [x] Compiled FP16 with CUDA Graphs (`sdpa_graph_pure16_compile`)
- [x] W8A8 v4 and v4c without CUDA Graphs (eager, compiled)
- [x] W8A8 v4 and v4c with CUDA Graphs (eager, compiled)
- [x] W8A8 speedup when FP16 also uses CUDA Graphs

Step latency in ms at batch 4 / 32:

| Setting (applied to both) | A100 FP16 | A100 v4 | A100 v4c | L4 FP16 | L4 v4 | L4 v4c |
|---|---:|---:|---:|---:|---:|---:|
| eager | 21.04 / 126.03 | 29.83 / 65.15 | 29.22 / 52.32 | 62.16 / 560.95 | 29.29 / 236.43 | 28.37 / 217.16 |
| compile | 13.64 / 93.22 | 30.78 / 66.24 | 29.43 / 52.73 | 45.68 / 439.95 | 29.73 / 224.69 | 28.88 / 215.37 |
| CUDA Graphs | 17.44 / 124.79 | 10.15 / 64.67 | 8.45 / 51.39 | 61.74 / 559.60 | 28.27 / 229.56 | 26.85 / 215.35 |
| compile + CUDA Graphs | 12.49 / 91.01 | 9.97 / 64.07 | 8.32 / 50.78 | 48.09 / 438.56 | 26.69 / 222.04 | 25.30 / 213.82 |

W8A8 speedup over FP16 when both use compile and CUDA Graphs, at batches 4 / 8 / 16 / 32:

| | A100 | L4 |
|---|---|---|
| v4 | 1.25× / 1.32× / 1.41× / 1.42× | 1.80× / 2.06× / 2.12× / 1.98× |
| v4c | 1.50× / 1.69× / 1.75× / 1.79× | 1.90× / 2.04× / 2.18× / 2.05× |

**Answer: yes.** The W8A8 speedup holds when FP16 also gets CUDA Graphs. On top of `torch.compile`, CUDA Graphs
speed up FP16 by 1.09× at batch 4 and 1.02× at batch 32 on A100, and not at all on L4. Our W8A8 blocks, however,
depend on CUDA Graphs at small batch. Without them, the fused blocks' many kernel launches cap A100 at about
30 ms per step for batches 4 to 16, so W8A8 is slower than FP16 at batches 4 and 8 (v4c compile-only: 0.46× and
0.83×). It is still faster at batches 16 and 32 (1.58×, 1.77×). On L4 the GPU time dominates, and W8A8 is 1.5–2.6×
faster than FP16 in every setting. Over a full 50-step sampling run at batch 32 on A100, FP16 takes 4.65 s and
v4c 2.63 s, both with compile and graphs.

## 2. Existing inference frameworks

Code: [frameworks.py](fusion/src/fc1bench/frameworks.py) (stage `frameworks`). It uses the same timed region as our
benchmark (one CFG step, CUDA-graph replay, median of 50) and the same paired 16-image PSNR check.
Results: `fusion/results_review/{a100,l4}/frameworks/frameworks.json`.

- [x] vLLM-Omni: not run, because it does not support this model. Its supported-model list (checked 2026-11-30) has
  no class-conditional DiT (`DiTPipeline` / `facebook/DiT-XL-2-256`). Its INT8/FP8 W8A8 path applies to
  text-to-image and video pipelines such as FLUX, Qwen-Image and HunyuanVideo.
  [Supported models](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/) ·
  [Diffusion features](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion_features/)
- [x] TensorRT 11.5 FP16: ONNX export of the CFG step (FP16, opset 19, static shapes), strongly typed engine,
  CUDA graph (A100, L4)
- [x] TensorRT INT8: explicit Q/DQ on the 112 projections, with per-channel INT8 weights and static per-tensor
  activations calibrated by max on seed-1000 trajectories (A100, L4)
- [x] TensorRT INT8 + SmoothQuant (alpha 0.5), batch 16, for PSNR (A100, L4)
- [x] torchao 0.18 W8A8 (`Int8DynamicActivationInt8WeightConfig` on the same 112 projections, compile + CUDA
  graphs) (A100, L4)

Step latency in ms, at batches 4 / 8 / 16 / 32:

| Implementation | A100 | A100 vs TRT FP16 (b4 / b32) | L4 | L4 vs TRT FP16 (b4 / b32) | PSNR A100 / L4 |
|---|---|---:|---|---:|---:|
| Ours FP16 (compile + graphs) | 12.49 / 23.57 / 46.55 / 91.01 | 0.84× / 0.82× | 48.09 / 106.87 / 225.52 / 438.56 | 0.84× / 0.83× | 51.07 / 50.34 dB |
| TensorRT FP16 | 10.46 / 19.48 / 38.49 / 74.17 | 1.00× / 1.00× | 40.48 / 83.12 / 167.67 / 365.29 | 1.00× / 1.00× | 46.20 / 35.45 dB |
| torchao W8A8 dynamic | 13.14 / 22.28 / 42.44 / 82.09 | 0.80× / 0.90× | 38.89 / 89.25 / 186.52 / 425.16 | 1.04× / 0.86× | 28.08 / 27.92 dB |
| TensorRT INT8 (static per-tensor) | 8.26 / 14.56 / 28.81 / 55.63 | 1.27× / 1.33× | 26.96 / 53.25 / 118.14 / 268.56 | 1.50× / 1.36× | 14.37 / 14.32 dB |
| TensorRT INT8 + SmoothQuant | – / – / 30.19 / – | | – / – / 123.17 / – | | 26.99 / 26.07 dB |
| Ours W8A8 v4 | 9.97 / 17.84 / 32.93 / 64.07 | 1.05× / 1.16× | 26.69 / 51.83 / 106.30 / 222.04 | 1.52× / 1.65× | 32.88 / 32.37 dB |
| Ours W8A8 v4c | 8.32 / 13.96 / 26.62 / 50.78 | 1.26× / 1.46× | 25.30 / 52.40 / 103.28 / 213.82 | 1.60× / 1.71× | 28.86 / 28.94 dB |

**Answer.** TensorRT FP16 is a stronger FP16 baseline than compiled FP16 with graphs: 1.2× faster on both GPUs.
Against it, v4c is 1.26–1.46× faster on A100 and 1.60–1.71× on L4, and v4 is 1.05–1.16× and 1.52–1.65× faster.

TensorRT INT8 runs at about v4c's speed on A100 (v4c is 4–10% faster from batch 8 up) and slower on L4 (v4c is
1.02–1.26× faster). TensorRT INT8 GEMMs take one static scale per activation tensor, which breaks DiT, whose
activation ranges change with the timestep: 14.4 dB on both GPUs. SmoothQuant brings this back to 26–27 dB, still
below v4c (28.9 dB) and v4 (32.4–32.9 dB).

torchao uses the same dynamic per-token quantizer as v4c, with similar quality (27.9–28.1 dB). It is only 1.11×
(A100) and 1.03× (L4) faster than our FP16 at batch 32. It is also slower than TensorRT FP16 everywhere except
batch 4 on L4.

## 3. Runtime and quality in one table

Code: [review_tables.py](fusion/scripts/review_tables.py). The table joins step latency, speedup, images/s, FID,
sFID, IS, Precision, Recall and PSNR per variant. Results: section 3 of
[tables.md](fusion/results_review/tables.md), which also lists INT8 unfused, v2, v4w and FP32.

- [x] A100 table
- [x] L4 table

**A100.** Step latency at batch 32 with compile + CUDA graphs, quality on seed 1 (10,000 images), with FID also
given as the mean ± standard deviation over seeds 1–3. PSNR is from the 16-image paired check.

| Variant | step (ms) | speedup | images/s | FID | FID, 3 seeds | sFID | IS | Precision | Recall | PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | | | 3.41 | 6.50 | | 21.02 | 242.09 | 0.7837 | 0.6658 | – |
| FP16 | 91.01 | 1.00× | 6.84 | 6.50 | 6.61 ± 0.11 | 21.02 | 241.39 | 0.7843 | 0.6652 | 51.07 dB |
| v3 | 71.07 | 1.29× | 8.78 | 6.23 | | 20.32 | 248.89 | 0.7907 | 0.6590 | 32.52 dB |
| v4 | 64.07 | 1.42× | 9.70 | 6.25 | 6.39 ± 0.12 | 20.31 | 248.96 | 0.7893 | 0.6617 | 32.88 dB |
| v4c | 50.78 | 1.79× | 12.09 | 6.75 | 6.84 ± 0.08 | 21.49 | 236.65 | 0.7785 | 0.6746 | 28.86 dB |
| W4A8 GPTQ, 128-col. groups | 107.70 | 0.85× | 5.86 | 10.37 | | 24.30 | 189.13 | 0.7045 | 0.6895 | 22.63 dB |
| W4A8 GPTQ, 64-col. groups + INT8 adaLN | 116.30 | 0.78× | 5.42 | 9.28 | | 23.22 | 199.38 | 0.7270 | 0.6831 | 23.97 dB |

The v3 step time is from the earlier full benchmark, with its own FP16 run (91.37 ms).

**L4.** Same, with quality on seed 2 (10,000 images, generated on the L4).

| Variant | step (ms) | speedup | images/s | FID | sFID | IS | Precision | Recall | PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 438.56 | 1.00× | 1.48 | 6.62 | 21.16 | 240.24 | 0.7863 | 0.6699 | 50.34 dB |
| v4 | 222.04 | 1.98× | 2.83 | 6.44 | 20.53 | 244.24 | 0.7905 | 0.6660 | 32.37 dB |
| v4c | 213.82 | 2.05× | 2.99 | 6.87 | 21.58 | 236.03 | 0.7742 | 0.6704 | 28.94 dB |
| W4A8 GPTQ, 128-col. groups | 289.57 | 1.51× | | | | | | | 23.30 dB |

## 4. 10,000-image FID and multiple seeds

Code: [generate.py](fusion/src/fc1bench/generate.py) `--seed` and [image_quality.py](fusion/src/fc1bench/image_quality.py)
`--baseline` (stages `gen` and `quality`). Each seed changes every batch's class labels, initial noise and
sampling noise. Results: `fusion/results_review/{a100,l4}/gen_s<seed>/quality/`, and section 4 of
[tables.md](fusion/results_review/tables.md).

- [x] Seed 1, A100, 10,000 images: FP32, FP16, INT8, v2, v3, v4, v4w, v4c
  ([results_full/a100/gen/quality](fusion/results_full/a100/gen/quality/comparison.md))
- [x] Seed 2, L4, 10,000 images: FP16, v4, v4c. This completes the L4 evaluation at 10,000 images
  ([gen_s2/quality](fusion/results_review/l4/gen_s2/quality/comparison.md)).
- [x] Seed 3, A100, 10,000 images: FP16, v4, v4c
  ([gen_s3/quality](fusion/results_review/a100/gen_s3/quality/comparison.md))
- [x] Mean and standard deviation over seeds 1–3

| Variant | FID seed 1 / 2 / 3 | FID mean ± std | ΔFID vs FP16, same seed | sFID mean ± std | IS mean ± std |
|---|---:|---:|---:|---:|---:|
| FP16 | 6.50 / 6.62 / 6.71 | 6.61 ± 0.11 | – | 21.03 ± 0.13 | 239.70 ± 2.01 |
| v4 | 6.25 / 6.44 / 6.47 | 6.39 ± 0.12 | −0.25 / −0.18 / −0.24 | 20.40 ± 0.11 | 244.71 ± 4.04 |
| v4c | 6.75 / 6.87 / 6.89 | 6.84 ± 0.08 | +0.25 / +0.24 / +0.18 | 21.45 ± 0.16 | 235.07 ± 2.21 |

**Answer.** Changing the seed moves every variant's FID by about 0.1–0.2. The gap to FP16 at the same seed is
stable: v4 is better than FP16 on all three seeds (mean −0.22), and v4c is worse on all three (mean +0.23). sFID,
IS and Precision keep the same order on every seed. Seed 2 was generated on the L4, so the L4 now has its own
10,000-image numbers.

## 5. Group-wise W4A8

Code: [w4a8.py](fusion/src/fc1bench/w4a8.py) (packing, RTN and GPTQ quantizers, Triton W4A8 GEMM with fused
epilogues, fused block) and [gptq.py](fusion/src/fc1bench/gptq.py) (calibration Hessians + GPTQ), with tests in
[test_w4a8.py](fusion/tests/test_w4a8.py). Scaffold tokens: `w4` (FP16 group scales), `w4i` (integer group scales),
`g64` (64-column groups); mode `w4a8`. The weights use 4-bit symmetric codes with one scale per 128 (or 64) input
channels. Activations are INT8, with the same numerics as v4: per-token, and per 128-column group for the fc2 input.
Results: `fusion/results_review/{a100,l4}/{paired,latency,latency_extra,memory,gptq}/` and
`fusion/results_review/a100/{gen_s1,gen_s1w4g64}/quality/`, and section 5 of
[tables.md](fusion/results_review/tables.md).

- [x] Kernel tests pass on A100 and L4 (both scale formats, groups of 64 and 128, plain / residual /
  GELU+group-quant epilogues; within FP16 output rounding of a float64 reference)
- [x] GPTQ weights. GPTQ lowers the mean relative output error of the 112 projections from 9.2e-3 (RTN) to
  3.0e-3 with 128-column groups, and to 2.3e-3 with 64-column groups.
- [x] Paired PSNR: RTN vs GPTQ, FP16 vs integer group scales, 128 vs 64 columns
- [x] Step latency vs v4 / v4c (A100, L4)
- [x] Memory vs W8A8 and FP16
- [x] 10,000-image FID, seed 1, A100: W4A8 GPTQ g128, and W4A8 GPTQ g64 + INT8 adaLN

A100 (batch 32, compile + CUDA graphs; FID on seed 1, 10,000 images):

| Variant | projection weights | resident weights | PSNR vs FP32 | FID | step b4 / b32 |
|---|---:|---:|---:|---:|---:|
| FP16 | 850 MiB | 1,310 MiB | 51.07 dB | 6.50 | 12.49 / 91.01 ms |
| W8A8 v4 | 425 MiB | 873 MiB | 32.88 dB | 6.25 | 9.97 / 64.07 ms |
| W4A8 RTN | 213 MiB | 669 MiB | 20.65 dB | | 15.54 / 107.70 ms |
| W4A8 GPTQ | 213 MiB | 669 MiB | 22.63 dB | 10.37 | 15.54 / 107.70 ms |
| W4A8 GPTQ, integer group scales | 213 MiB | 666 MiB | 21.83 dB | | 17.47 / 118.56 ms |
| W4A8 GPTQ, 64-column groups | 213 MiB | 675 MiB | 24.15 dB | | 17.30 / 116.54 ms |
| W4A8 GPTQ + INT8 adaLN | 213 MiB | 456 MiB | 23.15 dB | | 15.37 / 107.53 ms |
| W4A8 GPTQ, 64-column groups + INT8 adaLN | 213 MiB | 463 MiB | 23.97 dB | 9.28 | 17.11 / 116.30 ms |

On L4, W4A8 GPTQ runs at 32.04 / 289.57 ms (b4 / b32) and the 64-column + INT8 adaLN variant at
34.00 / 301.55 ms, against 48.09 / 438.56 ms for FP16 and 26.69 / 222.04 ms for v4.

For context, the PTQ4DiT paper reports W4A8 at FID 9.17, sFID 24.29, IS 179.95 and Precision 0.7052, against
6.02 for its FP32, using a different VAE decoder (`sd-vae-ft-mse`).

**Answer.** Group-wise W4 halves the projection weights again: 850 MiB in FP16, 425 MiB in W8A8 and 213 MiB in
W4A8. With INT8 adaLN weights, the whole model's resident weights drop to 456–463 MiB, 0.35× of FP16 and
0.52–0.53× of W8A8. Quality drops sharply, though:

| | FID | sFID | IS | Precision |
|---|---:|---:|---:|---:|
| FP16 | 6.50 | 21.02 | 241.4 | 0.784 |
| W8A8 v4 | 6.25 | | | |
| Best W4A8 (GPTQ, 64-column groups, INT8 adaLN) | 9.28 | 23.22 | 199.4 | 0.727 |
| W4A8 with 128-column groups | 10.37 | | | |

GPTQ gains about 2 dB PSNR over round-to-nearest, and 64-column groups add another 0.8–1.5 dB. Integer group
scales lose quality and, in our Triton kernel, also speed. The W4A8 kernel saves memory but not time: it is
slower than FP16 on A100 (0.78–0.85×), and on L4 it is 1.5× faster than FP16 but slower than W8A8 (2.0×).

So W4A8 gives a real memory saving only at a severe quality cost (+2.8 FID over FP16, close to PTQ4DiT's published
W4A8 degradation of +3.2). W8A8 v4 with INT8 adaLN weights already halves the resident memory (0.50×) and keeps
v4's paired PSNR (33.3 dB); its FID was not measured separately.

## 6. Memory footprint

Code: [memory_report.py](fusion/src/fc1bench/memory_report.py) (stage `memory`), and optional INT8 storage for
the batched adaLN weights in [adaln.py](fusion/src/fc1bench/adaln.py) (token `a8`). Results:
`fusion/results_review/{a100,l4}/memory/memory.json`, and section 6 of
[tables.md](fusion/results_review/tables.md).

- [x] Resident weights by category (projections, adaLN, other) per variant
- [x] Whether the fused blocks keep a second FP16 copy of the adaLN weights
- [x] Step peak memory at batches 4 and 32
- [x] INT8 adaLN weights: memory, PSNR and latency

Measured with the PyTorch allocator after the model is built exactly as in the latency benchmark. Every storage
is counted once. Identical on A100 and L4, in MiB:

| Variant | resident weights | of which adaLN | step peak b4 | step peak b32 | vs FP16 (resident) |
|---|---:|---:|---:|---:|---:|
| FP16 | 1,310 | 426 | 1,367 | 1,584 | 1.00× |
| W8A8 v4 / v4c | 873 | 426 | 916 / 917 | 1,096 / 1,167 | 0.67× |
| W8A8 v4 / v4c + INT8 adaLN | 661 | 214 | 696 / 713 | 884 / 955 | 0.50× |
| W4A8 | 669 | 426 | 711 | 892 | 0.51× |
| W4A8 + INT8 adaLN | 456 | 214 | 499 | 671 | 0.35× |

**Answer.** The fused blocks do not keep a second FP16 copy of the adaLN weights. `prepare_fused` concatenates the
28 blocks' adaLN weights into one buffer (426 MiB) and points each block's Linear at its slice. The report finds
those 28 weights as views into that buffer, and the resident total (873 MiB) has room for only one copy. With
FP16 adaLN, W8A8 uses 0.67× of FP16's resident memory and 0.69× of its step peak at batch 32. Storing the adaLN
weights as INT8 with per-channel scales cuts W8A8 to 0.50×, and it costs no quality: PSNR is 33.30 dB vs 32.88 dB
for v4, and 28.41 dB vs 28.86 dB for v4c. It also leaves the A100 step time unchanged or slightly better
(v4c b32: 50.53 vs 50.78 ms).

## 7. Batch 1

Code: stages `latency_b1`, `memory_b1` and `frameworks_b1` in
[review_experiments.sh](fusion/scripts/review_experiments.sh), run as
`review_experiments.sh <gpu> env latency_b1 memory_b1 frameworks_b1`. One image per step, so the CFG model batch is
2 (512 tokens). Same software as items 1–6. W4A8 uses round-to-nearest weights, which run the same kernels as the
GPTQ weights. Quality is not re-measured: the activation quantizers are per token, so outputs do not depend on the
batch size. The output error vs FP32 at batch 1 is within 3–7% of the batch-4 value for every variant (v4 0.0114 vs
0.0118, v4c 0.0143 vs 0.0138 on L4), and the difference comes from the different images in the batch. Results:
`fusion/results_review/{a100,l4}/{latency_b1,memory_b1,frameworks_b1}/`.

- [x] CUDA Graphs / compile ablation for FP16, v4 and v4c (A100, L4)
- [x] INT8 adaLN and W4A8 step latency (A100, L4)
- [x] 50-step sampling time for one image (A100, L4)
- [x] TensorRT FP16 / INT8 and torchao W8A8 (A100, L4)
- [x] Resident weights and step peak (A100, L4)

Step latency in ms at batch 1:

| Setting (applied to both) | A100 FP16 | A100 v4 | A100 v4c | L4 FP16 | L4 v4 | L4 v4c |
|---|---:|---:|---:|---:|---:|---:|
| eager | 19.07 | 28.56 | 27.37 | 18.52 | 28.15 | 27.48 |
| compile | 7.51 | 29.15 | 28.11 | 14.18 | 28.48 | 27.20 |
| CUDA Graphs | 6.57 | 4.21 | 3.45 | 16.49 | 9.23 | 8.61 |
| compile + CUDA Graphs | 4.56 | 4.15 | 3.46 | 13.52 | 9.01 | 8.36 |

All variants with compile + CUDA Graphs, and the other frameworks with CUDA-graph replay. The 50-step time is the full
DDPM loop for one image, without the VAE decode:

| Implementation | A100 step (ms) | A100 vs our FP16 | A100 50 steps (s) | L4 step (ms) | L4 vs our FP16 | L4 50 steps (s) | step peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ours FP16 | 4.56 | 1.00× | 0.30 | 13.52 | 1.00× | 0.72 | 1,343 |
| TensorRT FP16 | 4.92 | 0.93× | | 12.37 | 1.09× | | |
| torchao W8A8 dynamic | 4.95 | 0.92× | | 11.40 | 1.19× | | |
| TensorRT INT8 (static per-tensor) | 4.68 | 0.97× | | 9.14 | 1.48× | | |
| v4 | 4.15 | 1.10× | 0.28 | 9.01 | 1.50× | 0.50 | 896 |
| v4c | 3.46 | 1.32× | 0.24 | 8.36 | 1.62× | 0.48 | 898 |
| v4 + INT8 adaLN | 3.97 | 1.15× | 0.27 | 8.27 | 1.64× | 0.46 | 684 |
| v4c + INT8 adaLN | 3.22 | 1.42× | 0.23 | 7.52 | 1.80× | 0.44 | 686 |
| W4A8, 128-col. groups | 5.89 | 0.77× | 0.37 | 10.92 | 1.24× | 0.60 | 691 |
| W4A8, 64-col. groups | 6.96 | 0.66× | 0.42 | 12.58 | 1.08× | 0.69 | |
| W4A8 + INT8 adaLN | 5.72 | 0.80× | 0.36 | 10.13 | 1.34× | 0.56 | 479 |

The step peak is from the memory report, identical on A100 and L4. Resident weights are as in item 6.

**Answer.** W8A8 is still faster than FP16 at batch 1, but by less than at larger batches. With compile and CUDA
Graphs on both, v4c is 1.32× faster than FP16 on A100 (1.50× at batch 4, 1.79× at batch 32) and 1.62× on L4. v4 is
1.10× and 1.50×. Storing the adaLN weights as INT8 matters more at batch 1 than at batch 32, because reading them is
a larger share of a short step: v4c + INT8 adaLN is the fastest variant on both GPUs, at 1.42× (A100) and 1.80× (L4).
Against TensorRT FP16 it is 1.53× (A100) and 1.64× (L4) faster, and it also beats TensorRT INT8 on both. On A100, our
compiled FP16 with graphs is faster than TensorRT FP16 at batch 1 (4.56 vs 4.92 ms).

Without CUDA Graphs, W8A8 loses at batch 1 on both GPUs. v4 and v4c take 27–29 ms per step whether eager or
compiled, on both GPUs, which is the time the CPU needs to launch the fused blocks' kernels from Python. On A100 this
makes them 3.6–3.9× slower than compiled FP16. W4A8 is slower than FP16 on A100 (0.66–0.80×) and slower than every
W8A8 variant on both GPUs.

---

## Run log

| Date (2026) | GPU | Session | What | Compute units |
|---|---|---|---|---:|
| 11-30 | L4 | t12-rl4 | setup; seed-2 generation, paused at 3,264 FP16 images; tests, GPTQ, paired, latency, memory, torchao; seed-2 generation resumed and finished; ADM seed 2; TensorRT; W4A8 g64 latency and memory | ≈ 18 |
| 11-30 | A100 | t12-ra100 | after ~1.7 h of "Service Unavailable": setup; seed-3 generation; tests, GPTQ, paired, latency, memory, TensorRT, torchao; ADM seed 3; W4A8 g64 runs; W4A8 FIDs | ≈ 35 |

| 12-03 | L4 | t12-b1l4 | batch 1: env, latency_b1, memory_b1, frameworks_b1 | |
| 12-03 | A100 | t12-b1a100 | batch 1: env, latency_b1, memory_b1, frameworks_b1 | |

Total: 53.45 compute units (balance 64.21 → 10.76). Both sessions are stopped. The batch-1 runs used 4.84 units for
both GPUs together (balance 10.56 → 5.72); both sessions are stopped.
