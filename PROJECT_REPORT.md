# Team 12: Fast W8A8 inference for DiT-XL/2 — project report

December 2026

## Summary

We made image generation with the DiT-XL/2 diffusion transformer up to 1.8× faster on an A100 and 2.2× faster on an L4, with image quality equal to FP16 or better. We did it by running the model's matrix multiplications in 8-bit integers (W8A8) and writing our own GPU kernels so that the 8-bit path is actually fast in practice, not only in theory.

- **Speed:** at batch 32, one denoising step drops from 91.01 to 50.78 ms on A100 (v4c, 1.79×) and from 438.56 to 213.82 ms on L4 (2.05×). This beats TensorRT FP16 by 1.46× (A100) and 1.71× (L4).
- **Quality:** over three seeds of 10,000 images each, our v4 kernel scores FID 6.39 ± 0.12 against 6.61 ± 0.11 for FP16. v4c is slightly worse (6.84 ± 0.08) but faster.
- **Memory:** resident weights fall from 1,310 MiB (FP16) to 873 MiB, or 661 MiB with 8-bit adaLN weights (0.50×).
- **Batch 1:** the gain holds for a single image: 1.42× on A100 and 1.80× on L4 with v4c and 8-bit adaLN weights, as long as CUDA Graphs are used.

PTQ4DiT, the published research method for this model, showed that W8A8 keeps quality; it did not make inference faster. Our contribution is the system that turns W8A8 into measured speed on real GPUs.

## Background

Generating one image with DiT-XL/2 means running the same 675M-parameter transformer 50 times, so every millisecond saved per step is saved 50 times.

- **DiT-XL/2** is a diffusion transformer that makes 256×256 ImageNet images from a class label. It has 28 transformer blocks. Each block has four large matrix multiplications ("projections"): attention QKV, attention output, and the two MLP layers. These 112 projections do most of the arithmetic.
- **adaLN** (adaptive layer norm) is how the timestep and class steer each block: a small network produces a shift, scale and gate per block. Its weights are large (426 MiB across the 28 blocks in FP16), even though its compute is small.
- **Classifier-free guidance (CFG)** runs every image twice per step, once with its class and once without, and mixes the two. So a batch of 4 images is really a model batch of 8, and batch 1 is a model batch of 2 (512 tokens).
- **Sampling** uses 50 DDPM steps with guidance scale 1.5, then a VAE decoder turns the result into pixels.

**What W8A8 means.** Weights and activations are stored as 8-bit integers (W8 = 8-bit weights, A8 = 8-bit activations), so the GPU can use its INT8 tensor cores. Each tensor needs a *scale* that maps integers back to real values. INT8 tensor cores have about twice the throughput of FP16 on both GPUs, and 8-bit weights take half the memory.

**Why it is hard to get real speed.** A naive INT8 layer adds work around the multiplication: find the activation range, quantize, multiply, then convert back. Each of those is a separate trip through GPU memory and a separate kernel launch. Unless that overhead is removed, INT8 can end up no faster than FP16, or slower.

**PTQ4DiT, the research baseline.** [PTQ4DiT](https://arxiv.org/abs/2405.16005) (NeurIPS 2024) is post-training quantization for DiT. It balances outlier channels between weights and activations (Channel-wise Salience Balancing) and calibrates across timesteps (Spearman-guided Salience Calibration), and reports W8A8 FID 5.45 against 6.02 for FP32. Its released code ([external/PTQ4DiT-main/](external/PTQ4DiT-main/)) *simulates* quantization: values are rounded to 8-bit levels and then multiplied in floating point, with one static scale per activation tensor. Its README lists the re-parameterization for fast inference as unreleased. So PTQ4DiT shows that W8A8 can keep quality; it does not give faster inference.

## Our approach, step by step

We built the fast path in layers: first a quantization scheme that keeps quality without calibration, then kernels that remove the overhead around each INT8 multiplication, then CUDA Graphs to remove the CPU's launch cost. Each version below keeps everything from the one before it.

1. **Quantization scheme (W8A8).** The 112 projections use symmetric INT8 weights with one scale per output channel, computed once. Activations get one scale per token, computed on the fly from that token's largest value. Per-token scales follow how activation ranges change across tokens and timesteps, which a single static scale cannot (TensorRT INT8 with static scales falls to 14 dB PSNR). Attention itself stays in FP16. This needs no calibration data, unlike PTQ4DiT. [model_layers.py](fusion/src/fc1bench/model_layers.py)
2. **INT8 GEMMs tuned per GPU ("INT8 unfused").** Integer matrix multiplications accumulate in INT32, then apply the activation scale, weight scale and bias, and write FP16. A tuner picks the tile sizes for each matrix shape on the target GPU. Alone, this gives only 1.10× on A100 at batch 32, because quantizing activations is still a separate pass. [tuning.py](fusion/src/fc1bench/tuning.py)
3. **Fuse quantization into the kernels that produce activations (v2).** One Triton kernel does the gated residual add, LayerNorm, adaLN shift/scale and INT8 quantization together; another does GELU plus quantization before the last MLP layer. The full activation is never written to memory and read back just to be quantized. The adaLN projections of all 28 blocks run as one batched multiplication instead of 28. A100 batch 32: 1.32×. [fused_ops.py](fusion/src/fc1bench/fused_ops.py)
4. **Move more work into GEMM epilogues (v3).** The attention-output and fc2 GEMMs add the gated residual as they write their result. The fc1 GEMM applies GELU and quantizes its output in 128-column groups, which fc2 reads directly. This removes two more kernels and their memory traffic per block; it helps most on the bandwidth-poor L4 (1.86× at batch 32). [fused_gemm.py](fusion/src/fc1bench/fused_gemm.py)
5. **CUTLASS INT8 GEMMs (v4, v4c).** v4 uses NVIDIA CUTLASS kernels, which use the tensor cores better than our Triton GEMMs, for QKV and attention output (with the residual in the epilogue), and keeps v3's MLP. v4c uses CUTLASS for all four projections with per-token scales throughout. v4 has the better quality (finer 128-column groups into fc2); v4c is the fastest (1.79× on A100 at batch 32). [cutlass_gemm.py](fusion/src/fc1bench/cutlass_gemm.py)
6. **torch.compile and CUDA Graphs.** The whole denoising step is compiled, then captured once as a CUDA graph and replayed. Our kernels are registered as opaque custom ops so compilation has no graph breaks. Graphs are what make small batches fast: they remove about 20 ms of CPU launch time per step on A100 at batch 4.
7. **Optional: 8-bit adaLN weights (a8).** The batched adaLN weights are stored as INT8 with per-channel scales, cutting resident memory to 0.50× of FP16 at no quality cost (PSNR 33.30 vs 32.88 dB for v4). It also speeds up small batches, where reading these weights is a large share of the step. [adaln.py](fusion/src/fc1bench/adaln.py)
8. **Exploratory: group-wise W4A8.** 4-bit weights with one scale per 128 or 64 input channels, GPTQ-calibrated, unpacked to INT8 in registers by a Triton kernel. It brings projection weights to 213 MiB but costs about 3 FID points and is slower than W8A8, so it is not part of the main method. [w4a8.py](fusion/src/fc1bench/w4a8.py)

**Where each step helps.** The steps attack different costs, so their value depends on the GPU and batch size:

| Step | Cost it removes | Helps most |
| --- | --- | --- |
| INT8 GEMMs | Arithmetic time of the projections | Large batches, where GEMMs dominate |
| Fused quantization (v2), epilogues (v3) | Memory reads and writes between kernels | L4 (low memory bandwidth) and large batches |
| CUTLASS GEMMs (v4, v4c) | Inefficient use of INT8 tensor cores | A100, large batches |
| CUDA Graphs | CPU time spent launching kernels | Small batches, especially on A100 |
| 8-bit adaLN weights | Weight memory and weight reads | Memory-limited deployments, batch 1 |

## Results

W8A8 is faster than FP16 at every batch size we measured, on both GPUs, when the step runs with compile and CUDA Graphs. The gain grows with batch size on A100 and is largest on L4. Unless stated otherwise, a time is the median of 50 measurements of one CFG step after 10 warmups, on a Colab A100-SXM4-40GB and an L4, with PyTorch 2.14.1, CUDA 13.0 and Triton 3.8.0.

### Speed across batch sizes

![W8A8 speedup over FP16 by batch size](fusion/results_review/speedup_by_batch.svg)

*Source: [REVIEW_TRACKER.md](REVIEW_TRACKER.md) items 1 and 7. Batches 4–32 from the 2026-11-30 run, batch 1 from the 2026-12-03 run.*

The reason for the shape: at batch 32 the step is dominated by matrix multiplications, where INT8's 2× tensor-core throughput and halved weight traffic pay off. At batch 1 the A100 finishes an FP16 step in 4.56 ms, so there is little GEMM time left to save. The L4 is a much slower GPU, so even batch 1 is GEMM-heavy there and the speedup stays at 1.5–1.8×.

### Why CUDA Graphs matter

Without CUDA Graphs, our W8A8 step needs 27–30 ms of CPU time just to launch its kernels from Python, on both GPUs and at any small batch. The GPU work of a v4 step at batch 4 on A100 is only 10 ms, so the GPU sits idle two-thirds of the time, and v4 is slower than FP16 (29.83 vs 21.04 ms eager). FP16 calls PyTorch's built-in C++ operations, which launch more cheaply; our CUTLASS and Triton kernels go through Python wrappers. A CUDA graph records every launch once and replays the whole step with one CPU call, so only the GPU work remains: v4 at batch 4 drops to 10.15 ms. On A100, graphs speed up compiled FP16 by only 1.02–1.09× but are essential for our kernels below batch 16. On L4 the GPU work is long enough to hide the launch cost from batch 4 upward.

Step time in ms at batch 4 / 32 for each setting, applied to FP16 and W8A8 alike:

| Setting | A100 FP16 | A100 v4 | A100 v4c | L4 FP16 | L4 v4 | L4 v4c |
| --- | --- | --- | --- | --- | --- | --- |
| eager | 21.04 / 126.03 | 29.83 / 65.15 | 29.22 / 52.32 | 62.16 / 560.95 | 29.29 / 236.43 | 28.37 / 217.16 |
| compile | 13.64 / 93.22 | 30.78 / 66.24 | 29.43 / 52.73 | 45.68 / 439.95 | 29.73 / 224.69 | 28.88 / 215.37 |
| CUDA Graphs | 17.44 / 124.79 | 10.15 / 64.67 | 8.45 / 51.39 | 61.74 / 559.60 | 28.27 / 229.56 | 26.85 / 215.35 |
| compile + CUDA Graphs | 12.49 / 91.01 | 9.97 / 64.07 | 8.32 / 50.78 | 48.09 / 438.56 | 26.69 / 222.04 | 25.30 / 213.82 |

### Against existing inference frameworks

Step time in ms at batch 1 / 4 / 32, and image fidelity against FP32 (PSNR of decoded images, 16 images, higher is better):

| Implementation | A100 (ms) | L4 (ms) | PSNR A100 / L4 |
| --- | --- | --- | --- |
| Our FP16 (compile + graphs) | 4.56 / 12.49 / 91.01 | 13.52 / 48.09 / 438.56 | 51.07 / 50.34 dB |
| TensorRT 11.5 FP16 | 4.92 / 10.46 / 74.17 | 12.37 / 40.48 / 365.29 | 46.20 / 35.45 dB |
| torchao 0.18 W8A8 | 4.95 / 13.14 / 82.09 | 11.40 / 38.89 / 425.16 | 28.08 / 27.92 dB |
| TensorRT INT8 (static scales) | 4.68 / 8.26 / 55.63 | 9.14 / 26.96 / 268.56 | 14.37 / 14.32 dB |
| Ours W8A8 v4 | 4.15 / 9.97 / 64.07 | 9.01 / 26.69 / 222.04 | 32.88 / 32.37 dB |
| Ours W8A8 v4c | 3.46 / 8.32 / 50.78 | 8.36 / 25.30 / 213.82 | 28.86 / 28.94 dB |

- **TensorRT FP16** is the strongest float baseline at batch 4 and 32 (1.2× faster than our FP16). v4c beats it by 1.26–1.46× on A100 and 1.48–1.71× on L4.
- **TensorRT INT8** is about as fast as v4c on A100 at batch 4 and 32 (v4c is 1.35× faster at batch 1), but unusable: one static scale per activation tensor cannot follow DiT's activation ranges across timesteps, and PSNR collapses to 14 dB. With SmoothQuant it recovers to 26–27 dB, still below ours.
- **torchao W8A8** uses the same per-token idea as v4c and matches its quality, but without fused kernels it is barely faster than FP16 (1.03–1.11× at batch 32).
- vLLM-Omni was checked and does not support class-conditional DiT models.

### Image quality

FID compares the statistics of 10,000 generated images with real ImageNet images (lower is better). Each variant generated the same images from the same noise, three times with different seeds, and was scored with OpenAI's ADM evaluator:

| Variant | FID, seeds 1 / 2 / 3 | FID mean ± std | FID minus FP16, same seed |
| --- | --- | --- | --- |
| FP16 | 6.50 / 6.62 / 6.71 | 6.61 ± 0.11 | – |
| W8A8 v4 | 6.25 / 6.44 / 6.47 | 6.39 ± 0.12 | −0.25 / −0.18 / −0.24 |
| W8A8 v4c | 6.75 / 6.87 / 6.89 | 6.84 ± 0.08 | +0.25 / +0.24 / +0.18 |

The gap to FP16 has the same sign on every seed: v4 is slightly better than FP16 and v4c slightly worse, both by about 0.2 FID. The FP32 baseline scores 6.50 on seed 1, the same as FP16. For context, PTQ4DiT reports FID 5.45 for its simulated W8A8 against 6.02 for its FP32, using a different VAE decoder. PSNR (above) measures something stricter: how close each image is pixel-for-pixel to the FP32 image from the same noise. 29–33 dB means visibly the same image with small differences.

### Memory

Resident weights after the model is built, and the peak during one step (MiB, the same on both GPUs):

| Variant | Resident weights | Step peak, batch 1 / 4 / 32 | vs FP16 |
| --- | --- | --- | --- |
| FP16 | 1,310 | 1,343 / 1,367 / 1,584 | 1.00× |
| W8A8 v4 | 873 | 896 / 916 / 1,096 | 0.67× |
| W8A8 v4 + 8-bit adaLN | 661 | 684 / 696 / 884 | 0.50× |
| W4A8 + 8-bit adaLN | 456 | 479 / 499 / 671 | 0.35× |

The adaLN weights (426 MiB in FP16) are a third of the model, which is why storing them in 8 bits matters as much as quantizing the projections. W4A8 saves more memory but loses about 3 FID points (9.28 at best).

### Time to generate images

The full 50-step sampling loop, without the VAE decode: one image takes 0.30 s in FP16 and 0.23 s with v4c + 8-bit adaLN on A100, and 0.72 s vs 0.44 s on L4. A batch of 32 images takes 4.65 s vs 2.63 s (v4c) on A100 and 21.86 s vs 10.88 s on L4. When generating the 10,000-image sets at batch 32, A100 produced 6.84 images/s in FP16 and 12.09 images/s with v4c.

## What is new compared with existing methods

Our novelty is in the system, not in a new quantization formula: we turn W8A8 for DiT-XL/2 into measured speed by fusing quantization into the DiT block's own structure, and we show it beats the strongest available inference stacks at equal or better quality.

| Method | Target | Bits | Measured speed with real kernels? | How we differ |
| --- | --- | --- | --- | --- |
| [PTQ4DiT](https://arxiv.org/abs/2405.16005) (NeurIPS 2024) | DiT-XL/2 | W8A8, W4A8 | No: the abstract reports generation quality only; released code simulates quantization | We run real INT8 GEMMs and measure 1.3–2.2× speedups (v4c); per-token scales replace its calibration |
| [Q-DiT](https://arxiv.org/abs/2406.17343) | DiT-XL/2 | W6A8, W4A8 | No: accuracy only | Same model; we target speed at W8A8 rather than lower bit widths |
| [ViDiT-Q](https://arxiv.org/abs/2406.02540) (ICLR 2025) | Text-to-image and video DiTs | W8A8, W4A8 | Yes: 1.4–1.7× end-to-end, 2–2.5× memory | Closest in spirit. Different models, so numbers are not directly comparable; we add DiT-block fusions (adaLN, epilogues) and compare against TensorRT |
| [SVDQuant](https://arxiv.org/abs/2411.05007) (ICLR 2025) | FLUX.1 (12B) | W4A4 | Yes: 3.0× vs W4A16, 3.5× less memory | Targets 4-bit on large text-to-image models; we target 8-bit with no quality loss on a class-conditional DiT |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) (ICML 2023) | LLMs | W8A8 | Yes: up to 1.56× | An LLM technique; we measured it inside TensorRT INT8 on DiT, where it reaches 26–27 dB PSNR vs our 29–33 dB |
| [QServe](https://arxiv.org/abs/2405.04532) | LLM serving | W4A8 (+KV4) | Yes, vs TensorRT-LLM | Our W4A8 branch borrows its progressive (integer) group scales; on DiT it saved memory but not time |
| TensorRT 11.5 | General | FP16, INT8 | Yes (we measured it) | v4c is 1.26–1.46× faster than TensorRT FP16 on A100 and 1.48–1.71× on L4; TensorRT INT8 loses image quality (14 dB) |
| torchao 0.18 | General PyTorch | W8A8 | Yes (we measured it) | Same per-token numerics as v4c but no fused blocks: only 1.03–1.11× over FP16 at batch 32 |

The descriptions of other methods are taken from their arXiv abstracts; TensorRT and torchao were measured by us.

**Our specific contributions:**

1. **Fusion built around the DiT block.** The adaLN modulation, LayerNorm, gated residual and quantization run in one kernel; GELU and 128-column group quantization run in the fc1 epilogue and feed fc2 directly; residual adds run in the proj and fc2 epilogues. LLM-oriented tools have no notion of adaLN, so they cannot do these fusions.
2. **Treating adaLN as a first-class cost.** The 28 blocks' adaLN projections run as one batched GEMM, and their weights, a third of the model, can be stored in INT8. This takes resident memory to 0.50× of FP16 and adds 7–10% speed at batch 1. Projection-only quantization methods leave this third of the model in FP16.
3. **Calibration-free W8A8 at FP16 quality.** Per-token dynamic activation scales and per-channel weight scales need no calibration set, yet v4 matches or slightly beats FP16 FID on three seeds (6.39 ± 0.12 vs 6.61 ± 0.11).
4. **Measured against the strongest baselines, fairly.** Each optimization (compile, CUDA Graphs) is applied to FP16 and W8A8 alike; FP16 is also compared as TensorRT FP16; results cover two GPU classes, batches 1–32, 10,000-image FID over three seeds, and paired PSNR.
5. **A clear account of when INT8 pays off.** The CUDA Graphs ablation shows that fused INT8 blocks are launch-bound below about 30 ms of GPU work per step, so CUDA Graphs are a requirement, not an extra, for small-batch DiT inference.

**Built on existing work:** per-token activation and per-channel weight quantization, CUTLASS GEMMs, Triton, torch.compile, CUDA Graphs and GPTQ are all established techniques. The contribution is their combination for DiT and the evidence that it works.

## Limitations

The speedups depend on CUDA Graphs and on batch size, and the evaluation covers one model; these are the points to state carefully.

- **CUDA Graphs are required at small batch.** Without them, W8A8 is slower than compiled FP16 at batches 1, 4 and 8 on A100 and at batch 1 on L4, because launching our kernels from Python costs 27–30 ms per step. A C++ launcher or fewer, larger kernels would remove this; neither has been built.
- **The A100 gain shrinks at batch 1.** v4c is 1.32× faster than FP16 at batch 1 against 1.79× at batch 32. The L4 keeps 1.6–1.8×.
- **One model, one resolution.** All results are DiT-XL/2 at 256×256 on ImageNet. Text-to-image models and 512×512 were not evaluated.
- **Quality differences are small but real.** v4 is about 0.2 FID better than FP16 and v4c about 0.2 worse, consistently over three seeds. Paired PSNR (29–33 dB) shows the images are close to FP32 but not identical. Our FID values use the `sd-vae-ft-ema` decoder, while PTQ4DiT uses `sd-vae-ft-mse`, so their absolute numbers are not directly comparable.
- **W4A8 is not competitive yet.** It saves memory (0.35× of FP16 with 8-bit adaLN) but costs about 3 FID points and is slower than W8A8 on both GPUs.
- **Run-to-run variance.** Separate runs of the same configuration differ by up to 0.3% on A100 and about 4% on L4, which is why the README's tables show slightly different FP16 times.

## Where to find things

| What | Where |
| --- | --- |
| Project overview and headline tables | [README.md](README.md) |
| Reviewer experiments, with every answer and table | [REVIEW_TRACKER.md](REVIEW_TRACKER.md) |
| Kernels and model code | [fusion/src/fc1bench/](fusion/src/fc1bench/) (fused_ops, fused_gemm, cutlass_gemm, adaln, w4a8) |
| Latency, memory and framework benchmarks | [fusion/src/fc1bench/](fusion/src/fc1bench/) (latency_bench, memory_report, frameworks) |
| Experiment drivers for Colab | [fusion/scripts/](fusion/scripts/) (review_experiments.sh, full_benchmark.sh, colab_setup.sh) |
| Raw results | [fusion/results_full/](fusion/results_full/) (full benchmark), [fusion/results_review/](fusion/results_review/) (reviewer and batch-1 runs) |
| Earlier W8A8/W4A8 work and calibration experiments | [baseline/](baseline/) |
| PTQ4DiT authors' code | [external/PTQ4DiT-main/](external/PTQ4DiT-main/) |
