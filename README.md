# Team 12 · Quantized DiT-XL/2 inference

Our approach accelerates image generation with DiT-XL/2 by running its attention and MLP projections in INT8. At batch 32, it reduced median denoising-step latency from **91.10 to 69.08 ms on A100 (1.32×)** and from **474.46 to 310.04 ms on L4 (1.53×)**. These speedups are relative to the fastest compiled FP16 configuration measured on the same GPU. In the [full benchmark of all kernel versions](#full-benchmark-of-all-kernel-versions), v4 reached **1.42× on A100 and 2.05× on L4** at batch 32, and v4c reached **1.79× on A100**. With 10,000 generated images on A100, v4 scored an FID of **6.25**, against 6.50 for FP32. Over three seeds of 10,000 images, v4 scored **6.39 ± 0.12** against **6.61 ± 0.11** for FP16. At batch 32, v4c is **1.46× faster than TensorRT FP16 on A100 and 1.71× on L4**. At batch 1, v4c is **1.32× faster than FP16 on A100 and 1.62× on L4**. [Reviewer experiments](#reviewer-experiments). PTQ4DiT is the research baseline. The repository also includes the authors’ released implementation. [PTQ4DiT code and usage](external/PTQ4DiT-main/README.md)

## How our approach works

1. **Quantize the four projections in each of the 28 transformer blocks.** The attention QKV projection, attention output projection, and two MLP linear layers use symmetric INT8 weights with one scale per output channel. At inference, each input token gets its own INT8 activation scale. This is the W8A8 configuration. The attention calculation itself uses floating-point scaled dot-product attention. [Quantized layers](fusion/src/fc1bench/model_layers.py)
2. **Quantize activations where they are produced.** A Triton kernel combines the gated residual update, layer normalization, adaptive shift and scale, and quantization where these operations meet. A second kernel combines GELU and quantization before the last MLP projection. This avoids writing the full intermediate activations to GPU memory and reading them back just to quantize them. All 28 blocks also share one matrix multiplication for their adaptive layer normalization parameters. [DiT block implementation](fusion/src/fc1bench/fused_ops.py)
3. **Tune the integer matrix multiplications and replay the step.** The projection kernels accumulate in INT32, apply the activation and weight scales and bias, and return FP16 outputs. The tuner selects a configuration for each matrix shape on the target GPU. We compile the forward pass with `torch.compile` and replay it with CUDA graphs. [Matrix multiplication kernels](fusion/src/fc1bench/optimized.py) · [Tuner](fusion/src/fc1bench/tuning.py)

## Measured latency and image quality

Each timing covers one classifier-free guidance step on ImageNet 256×256 with guidance scale 1.5. A batch of 32 images gives 64 model inputs because guidance uses conditional and unconditional predictions. The table reports medians over 50 CUDA-event measurements after 10 warmups. Both methods use scaled dot-product attention, CUDA graphs, and compilation. [A100 measurements](fusion/results/a100/summary.csv) · [L4 measurements](fusion/results/l4/summary.csv)

| Image batch | A100 FP16 | A100 our approach | Speedup | L4 FP16 | L4 our approach | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12.53 ms | 10.46 ms | 1.20× | 49.37 ms | 29.44 ms | 1.68× |
| 8 | 23.43 ms | 18.47 ms | 1.27× | 115.32 ms | 65.02 ms | 1.77× |
| 16 | 46.97 ms | 35.38 ms | 1.33× | 245.46 ms | 152.75 ms | 1.61× |
| 32 | 91.10 ms | 69.08 ms | 1.32× | 474.46 ms | 310.04 ms | 1.53× |

A separate 16-image check ran the full 50-step sampler using matched noise and compared the decoded W8A8 images with FP32. Median PSNR was **29.16 dB on A100** and **29.50 dB on L4**. The earlier W8A8 and W4A8 experiments include a separate 250-image evaluation with FID, spatial FID, Inception Score, precision, and recall. [A100 paired check](fusion/results/a100/accuracy_fused.json) · [L4 paired check](fusion/results/l4/accuracy_fused.json) · [250-image baseline results](baseline/results/quality_250img/)

## Full benchmark of all kernel versions

Each GPU ran the same driver on eight configurations, using PyTorch 2.14.1 with CUDA 13.0, Triton 3.8.0 and CUTLASS 2c85f49. All five kernel test suites passed on both GPUs. [Benchmark driver](fusion/scripts/full_benchmark.sh) · [A100 results](fusion/results_full/a100/) · [L4 results](fusion/results_full/l4/)

| Version | Design |
| --- | --- |
| FP32, FP16 | Pretrained model in floating point, compiled, with CUDA graphs |
| INT8 unfused | W8A8 projections with integer GEMM tiles tuned on the GPU. Quantization and the other block operations run as separate kernels. |
| v2 | Our approach described above. Triton kernels fuse activation quantization into the operations that produce the activations. |
| v3 | The proj and fc2 GEMM epilogues add the gated residual. The fc1 epilogue applies GELU and quantizes its output in 128-column groups, which fc2 reads directly. [v3 GEMMs](fusion/src/fc1bench/fused_gemm.py) |
| v4 | CUTLASS INT8 GEMMs for qkv and for proj with the residual add, combined with the v3 MLP. [CUTLASS GEMMs](fusion/src/fc1bench/cutlass_gemm.py) |
| v4w | v4 with 256-column quantization groups in the MLP |
| v4c | CUTLASS GEMMs for all four projections with one activation scale per token, as in v2, plus a fused GELU and quantization kernel |

### Step latency

Each value is the median latency of one classifier-free guidance step over 50 CUDA-event measurements after 10 warmups. The FP16 row gives the compiled FP16 time. The other rows give the speedup over FP16 on the same GPU and batch.

| Version | A100 batch 4 | A100 batch 8 | A100 batch 16 | A100 batch 32 | L4 batch 4 | L4 batch 8 | L4 batch 16 | L4 batch 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 12.48 ms | 23.77 ms | 46.88 ms | 91.37 ms | 48.20 ms | 109.50 ms | 236.88 ms | 455.09 ms |
| INT8 unfused | 0.96× | 1.02× | 1.07× | 1.10× | 1.42× | 1.41× | 1.35× | 1.25× |
| v2 | 1.17× | 1.28× | 1.32× | 1.32× | 1.75× | 1.74× | 1.64× | 1.51× |
| v3 | 1.14× | 1.20× | 1.28× | 1.29× | 1.79× | 1.96× | 1.95× | 1.86× |
| v4 | 1.24× | 1.33× | 1.42× | 1.42× | 1.90× | 2.17× | 2.17× | 2.05× |
| v4w | 1.19× | 1.18× | 1.32× | 1.36× | 1.79× | 2.11× | 2.19× | 2.03× |
| v4c | 1.49× | 1.70× | 1.75× | 1.79× | 1.90× | 2.07× | 2.24× | 2.05× |

At batch 32, a step takes 64.20 ms with v4 and 50.96 ms with v4c on A100, and 222.11 ms with v4 and 222.29 ms with v4c on L4. A full 50-step sampling run for 32 images takes 4.68 s with FP16 and 2.65 s with v4c on A100, and 21.99 s with FP16 and 11.10 s with v4c on L4.

### Image quality

Every version generated the same images, with the same class labels, initial noise and sampling noise. Generation used batch 32, 50 DDPM steps, guidance scale 1.5 and the pinned `sd-vae-ft-ema` decoder, and the FP32 baseline used TF32 matrix multiplication. OpenAI's ADM evaluator computed the metrics against the ImageNet 256×256 reference batch. The PSNR column comes from a separate paired check of 16 images with matched noise, decoded and compared with FP32. Images per second is the sampling throughput during generation.

**A100, 10,000 images per version**

| Version | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ | PSNR vs FP32 ↑ | Images/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 6.50 | 21.02 | 242.09 | 0.7837 | 0.6658 | – | 3.41 |
| FP16 | 6.50 | 21.02 | 241.39 | 0.7843 | 0.6652 | 51.07 dB | 6.84 |
| INT8 unfused | 6.74 | 21.45 | 235.75 | 0.7783 | 0.6722 | 28.98 dB | 7.49 |
| v2 | 6.76 | 21.46 | 237.04 | 0.7789 | 0.6769 | 29.16 dB | 9.02 |
| v3 | 6.23 | 20.32 | 248.89 | 0.7907 | 0.6590 | 32.52 dB | 8.78 |
| v4 | 6.25 | 20.31 | 248.96 | 0.7893 | 0.6617 | 32.88 dB | 9.70 |
| v4w | 6.33 | 20.62 | 245.34 | 0.7886 | 0.6646 | 33.84 dB | 9.29 |
| v4c | 6.75 | 21.49 | 236.65 | 0.7785 | 0.6746 | 28.86 dB | 12.09 |

For the same setting with 10,000 images, the PTQ4DiT authors report FID 6.02, sFID 21.77, IS 246.24 and precision 0.7812 for FP32, and FID 5.45, sFID 19.50, IS 250.68 and precision 0.7882 for PTQ4DiT W8A8. [PTQ4DiT paper](https://arxiv.org/abs/2405.16005)

**L4, 5,000 images per version**

| Version | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ | PSNR vs FP32 ↑ | Images/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 10.59 | 38.29 | 234.22 | 0.7826 | 0.7430 | – | 0.71 |
| FP16 | 10.62 | 38.26 | 232.92 | 0.7854 | 0.7414 | 50.34 dB | 1.44 |
| INT8 unfused | 10.88 | 38.82 | 226.49 | 0.7726 | 0.7470 | 28.69 dB | 1.79 |
| v2 | 10.91 | 38.86 | 226.02 | 0.7736 | 0.7434 | 29.38 dB | 2.17 |
| v3 | 10.29 | 37.54 | 239.99 | 0.7946 | 0.7381 | 34.13 dB | 2.67 |
| v4 | 10.24 | 37.55 | 241.75 | 0.7872 | 0.7409 | 32.37 dB | 2.78 |
| v4w | 10.38 | 37.87 | 234.41 | 0.7786 | 0.7441 | 32.82 dB | 2.86 |
| v4c | 10.91 | 38.84 | 225.60 | 0.7748 | 0.7475 | 28.94 dB | 2.87 |

### Sample images

Each version generated the same ten ImageNet classes with the same noise. Rows are versions and columns are classes. [Showcase script](fusion/scripts/showcase.sh) · [L4 grid](fusion/results_full/l4/showcase/showcase_grid_l4.jpg)

![Samples from every version on A100](fusion/results_full/a100/showcase/showcase_grid_a100.jpg)

### Run the full benchmark

After step 1 of [Run our approach](#run-our-approach), run the following from `fusion/` on a runtime with Nsight Systems installed. The arguments are the GPU tag and the number of images per version. Results go to `/content/full` and `/content/showcase`.

```bash
git clone https://github.com/NVIDIA/cutlass.git /content/cutlass
git -C /content/cutlass checkout 2c85f497547eb441f0fe80bfb0fb2e6f9add1719
bash scripts/full_benchmark.sh a100 10000
bash scripts/showcase.sh a100
```

## Reviewer experiments

These experiments answer the review of this work. Each ran on a Colab A100-SXM4-40GB and an L4 with PyTorch 2.14.1, CUDA 13.0, Triton 3.8.0 and CUTLASS v4.8.1. The tracker lists every request with its code and results. The full tables add batches 8 and 16, the 50-step sampling times and every variant. [Tracker](REVIEW_TRACKER.md) · [Full tables](fusion/results_review/tables.md) · [A100 results](fusion/results_review/a100/) · [L4 results](fusion/results_review/l4/)

### CUDA graphs

Every combination of `torch.compile` and CUDA graphs was timed and applied identically to FP16 and W8A8. The table gives the step latency at batch 4 / 32. [Latency benchmark](fusion/src/fc1bench/latency_bench.py)

| Setting | A100 FP16 | A100 v4 | A100 v4c | L4 FP16 | L4 v4 | L4 v4c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 21.04 / 126.03 ms | 29.83 / 65.15 ms | 29.22 / 52.32 ms | 62.16 / 560.95 ms | 29.29 / 236.43 ms | 28.37 / 217.16 ms |
| Compile | 13.64 / 93.22 ms | 30.78 / 66.24 ms | 29.43 / 52.73 ms | 45.68 / 439.95 ms | 29.73 / 224.69 ms | 28.88 / 215.37 ms |
| CUDA graphs | 17.44 / 124.79 ms | 10.15 / 64.67 ms | 8.45 / 51.39 ms | 61.74 / 559.60 ms | 28.27 / 229.56 ms | 26.85 / 215.35 ms |
| Compile + CUDA graphs | 12.49 / 91.01 ms | 9.97 / 64.07 ms | 8.32 / 50.78 ms | 48.09 / 438.56 ms | 26.69 / 222.04 ms | 25.30 / 213.82 ms |

With compile and CUDA graphs on both, v4 is 1.25–1.42× and v4c 1.50–1.79× faster than FP16 on A100 at batches 4 to 32, and 1.80–2.12× and 1.90–2.18× faster on L4. CUDA graphs speed up compiled FP16 by 1.09× at batch 4 and 1.02× at batch 32 on A100, and do not speed it up on L4. Without CUDA graphs, kernel launches keep the W8A8 blocks at about 30 ms per step on A100 up to batch 16.

### Comparison with TensorRT and torchao

TensorRT 11.5 ran the same CFG step, exported to ONNX in FP16 with static shapes and replayed in a CUDA graph. Its INT8 engine has explicit quantize/dequantize nodes on the 112 projections, with per-channel INT8 weights and one static activation scale per projection, and optionally SmoothQuant. torchao 0.18 applied `Int8DynamicActivationInt8WeightConfig` to the same projections, with compile and CUDA graphs. PSNR comes from the paired 16-image check. vLLM-Omni's list of supported models has no class-conditional DiT. [Framework benchmark](fusion/src/fc1bench/frameworks.py)

| Implementation | A100 batch 4 / 32 | L4 batch 4 / 32 | PSNR vs FP32, A100 / L4 |
| --- | ---: | ---: | ---: |
| Our FP16 (compile + CUDA graphs) | 12.49 / 91.01 ms | 48.09 / 438.56 ms | 51.07 / 50.34 dB |
| TensorRT FP16 | 10.46 / 74.17 ms | 40.48 / 365.29 ms | 46.20 / 35.45 dB |
| torchao W8A8 | 13.14 / 82.09 ms | 38.89 / 425.16 ms | 28.08 / 27.92 dB |
| TensorRT INT8 | 8.26 / 55.63 ms | 26.96 / 268.56 ms | 14.37 / 14.32 dB |
| TensorRT INT8 + SmoothQuant (batch 16 only) | 30.19 ms at batch 16 | 123.17 ms at batch 16 | 26.99 / 26.07 dB |
| v4 | 9.97 / 64.07 ms | 26.69 / 222.04 ms | 32.88 / 32.37 dB |
| v4c | 8.32 / 50.78 ms | 25.30 / 213.82 ms | 28.86 / 28.94 dB |

Against TensorRT FP16, v4c is 1.26–1.46× faster on A100 and 1.60–1.71× on L4, and v4 is 1.05–1.16× and 1.52–1.65× faster.

### Image quality over three seeds

Each seed changes every batch's class labels, initial noise and sampling noise. Seeds 1 and 3 were generated on A100 and seed 2 on L4, with 10,000 images per variant and the ADM evaluator.

| Version | FID seed 1 / 2 / 3 | FID mean ± std | FID minus FP16, same seed | sFID mean ± std | IS mean ± std |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 6.50 / 6.62 / 6.71 | 6.61 ± 0.11 | – | 21.03 ± 0.13 | 239.70 ± 2.01 |
| v4 | 6.25 / 6.44 / 6.47 | 6.39 ± 0.12 | −0.25 / −0.18 / −0.24 | 20.40 ± 0.11 | 244.71 ± 4.04 |
| v4c | 6.75 / 6.87 / 6.89 | 6.84 ± 0.08 | +0.25 / +0.24 / +0.18 | 21.45 ± 0.16 | 235.07 ± 2.21 |

On L4 with 10,000 images (seed 2), FP16, v4 and v4c generate 1.48, 2.83 and 2.99 images per second.

### Memory

Memory was measured with the PyTorch allocator after building each model exactly as the latency benchmark does, counting every storage once. The fused blocks hold one FP16 copy of the adaLN weights. They concatenate the 28 blocks' adaLN weights into one buffer and point each block's layer at its slice. The `a8` option stores that buffer as INT8 with one scale per output channel. Its PSNR is 33.30 dB with v4 and 28.41 dB with v4c. The values are the same on A100 and L4. [Memory report](fusion/src/fc1bench/memory_report.py) · [INT8 adaLN](fusion/src/fc1bench/adaln.py)

| Version | Resident weights | adaLN weights | Step peak, batch 4 / 32 | Resident vs FP16 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 1,310 MiB | 426 MiB | 1,367 / 1,584 MiB | 1.00× |
| v4 | 873 MiB | 426 MiB | 916 / 1,096 MiB | 0.67× |
| v4 with INT8 adaLN | 661 MiB | 214 MiB | 696 / 884 MiB | 0.50× |
| W4A8 | 669 MiB | 426 MiB | 711 / 892 MiB | 0.51× |
| W4A8 with INT8 adaLN | 456 MiB | 214 MiB | 499 / 671 MiB | 0.35× |

### Group-wise W4A8

W4A8 stores each projection weight as 4-bit codes with one scale per 128 or 64 input channels. The activations keep the v4 INT8 quantization. A Triton kernel unpacks the codes in registers and runs INT8 tensor-core products. GPTQ weights come from calibration trajectories with seed 1000. Quality uses 10,000 images with seed 1 on A100, and timing uses batch 32 with compile and CUDA graphs. [W4A8 kernels](fusion/src/fc1bench/w4a8.py) · [GPTQ](fusion/src/fc1bench/gptq.py)

| Version | Projection weights | Resident weights | A100 step | L4 step | FID | sFID | IS | Precision | Recall | PSNR vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 850 MiB | 1,310 MiB | 91.01 ms | 438.56 ms | 6.50 | 21.02 | 241.39 | 0.7843 | 0.6652 | 51.07 dB |
| v4 | 425 MiB | 873 MiB | 64.07 ms | 222.04 ms | 6.25 | 20.31 | 248.96 | 0.7893 | 0.6617 | 32.88 dB |
| W4A8 GPTQ, 128-column groups | 213 MiB | 669 MiB | 107.70 ms | 289.57 ms | 10.37 | 24.30 | 189.13 | 0.7045 | 0.6895 | 22.63 dB |
| W4A8 GPTQ, 64-column groups, INT8 adaLN | 213 MiB | 463 MiB | 116.30 ms | 301.55 ms | 9.28 | 23.22 | 199.38 | 0.7270 | 0.6831 | 23.97 dB |

GPTQ lowered the mean relative output error of the 112 projections from 9.2e-3 with round-to-nearest to 3.0e-3 with 128-column groups and 2.3e-3 with 64-column groups. On the paired check, round-to-nearest W4A8 with 128-column groups reached 20.65 dB on A100.

### Batch 1

One image per step, so the guidance model batch is 2 (512 tokens). The software and timing are the same as above. Image quality was not measured again: the activation scales are per token, so the outputs do not depend on the batch size. W4A8 uses round-to-nearest weights, which run the same kernels as the GPTQ weights. [Tracker, item 7](REVIEW_TRACKER.md#7-batch-1) · [A100 results](fusion/results_review/a100/latency_b1/) · [L4 results](fusion/results_review/l4/latency_b1/)

Step latency at batch 1:

| Setting | A100 FP16 | A100 v4 | A100 v4c | L4 FP16 | L4 v4 | L4 v4c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.07 ms | 28.56 ms | 27.37 ms | 18.52 ms | 28.15 ms | 27.48 ms |
| Compile | 7.51 ms | 29.15 ms | 28.11 ms | 14.18 ms | 28.48 ms | 27.20 ms |
| CUDA graphs | 6.57 ms | 4.21 ms | 3.45 ms | 16.49 ms | 9.23 ms | 8.61 ms |
| Compile + CUDA graphs | 4.56 ms | 4.15 ms | 3.46 ms | 13.52 ms | 9.01 ms | 8.36 ms |

All versions below use compile and CUDA graphs, and the other frameworks use CUDA-graph replay. The 50-step time is the full sampling loop for one image, without the VAE decoder. The step peak is the same on A100 and L4.

| Implementation | A100 step | vs our FP16 | A100 50 steps | L4 step | vs our FP16 | L4 50 steps | Step peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Our FP16 | 4.56 ms | 1.00× | 0.30 s | 13.52 ms | 1.00× | 0.72 s | 1,343 MiB |
| TensorRT FP16 | 4.92 ms | 0.93× | | 12.37 ms | 1.09× | | |
| torchao W8A8 | 4.95 ms | 0.92× | | 11.40 ms | 1.19× | | |
| TensorRT INT8 | 4.68 ms | 0.97× | | 9.14 ms | 1.48× | | |
| v4 | 4.15 ms | 1.10× | 0.28 s | 9.01 ms | 1.50× | 0.50 s | 896 MiB |
| v4c | 3.46 ms | 1.32× | 0.24 s | 8.36 ms | 1.62× | 0.48 s | 898 MiB |
| v4 with INT8 adaLN | 3.97 ms | 1.15× | 0.27 s | 8.27 ms | 1.64× | 0.46 s | 684 MiB |
| v4c with INT8 adaLN | 3.22 ms | 1.42× | 0.23 s | 7.52 ms | 1.80× | 0.44 s | 686 MiB |
| W4A8, 128-column groups | 5.89 ms | 0.77× | 0.37 s | 10.92 ms | 1.24× | 0.60 s | 691 MiB |
| W4A8 with INT8 adaLN | 5.72 ms | 0.80× | 0.36 s | 10.13 ms | 1.34× | 0.56 s | 479 MiB |

With compile and CUDA graphs on both, v4c is 1.32× faster than FP16 on A100 and 1.62× on L4, against 1.79× and 2.05× at batch 32. INT8 adaLN weights help more at batch 1, where reading them is a larger share of the step: v4c with INT8 adaLN is the fastest version on both GPUs, 1.53× faster than TensorRT FP16 on A100 and 1.64× on L4. Without CUDA graphs, v4 and v4c take 27–29 ms per step on both GPUs, eager or compiled. This is the time the CPU needs to launch the fused blocks' kernels from Python.

### Run the reviewer experiments

After step 1 of [Run our approach](#run-our-approach), run the following from `fusion/` on each runtime. The setup script also downloads the ImageNet reference batch and installs the evaluator environment in the background. Each stage of the driver can be resumed, and it packs its results into `/content/review/pkg/`. TensorRT, ONNX and torchao install into a separate environment at `/content/fw-env`. [Driver](fusion/scripts/review_experiments.sh) · [W4A8 64-column runs](fusion/scripts/review_extra.sh) · [Table builder](fusion/scripts/review_tables.py)

```bash
bash scripts/colab_setup.sh
bash scripts/review_experiments.sh a100 env tests gptq paired latency memory frameworks \
  gen:3:10000:fp16,int8_v4,int8_v4c quality:3:fp16:fp16,int8_v4,int8_v4c \
  gen:1:10000:w4_gptq quality:1:w4_gptq:w4_gptq
bash scripts/review_extra.sh a100 yes
bash scripts/review_experiments.sh a100 env latency_b1 memory_b1 frameworks_b1
```

With the stage results copied to `fusion/results_review/<gpu>/`, `python3 fusion/scripts/review_tables.py` writes the full tables.

## Run our approach

Use a **Bash terminal on a Google Colab A100 or L4 runtime**. To reproduce the comparison across GPUs, run these steps independently on each runtime. The commands below share variables, so use the same shell for each step.

### 1. Install dependencies and download the model

Start from a fresh GPU runtime with CUDA-enabled PyTorch, torchvision, and Triton. The requirements file keeps the Colab-provided versions of those three packages. Setup downloads the pretrained DiT-XL/2 checkpoint and checks out the pinned DiT and ADM sources.

```bash
cd /content
git clone https://github.com/ashdane/team12-ptq4dit.git
cd team12-ptq4dit/fusion
python3 -m pip install -r requirements-colab.txt
nvidia-smi --query-gpu=name,memory.total --format=csv

export PYTHONPATH="$PWD/src"
assets=/content/dit_pretrained_eval/assets
checkpoint="$assets/pretrained_models/DiT-XL-2-256x256.pt"
our_approach=sdpa_graph_pure16_compile_tuned_fused
python3 scripts/setup_pretrained.py --assets "$assets" --image-size 256 --skip-reference
```

### 2. Benchmark our approach against compiled FP16

This command runs batch 32 and tunes the integer projections on the current GPU. The final token in `$our_approach` selects our hand-written DiT block. The benchmark stores the resulting tile settings in `tuning_bank.json`, which the image generator can reuse on this GPU.

```bash
bench=/content/dit_bench_b32
python3 -m fc1bench.latency_bench \
  --dit-repo "$assets/DiT" --checkpoint "$checkpoint" --output "$bench" \
  --modes fp16 int8 --batches 32 --warmup 10 --repeats 50 \
  --scaffolds "$our_approach"
cat "$bench/summary.csv"
```

Read `median_ms` for time per step and `speedup_vs_best_fp16` for the W8A8 speedup. To reproduce the full published sweep, including kernel tests, all four batch sizes, the paired image check, and Nsight Systems profiling, use the driver below on a runtime with `nsys` installed. It writes the latency table to `/content/opt2/sweep5/summary.csv`, the paired check to `/content/opt2/accuracy_fused.json`, and profiles to `/content/opt2/nsys/`. [Benchmark driver](fusion/scripts/final_opt.sh)

```bash
gpu=a100  # use l4 on an L4 runtime
bash scripts/final_opt.sh "$PWD/results/$gpu/csb_scales.pt"
```

### 3. Generate a batch of images

After the batch-32 benchmark, run the pretrained model with its tuning bank. The sampler uses 50 DDPM steps, guidance scale 1.5, and a pinned VAE decoder. The generator saves the first four images as `preview_0.png` through `preview_3.png` and the complete batch in `samples.npz`.

```bash
sample_args=(
  --dit-repo "$assets/DiT" --checkpoint "$checkpoint"
  --image-size 256 --batch-size 32 --steps 50 --cfg 1.5 --seed 1
  --vae-revision f04b2c4b98319346dad8c65879f680b1997b204a
)
python3 -m fc1bench.generate "${sample_args[@]}" \
  --output /content/dit_preview --num-samples 32 --mode int8 \
  --scaffold "$our_approach" --bank "$bench/tuning_bank.json"
ls /content/dit_preview/int8/preview_*.png
```

### 4. Evaluate image quality with 10,000 images per mode

Use a separate output directory per GPU. For a long Colab run, set `quality` to a directory on mounted persistent storage so the image batches and metrics survive VM termination. Generation saves batches incrementally and can resume from the same directory with the same arguments, source, and GPU environment.

```bash
quality=/content/dit_quality_10k  # change to your persistent run directory
common=("${sample_args[@]}" --output "$quality" --num-samples 10000)
python3 -m fc1bench.generate "${common[@]}" --mode int8 \
  --scaffold "$our_approach" --bank "$bench/tuning_bank.json"
python3 -m fc1bench.generate "${common[@]}" --mode fp16 --scaffold sdpa_graph_pure16_compile
python3 -m fc1bench.generate "${common[@]}" --mode fp32 --scaffold sdpa_graph_compile --tf32
```

These commands use the same labels, initial noise, and sampling seeds for each mode. The FP32 generation baseline enables TF32 matrix multiplication. Once all three archives are complete, download the ImageNet reference and run OpenAI’s ADM evaluator in a separate Python 3.11 environment.

```bash
python3 scripts/setup_pretrained.py --assets "$assets" --image-size 256
uv venv --python 3.11 /content/dit-adm-env
adm_python=/content/dit-adm-env/bin/python
uv pip install --python "$adm_python" -r ../baseline/requirements-adm.txt
"$adm_python" -m fc1bench.image_quality \
  --output "$quality" --adm-repo "$assets/guided-diffusion" \
  --reference "$assets/references/VIRTUAL_imagenet256_labeled.npz" \
  --modes fp32 fp16 int8
cat "$quality/quality/comparison.csv"
```

The CSV and JSON reports contain FID, spatial FID, Inception Score, precision, and recall for each mode. They also record sampling throughput and peak allocated GPU memory. The JSON identifies the evaluator revision and reference archive checksum. [Image generator](fusion/src/fc1bench/generate.py) · [Metric calculation](fusion/src/fc1bench/image_quality.py)

## Repository layout

| Directory | Contents |
| --- | --- |
| [fusion/](fusion/) | Our approach, GPU kernels, tests, benchmark driver, tuning banks, and measured A100 and L4 results |
| [fusion/results_review/](fusion/results_review/) | Results of the reviewer experiments on A100 and L4, and the [tables built from them](fusion/results_review/tables.md). [Tracker](REVIEW_TRACKER.md) |
| [baseline/](baseline/README.md) | Earlier W8A8 and W4A8 implementations, calibration experiments, quality comparisons, and profiling |
| [external/PTQ4DiT-main/](external/PTQ4DiT-main/README.md) | The paper authors’ calibration and inference code |
| [PROJECT_REPORT.md](PROJECT_REPORT.md) | Project report: approach, results, and comparison with related work ([PDF](PROJECT_REPORT.pdf)) |
| [slides.tex](slides.tex) | Final evaluation slides ([PDF](slides.pdf)), with their figures in [figures/](figures/) |
