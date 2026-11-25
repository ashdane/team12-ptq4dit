# PTQ4DiT on INT8 kernels

This experiment runs PTQ4DiT's W8A8 method for DiT-XL/2 at 256×256 with 50 sampling steps, executed with the INT8 kernels of the v4 pipeline. The calibration comes from the official code in [`external/PTQ4DiT-main`](../external/PTQ4DiT-main): calibration data, Channel-wise Salience Balancing (CSB), Spearman-guided Salience Calibration (SSC), quantizer initialization, AdaRound block reconstruction, and checkpoint loading. The result is exported as integer weights and quantizer parameters. A separate model runs the same quantized network with INT8 GEMMs and fused Triton kernels.

## Calibration

[`ptq4dit_official.py`](src/fc1bench/ptq4dit_official.py) imports the official modules and calls them in the order of the official scripts.

- **Calibration data.** This follows `get_calibration_set.py` for classes 0 to 15. The official script draws its samples class by class from one seeded CUDA random stream. These tensors are therefore identical to the first 64 rows per timestep of the official 1000-class file. Those rows are the only ones `quant_sample.py` reads, with `cali_n` set to 64.
- **Calibration and reconstruction.** These run through the official `quant_sample.py --ptq --recon` with the README's W8A8 arguments:

  | Argument | Value |
  | --- | --- |
  | `weight_bit` | 8 |
  | `act_bit` | 8 |
  | `cali_st` | 25 |
  | `cali_n` | 64 |
  | `cali_batch_size` | 32 |
  | `sm_abit` | 8 |
  | `cfg-scale` | 1.5 |
  | `seed` | 1 |

- **Loading the checkpoint.** `build_qnn` repeats the official sequence:
  1. Build the `QuantModel` with the official quantizer settings.
  2. Run the CSB + SSC initialization forward on the 100-row batch, with 25 timesteps and 4 rows each.
  3. Load the result through `resume_cali_model`.
- **Export.** For each quantized layer, `export` writes:
  - the integer weight codes, from AdaRound's hard rounding;
  - the per-channel weight step and zero point;
  - the activation step and zero point;
  - the bias.

  For each block, it also writes the CSB vectors and the Q, K, V and softmax-probability quantizers. The exported weight codes are checked to reproduce the official quantizer's output bit for bit.

## Inference

[`ptq4dit_fast.py`](src/fc1bench/ptq4dit_fast.py) quantizes the same operations as the official `QuantModel`. That covers every Linear and Conv layer, plus the Q, K, V and softmax probabilities in attention. It uses the official quantization grid: `code = clamp(round(x / delta) + zp, 0, 255)`, with IEEE division and round-half-to-even.

| Official operation | Kernel |
| --- | --- |
| `modulate(norm1(x))`, then `x / scale_qkv`, then the qkv act quantizer | `_ptq_ln_quant`, a fused Triton kernel that writes the codes and their row sums |
| qkv Linear, `q * head_dim**-0.5`, then the q, k and v quantizers | CUTLASS INT8 GEMM (`KernelA`, `EPIA 0`). The epilogue writes the q, k and v codes. |
| `q @ k^T`, softmax, the softmax quantizer, `P @ v`, `x / scale_proj`, then the proj act quantizer | `_ptq_attn` (Triton). The FP16 tensor-core products are exact because the operands are integer-valued. |
| proj Linear and the gated residual | CUTLASS INT8 GEMM (`KernelA`, `EPIA 1`), with an FP32 residual stream |
| `modulate(norm2(x))`, then `x / scale_fc1`, then the fc1 act quantizer | `_ptq_ln_quant` |
| fc1 Linear, GELU(tanh), then the fc2 act quantizer | `_gemm_asym_gelu`. It uses the main loop of `fused_gemm._gemm_v3`, with row sums from INT32 atomics. |
| fc2 Linear and the gated residual | CUTLASS INT8 GEMM (`KernelA`, `EPIA 1`) |
| patch embedding, timestep MLP, 29 adaLN layers, final linear | INT8 `torch._int_mm` |

The weights and activations are stored as `code - 128` in INT8. With `a = 128 - zp_x` and `b[n] = 128 - zp_w[n]`, the GEMM epilogues form the exact integer product of the zero-point-corrected operands:

```
Z[m, n] = acc[m, n] + rx[m] * b[n] + d[n]          (INT32)
y[m, n] = (delta_x * delta_w[n]) * Z[m, n] + bias[n]
```

Here `rx[m]` is the row sum written by the producer kernel, and `d[n] = a * sum_k (w_q - zp_w)` is precomputed. The residual stream, adaLN outputs, LayerNorm, softmax and GELU are in FP32, as in the official model. An FP16 residual stream is available with `resid=torch.float16`.

## Verification

`python -m fc1bench.ptq4dit_verify verify` builds the official model and the fast model from the same checkpoint and compares them at five levels, all against the official model run with FP32 matmuls (TF32 off).

| Level | What is compared |
| --- | --- |
| Operations | Each quantized operation in blocks 0, 13 and 27, and each small layer, is fed the official inputs captured with hooks. Activation codes are compared with the official quantizer's codes, and GEMM and residual outputs with the official outputs and float64 references. |
| Blocks and model | Full blocks and one full CFG forward |
| Sampling | 50-step sampling of 8 images with matched noise, comparing latent error and PSNR after decoding with `sd-vae-ft-mse` |
| Kernels | The CUDA kernels launched by one forward, grouped by kind. The expected count of each kernel is checked, and no floating-point GEMM may appear. |
| Latency | CUDA-graphed CFG step time at batches 4, 8, 16 and 32 |

At the block, model and sampling levels, the yardstick is the official model's own difference between its released TF32 setting and FP32 matmuls.

[`tests/test_ptq4dit_kernels.py`](tests/test_ptq4dit_kernels.py) checks each kernel against float64 references of the official formulas on synthetic quantizer parameters.

## Running

On a Colab GPU runtime with the assets from `scripts/setup_pretrained.py` and a CUTLASS checkout:

```bash
bash scripts/ptq4dit_exact.sh <gpu-tag> [cali_iters]
```

The script runs the following stages in order:
1. the kernel tests;
2. calibration data generation;
3. the official calibration and reconstruction, with `cali_iters` per block (default 20000);
4. the verification;
5. FP16, v4 and v4c latency on the same GPU.

Results go to `/content/ptq4dit`.
