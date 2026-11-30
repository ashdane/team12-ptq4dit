# Pretrained DiT image-quality comparison

256px; 50 steps; CFG 1.5; 10000 images/mode.
Paper sample count met or exceeded; method/precision/protocol differences still apply.

| Measured mode | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|
| w4g64_gptq_a8 | 9.2767 | 23.2235 | 199.3817 | 0.7270 | 0.6831 |

Published PTQ4DiT reference (different quantization method; not measured here):

| Published method | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ |
|---|---:|---:|---:|---:|
| FP32 | 6.02 | 21.77 | 246.24 | 0.7812 |
| PTQ4DiT W8A8 | 5.45 | 19.50 | 250.68 | 0.7882 |
| PTQ4DiT W4A8 | 9.17 | 24.29 | 179.95 | 0.7052 |

Source: https://arxiv.org/html/2405.16005v2

Quantized modes replace attention/MLP projections according to scope; other operations remain floating point.
Precision is generative precision. Recall is an additional ADM output, not one of the four paper headline metrics.
Deltas in CSV/JSON are measured minus w4g64_gptq_a8. Lower FID/sFID and higher IS/Precision are better.
Throughput is warmed sampling only; VAE decoding and disk I/O are excluded. Do not infer a statistically stable speedup from one run.
