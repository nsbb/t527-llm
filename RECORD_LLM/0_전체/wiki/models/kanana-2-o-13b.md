# Kanana-2-o-1.3B on T527

**Status**: runs on the board by itself (C runner). 220 Leel utterances verified. Current best is the all-MLP int16 build.
**Last updated**: 2026-12-14
**Related**: [[qwen35-08b]], [[../issues/llm-outlier-saturation]], `M5_kanana/README.md` §7, `M5_kanana/report.html` §6

## Model
- 32 layers, hidden 1280, FFN 5760 SwiGLU, GQA 32/8, head_dim 128, vocab 128,263 (tied), q/k RMSNorm. Full-attention layers use YaRN.
- Split per layer: ATT NB + MLP NB (64 in total). Residual, RMSNorm and lm_head run in fp32 on the ARM host.

## Board results (system prompt v2, Leel 220 utterances)
| config | identical to FP32 | tag agree | TF top-1 | NPU/tok | NB total |
|---|---|---|---|---|---|
| uint8 + int16 on layers 9/12/31 (calib 20) | 45 | 169 | 86.9% | ~370ms | 0.88GB |
| uint8 + int16 fallback on clip | 43 | 170 | 86.3% | 464ms | 1.80GB |
| **all 32 MLPs int16 (calib2, 288 samples)** | **90** | **183** | **92.5%** | 772ms | 1.49GB |

## Key findings
- **Massive activation**: tokens such as ' 수', `<|im_start|>`, digits and spaces drive MLP outputs to ±600 (layers 12, 13, 29, 30). uint8 clips them (566 → 18). int16 calib2 gives cos 1.0000 on every layer.
- `acuity.sh` uses `--iterations 20` by default, so only 20 calib samples are used. ITER must match the sample count.
- Re-quantizing uint8 with the outlier samples in the calib set makes it worse (63%), because the scale blows up.
- A clip-triggered int16 fallback did not help: the old uint8 MLPs were also inaccurate on ordinary tokens.
- **The board's NB memory limit is about 1.8GB per process.** Loading fails with a segfault at 1.82GB.
- Measure with teacher forcing (runner `KTF=1`, `tf_tool.py`) rather than exact match of free generation.
