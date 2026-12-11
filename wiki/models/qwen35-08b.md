# Qwen3.5-0.8B on T527

**Status**: block-level device verified (uint8 hybrid). 24-layer chain NOT yet tested.
**Last updated**: 2026-12-11
**Related**: [[qwen25-05b]], [[smollm2-135m]], [[../issues/host-vs-device-drift]], `M4_qwen35/README.md`

## Model card
- HF `Qwen/Qwen3.5-0.8B` (`qwen3_5`, transformers ≥5.x), 24 layers = **18 Gated DeltaNet (linear attn) + 6 gated full attn** (full at 3,7,11,15,19,23)
- hidden 1024, FFN 3584 SwiGLU, vocab 248,320 tied, MTP layers (unused)
- full attn: GQA 8/2, head_dim 256, q_proj→[q|gate], q/k RMSNorm(1+w), partial RoPE 64/256 θ=1e7, out × sigmoid(gate)
- linear attn: 16 heads × 128, depthwise causal conv k=4 + silu, q/k L2norm, g=-exp(A_log)·softplus(a+dt_bias), β=sigmoid(b), delta rule state S[16,128,128], gated RMSNorm(w) × silu(z)
- 2B is the same 24-layer layout but twice as wide (≈1.4GB NB, impractical)

## FP32 Korean (CPU, thinking off)
The output reads fluently, but has factual hallucinations and greedy repetition. Wallpad commands get a chatbot refusal or advice instead of an action. It needs fine-tuning before wallpad use.

## Device results (block = 1 NB, state/KV external) — Δcos = cos(y−x)
| block | method | Δcos | NPU ms |
|---|---|---|---|
| linear L0 | full NB uint8 | **0.54 ✗** | 6.2 |
| linear L0 | full NB int16 | 0.999 | 28.9 |
| linear L0/L20 | **hybrid: proj u8 NPU + state fp32 host + out/MLP u8 NPU** | **0.987 / 0.988** | 3.8–4.0 |
| full L3/L23 | uint8 | 0.971 / 0.991 | 3.5–3.9 |
| full L3 | int16 | 1.0000 | 16.2 |

## Key findings
- **The DeltaNet state must not be uint8.** S has a median |v| of ~1e-3 against a range of ±4.5. A per-tensor fake-quant of S_new alone drops y cos to 0.73.
- Acuity 6.12 `--hybrid` with per-layer int16 crashes (`hybrid_insert_converter_layer.py:118 NoneType`). Graph splitting is the workaround.
- New ops all import correctly on 6.12: Softplus becomes softrelu; Exp, Sqrt and Reciprocal work; depthwise conv1d is expressed as Mul+Add; ReduceMean axes=-1 is fine.
- Estimated NPU time per token: ~92ms for 24 layers with the uint8 hybrid. This excludes the host lm_head (2.5억 MAC) and the host state compute. Not measured.

## Open
- 24-layer chain drift + token quality (main risk: per-block Δcos 0.97–0.99 compounds over 24 blocks)
- lm_head cost on ARM
