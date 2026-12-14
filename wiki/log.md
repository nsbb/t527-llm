# Log

Append-only chronological record. Every substantive change/finding gets a line.

Format: `YYYY-MM-DD HH:MM — <what happened> [commit-hash]`

---

## 2026-07-15

- 10:03 — Project started, empty t527-llm folder
- 10:48–11:00 — 4 parallel research reports (Allwinner, Verisilicon, community, reference NPUs) [d35378f]
- 14:56 — Korean LLM quantization research [db24f9c]
- 17:08 — PLAN.md 4-stage validation ladder [f3bed7a]
- 18:57 — M0 dummy ONNX + pegasus import batch runner [091282e]
- 19:10 — M0 workaround compositions verified (Cos via Sin, LayerNorm decomposed, GELU via Erf) — 33/33 ops covered [4322698]
- 19:16 — Cloned petayyyy/a733_npu_driver, downloaded SmolLM2-135M-Instruct
- 19:18 — Static ONNX generated (514MB) — RoPE precomputed to constants
- 19:20 — pegasus import success (v1) [0a34cbc]

## 2026-07-16

- 00:24–00:26 — quantize errors triaged: perchannel int16 unsupported, slice_last_hidden bug, type NPY issue, category image default
- 09:28 — patch_onnx_last_slice.py written [70cf811]
- 09:31 — re-import v2 with patched ONNX (2454-layer Acuity IR)
- 09:38 — uint8 asymmetric_affine quantize success [1c3e69a]
- 09:40 — NBG export for T527 PID0X10000016 (124MB) [7d05aee]
- 10:14 — Device connection verified, vpm_run_aarch64 present, /vendor/lib64 drivers
- 10:15 — First NPU forward pass — 93ms = 10.9 tok/s pure NPU
- 10:20–10:38 — FP32 golden collected, quantized output all-mismatch, layer permutation attempts fail
- 11:04 — Layer-by-layer divergence: Gather cos=1.0, first RMSNorm cos=0.875, lm_head cos=-0.38
- 11:11 — **ROOT CAUSE FOUND**: Acuity 6.12 promotes 3D→4D but doesn't renumber `axes` attribute → RMSNorm's `axes=[2]` reduces seq_len(32) instead of hidden(576). Numeric proof: acuity_mean == sq.mean(axis=1) exactly.
- 11:14 — patch_reducemean_axes.py: 61 nodes `axes=[2]` → `axes=[-1]` [f86a5c4]
- 11:16 — Acuity FP32 vs ORT FP32: **32/32 match, cos=1.0000** ★
- 11:19 — v3 uint8 NB → device: 92ms/forward but quantize collapses to 0/32
- 11:24 — int16 dfp saturates 28% at ±32767
- 12:15 — FP32 NB export success (626MB), 7.28s/forward on T527, real language tokens: "The capital of France is" → " as", " of", "."  ★ [6de9350]
- 12:30 — PROGRESS.md updated [b2a5684]
- 15:39 — 10-sample diverse calibration → cos 0.11 → **0.93** [b5a16f1]
- 16:35 — Multi-token decode: greedy collapses, top-k rare tokens [9b013b9]

## 2026-07-20

- 09:00–09:30 — Fetched Qwen2.5-0.5B-Instruct via HF direct curl (HuggingFace 504 mirror workaround, then 943MB direct)
- 09:35 — Qwen static ONNX 1.9GB, 24-layer Llama-family, GQA 14/2, vocab 151936
- 09:40 — Patches applied (49 ReduceMean + last-slice)
- 09:47 — Acuity import Qwen (2.4GB IR, 1523 nodes)
- 10:00 — 35 multilingual calibration prompts (EN + KR + CN + code)
- 10:04 — uint8 quantize 10-sample calib
- 10:05 — Qwen uint8 NBG (393MB), device 198ms/forward = 5 tok/s
- 10:10 — Korean tokens push through NPU pipeline successfully
- 10:12 — Qwen uint8 still collapses at +15.359 (all top-5 tied at max int8 dequant)
- 10:15 — Qwen FP32 export FAILS (fatal 64768 — model too big for FP32 NB)
- 10:17 — Qwen int16 dfp NB (891MB), 290ms/forward, 18% saturation
- 10:25 — SmoothQuant Python impl started
- 10:40 — smoothquant_onnx.py: 167 MatMul rewrites via ORT abs-max collection + Mul(1/s) insertion
- 10:44 — SmoothQuant IR imported (α=0.5)
- 10:49 — SmoothQuant+uint8 host: cos 0.51 (baseline 0.11)
- 10:55 — SmoothQuant+uint8 NB device: still tied at +15.359
- 11:02 — SmoothQuant α=0.8: cos 0.43, top5 overlap 0.78/5 (worse than α=0.5)
- 11:09 — **SmoothQuant α=0.5 + int16 host: match 25/32, top5 overlap 3.53/5** ★★
- 11:13 — SmoothQuant+int16 NBG export (887MB)
- 11:16 — Device runs it → 18% still saturating, still 0/32 argmax match
- 11:20 — Host vs device numerical drift confirmed (calibrated ±27.4 → device values exceed ±32)
- 11:25 — Attempt: reduce output fl 10→8 (range ×4) via patch_quantize_headroom.py
- 11:28 — hr NB tested on device: sat still 7.8%, 0/32 match [9726808]
- 11:32 — CHANGELOG.md added, retroactive from v0.0.1 to v0.5.0 [2a4e27c]
- 11:45 — Karpathy LLM Wiki pattern adopted for this repo
- 11:55 — wiki/ directory + schema.md + index.md + log.md scaffolding

---
- 12:28 — SmoothQuant α=0.5 + qbfloat16 quantize (Qwen)
- 12:29 — **★★ HOST BREAKTHROUGH**: match 30/32, top5 3.69/5, cos_last 0.9965 (FP32-equivalent)
- 12:35 — NBG export FAILS `Fatal model generation error: 64768` (also bfloat16 and float32 all fail — Qwen too big)
- 12:38 — SmolLM2 FP32 NB was 626MB — Qwen would be ~4GB, likely exceeds NBG compiler ceiling
- 12:42 — Result page wiki/results/qwen-sq-qbf16-host.md
- 12:50 — Attempt SmolLM2 SmoothQuant + qbfloat16: quantize OK, NBG export FAILS 64768 (same as Qwen)
- 12:54 — SmolLM2 SmoothQuant + uint8: host cos 0.93, argmax 0/32 (uint8 tie-break)
- 12:58 — Device test: argmax always token 1 (BOS tie-break), but top-5 now prompt-sensitive with real English tokens (Fred, cig, Ober) — SmoothQuant improved over baseline garbage
- 13:00 — Result page wiki/results/smollm2-sq-uint8-device.md [504aeb5+]
- 13:07 — Hardware precision table added to wiki/hardware/t527-vip9000.md
- 13:10 — Strategy pivot: any coherent-generation solution MUST fit within uint8/int16 fixed-point. qbf16 host wins are informational only.
- 13:15 — SmolLM2 SmoothQuant + int16 quantize + export success (267 MB NBG)
- 13:16 — Device test with -b 0: 19% saturation, argmax varies per prompt
- 13:17 — **★ First-token semantic success**: 'def hello' → argmax token 24 = `(`  (correct Python next-token)
- 13:18 — Multi-token greedy: first token often correct, then degrades (`def hello(5)/�?2/9:`) — saturation feedback loop
- 13:22 — Result page wiki/results/smollm2-sq-int16-device.md
- 14:28 — W=16 NBG export 264MB success
- 14:35 — Device test: saturation reduced 19% → 11% (W=16 halves activation memory) but top-5 still tied at int16 max (fl=9 → ±64.0)
- 14:36 — argmax varies per prompt with W=16, but semantically weak (small model + still-saturating output)
- 14:45 — W=32 wide-fl patch: output fl 9→6, outlier layers fl-=1 for max_value>20
- 14:46 — Wide-fl NBG export 267MB
- 14:47 — Device test: **saturation 19% → 4.7%** (fl=8 gives range ±128) but top-5 still all tied at ±128.0
- 14:50 — Confirmed: device NPU int16 output values 2x+ FP32 range even with wide fl → true numerical drift limit
- 15:15 — patch_output_hidden.py implemented — extract final_rms_out, save token_embed.npy
- 15:16 — SmolLM2 SmoothQuant + int16 hidden NBG: 222MB, sat=0.05% (great!) but hidden cos vs ORT = -0.17 (device std 14.4 vs ORT 1.68 = 8x amplified)
- 15:20 — Discovered int16 dfp accumulator has systematic BIAS not absorbed
- 15:25 — SmolLM2 SmoothQuant + uint8 hidden NBG: 104MB, hidden cos = 0.45 (much better!)
- 15:26 — **★★ uint8's zero_point ABSORBS the accumulator bias** — real English tokens in top-5 now
- 15:30 — Multi-token generation: 1.68 tok/s end-to-end, prompts produce varied token streams with common English chars
- 15:32 — wiki/techniques/cpu-lm-head.md created — comprehensive analysis
- 15:42 — Qwen hidden NBG 349MB export
- 15:43 — Device test: hidden cos 0.006~0.46 varies by prompt. English works better than Korean.
- 15:45 — Root cause: SmoothQuant absorbed scale into final RMSNorm gamma → hidden max=214 → uint8 step 1.56 (8x coarser than SmolLM2's 0.20)
- 15:47 — Larger model = more accumulator drift compounds with coarser quantization scale
- 15:50 — Wiki: wiki/results/qwen-hidden-device.md
- 16:12 — But Acuity export re-uses original scale from .data — my .quantize edit ignored
- 16:15 — --hybrid re-quantize also re-calibrates from data → same scale (1.56)
- 16:18 — Inserted ONNX Clip[-50, 50] node before final_rms_out → forced max_value=50 at calibration → scale=0.39 (4x finer)
- 16:30 — Device test with clipped NBG: cos WORSE (0.31→0.16 for France). Clip loses information tail. Trade-off resolution vs clip error, clip loses.
- 16:40 — Qwen final_rms_gamma abs_mean=7.14, max=16.75 → 그대로 곱해지면 hidden 확대
- 16:41 — gamma scaling trick: gamma/=8, host에서 x8 → hidden max 214→27 (8배 축소)
- 16:52 — Device 실측: hidden std 이제 ORT와 근접 (1.20 vs 1.34) 하지만 cos 동일 (0.31 for France)
- 16:55 — 결론: numerical drift는 스케일 문제가 아니라 NPU int8 산술 자체의 시스템적 오차. 스케일 조정으로 해결 불가.
- 10:14 — SmolLM2 hidden c100 NBG (104MB) export
- 10:15 — Device test: cos improved 0.45 → **0.65 max, avg 0.5** across prompts. Actual semantic top-5:
- 10:18 — Multi-token gen: still degenerates to repetitive `1` due to feedback loop
- 10:20 — Cos ~0.5 needed for single-token; need > 0.9 (FP32-level) for multi-token coherence
- 12:18 — SmolLM2-360M download complete (691 MB safetensors)
- 12:19 — 360M static ONNX 1.4GB (32 layers, hidden 960, GQA 15/5)
- 12:22 — Apply patches + SmoothQuant α=0.5 + patch_output_hidden
- 12:38 — 360M hidden uint8 NBG export 252MB
- 12:39 — Device test: **cos 0.05~0.38 (135M was 0.33~0.65) — MUCH WORSE**
- 12:40 — Top-5 tokens identical across different prompts (35894, 15752, 33741...) — quantization drift dominates signal
- 12:42 — CONFIRMED: 135M is sweet spot for T527 int8, 360M's 32-layer compound drift makes it garbage
- Only append. Never edit past entries.
- Every entry ties to a specific commit if code was pushed
- Findings marked with ★ = notable, ★★ = breakthrough- 13:05 — Realization: T527 VIP9000-NanoSI-Plus has NO FP HW. bf16/qbf16 export failures aren't bugs — Acuity NBG compiler correctly refuses to emit code for absent HW. SmolLM2 FP32 NB "works" only via CPU fallback SW-emul (80x slower). Only uint8/int16 are viable for production.- 14:15 — W=16 SmolLM2 SmoothQuant + int16 quantize (10 English calib)- 14:41 — W=8 SmolLM2 NBG export (264 MB), device sat=38% (higher than W=32 because Acuity auto-picked fl=10 range ±32)- 15:05 — CPU-side lm_head approach: cut lm_head off NPU graph, output final_rms_out hidden state, run final MatMul on host- 15:38 — Qwen SmoothQuant + hidden output uint8 quantize (24-layer, 143MB IR)- 16:10 — patch_hidden_scale.py written (force max/min for output tensor via quantize edit)- 16:38 — SmoothQuant α=0.3 (덜 aggressive) 시도 → hidden max 여전히 214 (RMSNorm gamma 자체가 큼)
- 09:37 — Started SmolLM2-360M download (720MB, slow ~5MB/min via HF direct)
- 09:48 — 100-sample calibration (10 English domain buckets × 10 prompts each) for SmolLM2 hidden uint8
- 10:00 — c100 NB multi-token greedy: still repetitive '1' spam despite cos 0.65 host
- 10:01 — **Root cause diagnosis**: per-channel bias in device hidden state (ch 507 = -15.1 offset)
- 10:02 — 20-prompt bias estimation: |max|=6.7, |mean|=0.52 per channel
- 10:03 — **Bias correction test**: 'def hello' cos 0.33 → 0.57, top-5 = `\n`, `(`, ` `, `and`, `the` (semantic Python!)
- 10:05 — 'The capital of France is Paris.' cos 0.45 → 0.55, next tok `,` (period → comma OK)
- 10:07 — Multi-token bias-corrected still weak — window shift moves distribution away from calib
- 10:10 — Wiki + commit
- 12:53 — Content-bias best: cos 0.33→0.58 def hello, 0.45→0.59 France
- 12:54 — Multi-token debug: cos 0.5 not enough for stable argmax, drifts by step 2
- 12:56 — **Qwen bias correction with 20 KR+EN prompts: cos 0.06→0.88 for '한국의 수도는' ★★**
- 12:57 — Qwen '안녕하세요, 저는' cos 0.03→0.82, '봄이 오면 벚꽃이' cos 0.04→0.85
- 12:58 — English prompts hurt by Korean-heavy calib bias (expected)
- 13:00 — wiki/techniques/bias-correction.md created + push
- 13:04 — Multi-token top-k=10 temp=1.0: variety but still not English-coherent
- 13:05 — **M2 conclusion**: Bias correction is a real first-token win but multi-token requires online adaptation (M3 target)
- 13:15 — Repetition penalty for both SmolLM2 & Qwen: some variety but still not coherent multi-token
- 13:22 — First-token benchmark 12 prompts (SmolLM2 135M):
- 13:24 — SmolLM2-135M FP32 itself is weak on padded-end prompts (predicts '\n' for most)
- 13:25 — Bias correction moves needle but 135M model too small for meaningful benchmark
- 13:40 — Tested perchannel_symmetric_affine + int16 with 6.21 → STILL rejected (int8/int4 only)
- 13:42 — Petayyyy must use even newer Acuity to support pcint16 combo
- 13:45 — Trying dynamic_fixed_point int16 with 6.21 on full SmolLM2 SQ ONNX (with lm_head) for comparison
- 11:19 — Hybrid pipeline works: 6.21 quantize table + 6.12 export = 267MB NBG success
- 11:22 — Device test: 20% saturation, top-5 tied at ±64 (int16 max at fl=9) — SAME as 6.12 result
- 11:25 — Confirmed: newer Acuity 6.21 doesn't fix on-device numerical drift. Bug is in NPU int16 arithmetic itself, not compiler.
- 11:28 — petayyyy's 21 tok/s coherent must use `perchannel_symmetric_affine int16` which requires yet newer Acuity (both 6.12 and 6.21.16 reject it)
- 15:21 — 6.21 scale 0.289 vs 6.12 scale 0.322 (11% finer). Marginal.
- 15:22 — Device USB disconnected mid-test; heartbeat detected "seen: 1" (header only)
- 2026-07-31 15:42 — Device reconnected after 2h30m disconnect (USB re-plug)
- 15:43 — 6.12 vs 6.21 uint8 hidden benchmark 8 prompts (SmolLM2)
- 15:44 — avg cos 0.475 (6.12) vs 0.479 (6.21) — essentially identical
- 15:45 — per-prompt variance HUGE (±0.5): 6.21 much better on print('hello +0.52, class MyClass +0.41; much worse on def hello -0.14, import numpy -0.49
- 15:46 — Conclusion: Acuity 6.21 upgrade doesn't fix drift. NPU int8 systematic bias remains dominant limit.
- 09:06 — 360M bias (50 prompts): content |max|=21.8
- 09:07 — 360M bench (12 English prompts): 0/12 top-1 raw, 0/12 top-1 with bias, cos 0.16→0.30
- 09:10 — 360M bias (100 prompts): content |max|=23.7, still 0/8 top-1
- 09:11 — 32-layer 360M drift too severe for bias correction to break through
- 09:12 — Try AFFINE (per-channel gain + bias) on 135M with 100 calib prompts
- 09:14 — **★ Affine correction: cos jumps 0.33→0.92 for 'def hello():'** — 2/6 top-1 match ★
- 09:16 — Multi-token still fails — device drift compounds per step with window shift
- 09:17 — Long-prompt bench: cos 0.83 for content-heavy input but argmax still '\n' (some channels dominate lm_head)
- 09:20 — Commit affine correction + benchmark harness
- 10:34 — W=64 static ONNX + patches + SmoothQuant + hidden output (all pipeline reused)
- 10:45 — W=64 NBG export 106MB success
- 10:47 — 20-sample content-heavy calib bias + affine
- 10:47 — W=64 held-out bench: cos improved 0.5→0.7-0.8, but top-1 still 1/8
- 10:48 — **Attractor-ban analysis**: exclude whitespace/punct → device predicts ' and', ' the', ' to', ' in', ' a' for EVERY prompt
- 10:49 — Device output converged to "generic English stopword prior" — not context-aware
- 10:50 — Diagnosis: NPU drift severe enough that hidden state lacks context differentiation
## Rules

## 2026-07-22

  - "1 + 1 =" → `1`, `2`, `3`, `'s`, `0` (2 is correct!)
  - "Once upon a time" → `1`, `'s`, `**`, `Bob` (Bob = name plausible)
  - "def hello" → `1`, `\n`, ` and`, `\xa0`- 2026-07-24 10:00 — Session resume: check state post-100-sample calib- 12:51 — Scaled bias calibration to 100 SmolLM2 prompts; 3 variants (all/content/pos)- 13:02 — Trajectory bias attempt (20 prompts × 10 shifts): random-token continuation didn't produce useful bias
    Top-1 raw:  0/12 (0%)
    Top-1 bias: 1/12 (8%) — `def fibonacci(n):` → '\n' matches
    Top-5 bias: 2/12 (17%)- 2026-07-24 13:35 — Found Acuity 6.21.16 in ubuntu-npu:v1.8.11 docker (18mo old, older than petayyyy's v2.0.10.1)- 11:14 — Acuity 6.21.16 dynamic_fixed_point int16 quantize completes on SmolLM2 SQ ONNX- 2026-07-29 15:19 — Acuity 6.21 uint8 hidden quantize + 6.12 export hybrid: 104MB NBG success- 2026-08-03 09:04 — Session refocus: user asked for English (not Korean). Move to SmolLM2-360M- 2026-08-11 10:30 — W=64 context expansion attempt (SmolLM2-135M, double window)

## 2026-12-11 (M4 Qwen3.5-0.8B)
- 11:25 — HF Qwen3.5-0.8B 다운로드, Docker qwen35-env:v1 (transformers 5.27 cpu)
- 11:35 — FP32 한국어 10×2: 문장 자연스러움, 사실 오류와 반복 있음, 월패드 명령은 챗봇식 거절
- 11:40 — numpy 레퍼런스 vs HF hook cos 0.99999976 (L0/3/20/23)
- 11:45 — 블록 ONNX (linear: x, conv_state, S / full: x, cos, sin, past_k, past_v, mask) → Acuity 6.12 import OK, FP32 host cos 1.0
- 11:47 — L00 linear 통 NB uint8 보드: y cos 0.32~0.61 ✗ / L03 full uint8: y 0.98~0.99
- 11:48 — fake-quant: S_new 0.73, o_raw 0.79, S_in 0.90, conv 0.93 → state 경로가 원인
- 11:49 — L00 int16 보드 0.997~0.999 (28.9ms)
- 11:50 — Acuity --hybrid per-layer int16 → TypeError (hybrid_insert_converter_layer.py:118)
- 11:52 — 분할 A(proj)/host state/B(out+MLP): 보드 체인 Δcos 0.987 (L0), 0.988 (L20)
- 11:55 — L23 full uint8 Δcos 0.991, L03 int16 1.0000
- 결론: 블록 단위로는 동작함. 24층 체인과 lm_head가 남은 과제.
## 2026-12-11 오후 — Qwen3.5 체인 / Kanana 이식
- Qwen3.5 24층 체인: base top-1 69.2% → full int16 + prefix cache 83.3% (KL 0.267, 170ms/tok)
- attention sink (위치 0) → fp32 prefix cache로 해결. rich calib 기각
- Kanana-2-o-1.3B로 전환: FP32 한국어 양호, numpy ref = HF 100%
- Kanana L03 uint8 Δcos 0.940 → 원인 residual outlier(±47) → ATT/MLP 분할 + host residual로 0.991
- 32층 64 NB 빌드 완료(779MB). int4는 Acuity 6.12 버그로 실패
- 상세: M5_kanana/README.md, report.html

## 2026-12-11 ~ 12-14 — Kanana 보드 실행 / 르엘 220 / massive activation
- 보드 C 실행기 (NB 64 상주, lm_head int8 후보 + fp16 재계산 34ms, KTF teacher forcing)
- 르엘 220 보드: 시스템 프롬프트 없음 0/220 ("할 수⏎" 110건) → v2 45/220
- 원인: ' 수' 등에서 MLP 출력 ±600, 예전 calib 20샘플 (acuity.sh --iterations 기본값)
- calib2 288샘플 + MLP 전부 int16 → 90/220, TF 86.9 → 92.5%, NPU 772ms/tok
- 효과 없음: uint8 재캘리브(63%), 잘림 폴백(86.3%). ATT까지 int16은 NB 1.82GB → 로드 실패 (한계 약 1.8GB)


## 2026-12-14 — uint8 vs int16 / B1·B2 / 16토큰 NB / 후보 모델
- 같은 질문 비교: uint8은 "현관문 열림을 처리했습니다", "경보를 울렸습니다"처럼 없는 동작을 지어냄, int16은 할 수 있는 명령을 거절하는 쪽으로 틀림
- B1(MLP 13층 calib2 uint8) TF 89.3% 628ms/step, B2(+ATT 전부 int16) 93.4% 1115ms/step → m16(92.5%, 800ms) 유지
- 16토큰 NB(L05): 1토큰×16 대비 4.9~6.4배. RAM 4GB에서 NB 상한 ~1.8GB라 1토큰·T토큰 세트 동시 상주 불가 → T=4 단일 세트 + 추측 검증 진행
- 후보 모델 FP32 비교 → [models/korean-small-candidates.md](models/korean-small-candidates.md)
- 오후: T=4 세트 + 실행기 T행 경로 + prompt-lookup 추측 검증 → 문장당 약 2배 빠름, TF 약 5%p 하락(원인 후보: ATT o uint8 범위)
- HCX 0.5B SFT (르엘 근접 중복 제거한 NLU 발화 + Kanana 교사 + 라벨 필터): 규칙 준수 13→94%, 숫자 복사 실패 문제
- HCX 한 층 보드 실측: 혼합 정밀도 T=4 24층 약 0.39초/패스, 1토큰+4토큰 두 세트 1.38GB
- 르엘 220 T=4+추측: 9.7s/문장 (m16 22.7s), FP32 동일 82/220 (m16 90). TF 91.2% vs 92.5%
- HCX SFT v4 + num_fix: 규칙 93/90/96%, 숫자 11/11
- 저녁: HCX 0.5B SFT v4 T527 보드 이식 — TF 99.3% (199/220), 생성 8.03 tok/s, 문장당 2.98s, NB 0.59GB, 규칙 93/90/96% (PC와 같음). 기록: WORKLOG_2026-12-14.md
