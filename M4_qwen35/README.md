# M4 — Qwen3.5-0.8B: FP32 한국어 테스트 + T527 블록 단위 실측 (2026-12-11)

## 결론 요약
1. **FP32 한국어 품질은 쓸 만한 수준이 아님.** 문장은 매끄럽지만 사실 오류(평창시, 화순(Hawthorn), 초록꽃)와 greedy 반복이 있음. 월패드 명령은 "저는 불을 끌 수 없습니다" 같은 챗봇 답변으로 처리. → 월패드에 쓰려면 fine-tune이 필요. `results/fp32_korean.md`
2. **Qwen3.5 블록은 Acuity 6.12 + T527 NPU에서 compile되고 실행됨** (import/quantize/export Error 0, vpm_run ret=0). 새 연산(Softplus→softrelu, Exp, L2norm, depthwise conv 분해, delta-rule matmul) 모두 FP32 host에서 cos 1.0.
3. **Gated DeltaNet(선형 어텐션) 블록을 통째로 uint8로 만들면 무너짐** (보드 y cos 0.32~0.61). 원인은 state 경로임: S의 |v| 중앙값이 0.0009인데 범위는 ±4.5라서 per-tensor uint8로는 거의 다 0이 됨. fake-quant로 확인한 결과 S_in, S_new, o_raw, conv 출력이 주범.
4. **해결 = 하이브리드 분할**: 프로젝션(A)과 out_proj+MLP(B)는 NPU uint8, state 경로(conv, l2norm, delta rule, gated norm)는 host fp32. 보드 실측 Δcos 0.987 (L0), 0.988 (L20)이고 state 오차는 cos 0.9999 이상.
5. full attention 블록은 uint8 그대로 됨: Δcos 0.971 (L3), 0.991 (L23). int16이면 1.0000.
6. **아직 모름**: 24층을 이어 붙였을 때 오차가 얼마나 쌓이는지, 토큰 품질이 어떤지. 블록당 Δcos 0.97~0.99는 이전 SmolLM2/Qwen2.5에서 무너졌던 수준과 비슷하거나 약간 나음. 체인 실측이 다음 단계.

## 보드 실측 표 (데브킷 51475789d0c64881cd3, calib 6 step, golden = numpy ref = HF와 cos 0.99999976)
`y`에는 잔차 x가 포함되어 있어서 깊은 층일수록 cos가 좋아 보임. **Δ = y − x (블록이 실제로 더한 값)** 를 기준으로 판단할 것.

| 블록 | 방식 | NB 크기 | y cos 평균(최소) | **Δ cos 평균(최소)** | state cos | NPU 시간 |
|---|---|---|---|---|---|---|
| L00 linear | 통 NB uint8 | 14.2MB | 0.433 (0.320) | **0.541 (0.341)** | S_new 0.90~0.98 | 6.2ms |
| L00 linear | 통 NB int16 | 34.2MB | 0.998 (0.997) | **0.999 (0.997)** | S_new ≥0.9996 | 28.9ms |
| L00 linear | **하이브리드** A u8 + host + B u8 | 5.1+8.9MB | 0.982 (0.975) | **0.987 (0.978)** | S_new ≥0.99997 | 1.5+2.3ms (+host) |
| L20 linear | **하이브리드** | 동일 | 0.997 (0.997) | **0.988 (0.983)** | S_new ≥0.9999 | 1.5+2.5ms (+host) |
| L03 full | uint8 | 13.0MB | 0.987 (0.977) | **0.971 (0.960)** | k 0.998 / v 0.998 | 3.9ms |
| L03 full | int16 | 30.2MB | 1.0000 | **1.0000** (rel err 0.08%) | 1.000 | 16.2ms |
| L23 full | uint8 | 13MB | 0.994 (0.993) | **0.991 (0.990)** | k 0.998 / v 0.9998 | 3.5ms |

host 측: Acuity FP32 inference vs golden은 L00/L03 모두 cos 0.99999999 이상. Acuity가 ReduceMean axes=-1을 양수 축으로 재매핑했지만 결과가 맞음을 확인.

### fake-quant 민감도 (L0, 텐서 하나만 per-tensor uint8로 넣었을 때 y cos)
S_new 0.73, o_raw 0.79, S_in 0.90, conv 출력 0.93, delta 0.98. 나머지 프로젝션과 MLP 텐서는 0.998 이상. → `scripts/diag_linear_fakequant.py`

### Acuity `--hybrid` (state 경로 레이어만 int16) 시도 → 실패
customized_quantize_layers에 37~39개 레이어를 `dynamic_fixed_point-i16`으로 지정하고 `--hybrid`로 quantize하면 converter 레이어는 삽입되지만 `hybrid_insert_converter_layer.py:118 TypeError: argument of type 'NoneType' is not iterable`로 죽음. variable/input 레이어를 빼도 같음. 그래서 그래프 분할 방식으로 전환.

## 24층 추정 (실측 아님, 블록 실측값을 곱한 값)
- uint8 하이브리드: linear 18 × (1.5+2.4ms + host state) + full 6 × ~3.7ms ≈ **92ms + host state 18회 + lm_head**. host state 계산량은 층당 약 0.8 MFLOP(16×128×128×3)으로 작음(ARM에서 측정은 안 함). NB 42개(18×2+6), 합계 약 330MB, NB 하나당 ≤14MB.
- int16 전체: 18×28.9 + 6×16.2 ≈ 620ms/토큰.
- **lm_head가 큰 문제**: vocab 248,320 × 1024 = 2.5억 MAC (tie embedding). SmolLM2 때처럼 host에서 돌리면 이게 지배적일 가능성이 큼. 미측정.

## 파일
| 경로 | 내용 |
|---|---|
| `scripts/fp32_korean_test.py` | 한국어 10 프롬프트 × greedy/sample, hidden hook 저장 |
| `scripts/ref_blocks.py` | numpy 레퍼런스 (lin_step, full_step), HF 대조, calib step 저장 |
| `scripts/make_qwen35_block_onnx.py` | 블록 ONNX (opset 11, state/KV 외부 입력) |
| `scripts/verify_onnx_and_make_calib.py` | ORT vs ref, calib/golden npy |
| `scripts/make_linear_split_onnx.py` | 하이브리드 분할 A/B ONNX + `host_state()` |
| `scripts/chain_linear_host.py` | 보드 A 출력 → host state → B 입력 |
| `scripts/acuity.sh` | import/inputmeta/quantize/hybridq/infer/export (Docker t527-npu:v1.2) |
| `scripts/device_run.py` | 입력 양자화 → adb push → vpm_run → dequant → golden 비교 |
| `scripts/cmp_tensors.py` | Acuity host inference .tensor vs golden |
| `scripts/diag_linear_fakequant.py` | 텐서별 fake-quant 민감도 |
| `scripts/make_hybrid_quantize.py` | Acuity --hybrid용 테이블 (실패 기록용) |
| `work/onnx/<blk>/device_*/device_cmp.json` | 보드 결과 원본 (vpm_run 로그 포함) |

## 환경
- Docker `qwen35-env:v1` (python 3.11, torch 2.15 cpu, transformers 5.27, onnxruntime 1.32). 로컬 Python은 건드리지 않음. GPU 없음(nvidia runtime 없음), CPU에서 약 16 tok/s.
- Acuity 6.12 + VivanteIDE 5.7.2, `--optimize VIP9000NANOSI_PLUS_PID0X10000016`, inputmeta `category: undefined`, `reverse_channel: false`.
- 주의: Docker가 만든 파일은 root 소유라서 `chmod -R a+rwX`를 컨테이너 안에서 실행해야 함. zsh에서는 `$a`가 단어로 쪼개지지 않음.

## 다음 단계
1. **24층 체인 실측** (가장 중요): 보드에서 블록 NB를 순서대로 돌리고, host가 state/KV를 관리하고, CPU lm_head로 붙여서 top-1 일치율과 생성 텍스트를 확인.
2. full attn Δcos 0.97(L3)이 약한 고리: int16(16ms)이나 SmoothQuant를 블록 단위로 적용.
3. 체인이 버틴다면 그다음에 월패드 명령 fine-tune(FP32 품질 문제)을 고려.
