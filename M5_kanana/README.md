# M4→M5 작업 보고서: Qwen3.5-0.8B 체인 실측 → Kanana-2-o-1.3B 이식 (2026-12-11)

> 범위: 오늘 진행한 Qwen3.5-0.8B 24층 체인 실측·개선(M4)과 Kanana-2-o-1.3B T527 이식(M5) 전체.
> 수치는 전부 실제로 실행한 값임. 추정치는 **(추정)**, 아직 하지 않은 것은 **(미실행)**으로 표시함.
> 보드: T527 데브킷 `51475789d0c64881cd3`, `vpm_run_aarch64` (VIPLite /vendor/lib64), Acuity 6.12 (`t527-npu:v1.2`), export 옵션 `VIP9000NANOSI_PLUS_PID0X10000016`.

---

## 0. 한 장 요약

| 항목 | Qwen3.5-0.8B (M4) | Kanana-2-o-1.3B (M5) |
|---|---|---|
| FP32 한국어 | 문장은 매끄러우나 사실 오류와 반복 있음, 명령에는 "할 수 없습니다" | **자연스럽고 사실도 정확**, 명령에 "꺼드릴게요" 식 수행형 응답 |
| 구조 | 24층 = DeltaNet 18 + full 6 | 32층 = sliding 24 + full(YaRN) 8, 표준 GQA |
| T527 분할 | linear 층 A/B 분할 + host fp32 state → NB 42개, 336MB | 층마다 ATT/MLP 분할 + host fp32 residual → **NB 64개, 779MB** |
| 블록 하나 정확도 (보드 Δcos, uint8) | full 0.971 / linear 0.987 | **분할 후 0.9987 (L0), 0.9908 (L3)** |
| 체인 (teacher-forced 120 토큰) | 최고 설정 top-1 83.3%, KL 0.267 | **(미실행, 다음 단계)** |
| 토큰당 NPU 시간 | uint8 98ms, full만 int16일 때 170ms | 32×(3.7+4.3ms) ≈ **256ms (추정)** |
| int4 | — | **Acuity 6.12 quantize 단계에서 실패** (hybrid 버그) |

---

## 1. Qwen3.5-0.8B 24층 체인 (M4, 오늘 앞부분)

### 1.1 구조
- NB 42개 = linear 층 18개 × (A + B) + full 층 6개.
  - **A** = input RMSNorm + in_proj (qkv 6144, z 2048, a 16, b 16). NPU uint8.
  - **host fp32** = conv k4 + silu, l2norm, decay/beta, delta rule, gated RMSNorm × silu(z) → og[2048].
  - **B** = out_proj + residual + MLP. NPU uint8.
- 왜 VeriSilicon Qwen2.5(층당 NB 1개)와 다른가: VeriSilicon의 json 2개는 prefill/decode 그래프 종류를 뜻하고, NB 개수로는 28층 × 2 = 56개임. 우리는 DeltaNet state를 host fp32로 빼야 해서 linear 층을 A/B로 나눔.
- teacher-forced 층 순서 체인: 토큰 단위 decode와 수학적으로 같음.
  - full 층은 2-pass로 돔. pass1(past 없음)에서 k/v를 구하고, pass2에서 실제 past로 attention을 계산함.
- 스크립트: `M4_qwen35/scripts/chain_run.py`, `chain_generate.py`, `chain_metrics.py`, `make_prefix_cache.py`

### 1.2 개선 과정 (eval 5 프롬프트 × 생성 24 토큰 = 120 위치)

| 설정 | KL(ref‖dev) | top-1 | top-5 | FP32 top-1의 평균 rank | gen cos | NPU/토큰 |
|---|---|---|---|---|---|---|
| base 전부 uint8 | 0.517 | 0.692 | 0.942 | 1.72 | 0.893 | 98ms |
| + prefix cache | 0.390 | 0.692 | 0.942 | 0.93 | 0.915 | 98ms |
| v2 rich calib (70 step) + pfx | 0.475 | 0.700 | 0.942 | 5.25 | 0.902 | 97ms |
| full 층만 int16 | 0.390 | 0.725 | 0.967 | 1.40 | 0.918 | 170ms |
| **full 층 int16 + prefix cache (최고)** | **0.267** | **0.833** | 0.942 | **0.55** | **0.937** | 170ms |

- **attention sink 발견**: 위치 0 토큰(`<|im_start|>`)의 activation이 calib 범위를 크게 벗어남(L7 입력 |x| 4.2 vs calib ±0.9). 그래서 full 층(L7 −0.064, L19 −0.039)에서 크게 떨어졌음.
  - 해결: 항상 같은 템플릿 앞부분 `<|im_start|>user\n`(3 토큰)을 **fp32로 미리 계산해 host에 캐시**함. 추가 비용 0.
- rich calib(v2)는 기각. calib 범위가 거의 안 바뀜(L7 x −0.89 → −0.94).
- 블록 하나 단위 비교: pcq(채널별 int8)는 Δcos가 +0.002~0.004 오르는 대신 30~45% 느림. linear B를 int16으로 하면 Δcos 1.0000이지만 10ms로 2.5ms의 4배.

### 1.3 자유 생성 (full16_pfx, 보드, adb 루프라서 약 35초/토큰)
- e0: 16 토큰이 FP32와 완전히 같음 ("대한민국에서 가장 높은 산은 산맥산…"; FP32 모델 자체가 틀린 답을 함).
- e4: "'사과'는 영어로 **Fruit**입니다." (FP32: **apple**). 한국어는 자연스럽지만 양자화 때문에 의미가 틀림.
- 결론: **Qwen3.5-0.8B는 FP32부터 한국어 지식이 약함.** 사용자 기준인 "자연스러운 한국어" 자체는 되지만 Kanana로 갈아타기로 결정.

---

## 2. Kanana-2-o-1.3B 분석

### 2.1 모델
- 카카오 옴니 모델(텍스트+이미지+음성 → 텍스트, 2026-12-11 공개). 이번에 쓰는 것은 **텍스트 디코더만**.
- 구조: Qwen3 스타일 32층.
  - hidden 1280, FFN 5760, GQA 32/8, head_dim 128, vocab 128,263, embedding tied.
  - q/k RMSNorm 있음. RMSNorm은 `w·x̂` (Qwen3.5의 `(1+w)`와 다름). attention gate 없음.
- `layer_types`: **full_attention 8개(4층마다) = YaRN RoPE** (factor 40, orig 4096, cos/sin에 attention_factor 1.369를 곱함). 나머지 24개는 sliding_attention + 기본 RoPE θ=10000.
  - sliding window 1024는 ctx 128에서는 의미 없음.
  - 텍스트만 쓰면 mRoPE는 일반 RoPE와 같음.
- 특수 토큰: eos 128010, bos 128000, pad 128001.
- 채팅 템플릿: 기본이 no-think(`<think>\n\n</think>\n\n`를 붙임). tool calling 지원.
- **라이선스(kanana-open-license)**: 자체 서비스 개발·운영·연구는 가능. 단 §4.1(iii) 온디바이스 제품에 넣어 제3자에게 제공·판매하려면 **카카오와 별도 상업 계약**이 필요하고, "Powered by Kanana" 표시 의무가 있음. (법률 검토 아님. 실제 제품화 전 확인 필요)
- 다운로드 (`work/models/`):
  - `kanana-2-o-1.3b/`: BF16, 3.06GB, 텐서 847개, 무결성 확인함.
  - `kanana-2-o-1.3b-w4a16/`: 1.16GB, 다운로드 완료.
  - `kanana-2-1.3b-instruct/`: 텍스트 전용, 2.58GB, 받았으나 **아직 테스트 안 함**.
- 참고 사례: RK3588 이식(oliver0804/Kanana-2-1.3B-Instruct-RK3588-hybrid-rknn). matmul은 fp16 RKNN 33개 세그먼트, attention core는 CPU fp32. HF와 greedy 100% 일치, 2.2 tok/s(Python 오버헤드 때문에 NPU 사용률 35%).

### 2.2 FP32 한국어 10 프롬프트 (`results/fp32_korean.md`)
- transformers 5.27의 `generate()`가 `cache` 인자를 넘기는데 Kanana remote code가 이를 거부함. 그래서 KV cache 디코딩 루프를 직접 작성함(`scripts/kgen.py`). cache를 쓴 결과와 쓰지 않은 full forward의 greedy 결과가 일치함을 확인.
- greedy 결과 일부:
  - "한국의 수도는?" → "한국의 수도는 **서울**입니다."
  - "거실 불 꺼줘." → "거실 불을 꺼드릴게요. 혹시 리모컨이나 다른 방법으로…"
  - "난방 온도를 24도로 맞춰줘." → "네, 난방 온도를 24도로 맞춰드리겠습니다."
  - "3 더하기 5는?" → "**8**입니다." / 요약, 번역(Thank you), 레시피도 정확하고 자연스러움.
  - eval 세트: "가장 높은 산" → **한라산** (Qwen은 '산맥산'), "물은 몇 도에서 끓어" → 100도, "사과 영어로" → **apple**.
- CPU fp32 속도는 약 9~10 tok/s (Docker, PC).
- **판정: Qwen3.5-0.8B보다 확실히 나음. 월패드 응답 톤에도 바로 맞음.**

### 2.3 numpy 레퍼런스 검증 (`scripts/kref.py`, `make_chain_data.py`)
- 직접 구현한 numpy 32층(YaRN 포함)과 HF 공식 구현을 eval 5개 프롬프트 × 24 토큰으로 비교:
  - greedy top-1 **100% 일치**
  - logits cos 최소 **0.99999999992**
- 공통 prefix `<|im_start|>user\n` (토큰 128009, 3043, 198)를 fp32 prefix cache로 저장(`work/chain/prefix_cache.npz`).
- calib: 층마다 step을 저장 (`work/chain/calib/LNN_steps.npy`).

---

## 3. Kanana → T527 변환

### 3.1 1차: 층당 NB 1개 (`make_block_onnx.py`)
- 입력 x[1,1280], cos/sin[1,64], past_k/v[1,8,127,128], mask[1,1,1,128]. 출력 y, k_new, v_new.
- ORT와 numpy 비교 cos 1.0 (32층 전부).
- 보드 실측 (calib 6 step, Δcos = cos(y−x, golden−x)):

| 블록 | 방식 | NB 크기 | Δcos 평균(최소) | k cos | NPU 시간 |
|---|---|---|---|---|---|
| L00 sliding | uint8 | 25.1MB | 0.9977 (0.9969) | 0.9991 | 7.3ms |
| L00 | pcq (채널별 int8) | 33.4MB | 0.9980 | 0.9994 | 9.2ms |
| L00 | int16 | 57.1MB | 1.0000 | 1.0000 | 31.9ms |
| L03 full(YaRN) | uint8 | 26.7MB | **0.9404 (0.9090)** | 0.9958 | 7.6ms |
| L03 | pcq | 33.7MB | 0.9425 | 0.9959 | 9.4ms |
| L03 | int16 | 59.1MB | 1.0000 | 1.0000 | 32.1ms |

→ L03 uint8이 약함. pcq(가중치 채널별 양자화)로는 거의 안 나아짐. **가중치보다 activation 쪽 문제**라는 뜻.

### 3.2 원인 진단: fake-quant (`scripts/diag_fakequant.py`)
중간 텐서를 하나씩만 per-tensor uint8로 넣었을 때의 Δcos (L3):

| 텐서 | 범위 | 중앙값 \|v\| | Δcos |
|---|---|---|---|
| **x (residual 입력)** | [−18.9, **46.9**] | 0.50 | **0.9888** |
| **x1 (attn 후 residual)** | [−12.7, 32.7] | 0.52 | **0.9946** |
| **y (출력 residual)** | [−15.9, 40.2] | 0.54 | **0.9915** |
| o_proj | [−19.6, 8.7] | 0.21 | 0.9979 |
| q/k/v/scores/probs/attn_o | — | — | ≥0.9999 |
| gate·up, down | — | — | 0.9986 |

→ **원인은 residual stream의 outlier 채널**임(범위 ±47, 대부분 값은 0.5 수준). attention 연산(YaRN 포함)은 문제없음. L0은 x 범위가 작아서(±0.4) 괜찮았음.

### 3.3 2차: 층마다 ATT/MLP 분할 + host fp32 residual (`make_split_onnx.py`)
```
host : h  = rms(x)·w_in
ATT NB (uint8): h, cos, sin, past_k, past_v, mask → o (o_proj 출력), k_new, v_new
host : x1 = x + o ;  hh = rms(x1)·w_post
MLP NB (uint8): hh → d (down_proj 출력)
host : y  = x1 + d
```
- NPU에는 정규화된 값(RMSNorm 출력)과 증분(o, d)만 들어가고 나옴. outlier가 큰 residual 합은 host fp32에서 처리.
- host 연산은 층당 RMSNorm 2번 + 덧셈 2번(1280차원)이라 무시할 수준.
- ORT와 numpy 비교 worst cos 0.999999999998 (32층).
- 보드 실측 (MLP 입력은 보드 ATT 출력으로 만든 hh라서 실제 체인과 같은 조건):

| 블록 | NB 1개 uint8 | **분할 uint8** | 시간 (ATT + MLP) |
|---|---|---|---|
| L00 sliding | 0.9977 | **0.9987** (min 0.9983) | 3.6 + 4.3 = 8.0ms |
| L03 full | 0.9404 | **0.9908** (min 0.9885) | 3.7 + 4.3 = 8.0ms |

→ 시간은 거의 같고(7.5ms → 8.0ms) 정확도는 int16 근처까지 올라감. **이 구조로 32층 전체를 빌드함.**

### 3.4 32층 빌드 결과
- **NB 64개 전부 성공**(ATT 32 + MLP 32), 합계 **779MB**. ATT 9.2~10.4MB, MLP 12~16MB. NB 하나당 120MB 제한보다 훨씬 작음.
- 경로: `work/chain/onnx/LNN{a,m}/wksp_uint8_nbg_unify/network_binary.nb`
- host 가중치: `work/chain/host_weights.npz` (층별 norm w, final norm, fp16 embedding).
- 체인 러너: `scripts/chain_run_k.py`. Qwen 체인 러너 구조 그대로 2-pass ATT + prefix cache. **(작성 완료, 미실행)**
- 토큰당 NPU 시간: 32 × 8.0ms ≈ **256ms (추정)**. 체인을 돌리면 실측값으로 바꿈.

### 3.5 int4 시도 → 실패
- Acuity 6.12 qtype `uint4`(asymmetric_affine)와 `int4`(perchannel_symmetric_affine)로 L00, L03 quantize를 시도함.
- 둘 다 `quantization.py:_quantize_4bit → _generate_hybrid_table → hybrid_insert_converter_layer.py:118 TypeError: argument of type 'NoneType' is not iterable`.
  - Acuity는 int4를 내부적으로 hybrid(일부 레이어 u8 converter 삽입)로 처리하는데, Qwen3.5 때 `--hybrid`가 죽은 것과 **같은 버그**임.
- T527 하드웨어가 int4를 실행할 수 있는지는 **아직 모름** (NB까지 만들지 못함).
- 다음에 할 수 있는 것: (a) MatMul 하나짜리 최소 그래프로 int4 export를 시험해 레이어 종류별로 원인을 좁힘, (b) Acuity 6.21 Docker로 quantize.

---

## 4. Kanana w4a16 분석과 우리 쪽 적용

### 4.1 카카오가 한 방법 (HF w4a16 브랜치 config + 기술블로그)
- **형식**: int4 비대칭, **group_size 32**(입력 방향), min-max observer, scale BF16, zero point int8(4bit로 packing). activation은 BF16 그대로(A16).
- **대상**: 언어모델의 모든 Linear(q, k, v, o, gate, up, down × 32층) + 비전·음성 인코더 + projector. embedding/lm_head와 norm은 양자화하지 않음.
- **저장**: compressed-tensors `pack-quantized`.
  - `weight_packed` I32 [out, in/8]
  - `weight_scale` BF16 [out, in/32]
  - `weight_zero_point` I32 [out/8, in/32]
  - `weight_shape`
- **크기**: 3.06GB → 1.16GB. 언어모델만 보면 2.58GB → 0.98GB.
- **QAT 방법 = offKD(오프폴리시 지식 증류)**:
  - 4비트로 반올림한 모델을 학생, BF16 원본을 교사로 둠.
  - 학습 데이터의 질문과 정답 답변을 teacher forcing으로 넣고, 모든 위치에서 교사의 다음 토큰 분포를 순방향 KL로 따라가게 함.
  - 데이터셋 이름은 공개하지 않음. "2절의 offKD를 그대로 사용"이라고만 되어 있음.
    - 2절 offKD는 학습 데이터 중 텍스트 문항(수학, 코드, 지시 따르기 등)에 쓰였고, 이미지 문항은 CE로 학습함.
    - HF `AIHUB_DATASETS.md`에 전체 학습에 쓴 AI-Hub 데이터 목록이 있음(대부분 음성).
- **결과 (BF16 대비 점수 차이)**:

| 방법 | 범위 | 크기 | 텍스트 | 음성 | 이미지 |
|---|---|---|---|---|---|
| RTN | 모델 전체 | 1.16GB | −8.64 | −3.44 | −16.81 |
| GPTQ | 모델 전체 | 1.16GB | −2.11 | −1.49 | −1.71 |
| **QAT** | 모델 전체 | 1.16GB | **−1.05** | **−0.66** | **−0.41** |

### 4.2 dequantize 후 Acuity 재양자화 vs 원본 양자화 → **원본(BF16) 권장**
1. QAT 가중치는 "그룹 32마다 16단계 + 그룹별 scale/zp"라는 **정해진 값 집합에 맞춰** 학습된 것임. Acuity는 per-tensor(uint8)나 per-channel(pcq) 스케일만 있어서 값 집합이 맞지 않음. 다시 반올림되므로 QAT 이점은 거의 남지 않음.
2. QAT 모델 자체가 BF16보다 텍스트 −1점이고, 그 위에 Acuity 오차가 더해짐.
3. T527에서 실측해보면 가장 큰 오차 요인은 **activation(residual outlier)**이고 가중치가 아님(§3.1~3.3. pcq로 바꿔도 거의 그대로).
4. Acuity int4도 per-tensor/per-channel 방식이라 그룹 32보다 훨씬 거침. QAT 가중치를 넣어도 형식이 맞지 않음.
- **실측 (`scripts/w4_dequant.py`, `w4_fp32_eval.py`)**:
  - 4비트 가중치 unpack 후 BF16과 비교: cos 0.990~0.995, 상대 오차 약 11%, 최댓값은 BF16과 거의 같음 → outlier는 줄지 않음.
  - 층 하나 FP32 비교: L3 출력이 BF16과 cos 0.989 (QAT는 최종 출력을 맞추도록 학습해서 층별로는 다름).
  - 모델 전체 FP32 (4비트 가중치): 한국어 10문항 전부 정확·자연스러움. 다음 토큰의 BF16 일치율 90.0% (120 위치) → `results/w4_fp32_korean.json`.
  - 결론: 기준은 BF16 원본 유지. w4 가중치로 빌드한 L0/L3 NB(`work/chain/onnx_w4/`)의 보드 비교는 예정.

### 4.3 우리에게 의미 있는 QAT는?
- T527에서 효과가 있으려면 카카오식 int4 QAT가 아니라 **Acuity의 uint8 activation/weight 양자화를 흉내 내는 fake-quant + offKD**(교사 = BF16 Kanana)여야 함.
- STT에서 QAT로 효과를 본 경험(1m_ep01, CER 8.86%)과 같은 접근임. 데이터는 월패드 명령과 일상 대화 위주로 구성 가능.
- 체인 결과를 보고 필요하면 진행.

---

## 5. 다음 단계
1. ~~32층 체인 실측~~ 완료 (uint8 70.8% → 3개 층 int16 77.5%).
2. ~~보드 C 실행기~~ 완료 → §7.
3. ~~르엘 220문장 보드 실행, massive activation 해결~~ 완료 → §7 (MLP int16, 45 → 90/220).
4. **속도 회복**: 13층 calib2 uint8 + 19층 int16 MLP (측정 중).
5. 남는 메모리(한계 약 1.8GB)로 어텐션 일부 int16.
6. 최종 구성으로 르엘 220 재실행 (시스템 프롬프트 없음 포함).
7. 보류: w4a16 보드 비교, QAT, int4 (Acuity 6.21).

## 6. 파일

| 경로 | 내용 |
|---|---|
| `scripts/fp32_korean_test.py`, `kgen.py` | FP32 한국어 10 프롬프트, KV cache 디코딩 (cache/no-cache 일치 확인) |
| `scripts/kref.py` | numpy 레퍼런스 (YaRN/default RoPE, RMSNorm w·x̂, GQA) |
| `scripts/make_chain_data.py` | HF greedy eval 5개, calib step, prefix cache, ref vs HF 리포트 |
| `scripts/make_block_onnx.py` | 층당 NB 1개 ONNX + calib |
| `scripts/make_split_onnx.py` | **ATT/MLP 분할 ONNX + calib** (현재 방식) |
| `scripts/diag_fakequant.py` | 중간 텐서별 per-tensor uint8 민감도 |
| `scripts/acuity.sh`, `build_block.sh` | Acuity 6.12 import → quantize → export (uint8/int16/pcq/uint4/pcq4) |
| `scripts/device_run.py` | 블록 하나를 보드에서 실행하고 dequant 비교 |
| `scripts/chain_run_k.py` | 32층 보드 체인 (미실행) |
| `results/fp32_korean.{md,json}` | FP32 한국어 결과 |
| `work/chain/onnx/LNN{a,m}/` | 분할 ONNX, calib, NB (git 제외) |

## 7. 보드 실행과 르엘 220문장 (2026-12-11 ~ 12-14)

### 7.1 C 실행기 `scripts/board/kanana_runner.c`
- 사용법: `kanana_runner <dir> <prompts.bin> <out.txt> [start] [max_new]`.
  - `<dir>`에 `blocks.txt`, `host.bin`, `nb/` 필요. 만드는 스크립트는 `scripts/board/prep_board.py` (env `BOARD_OUT/ATT_ROOT/MLP_ROOT/CTX/PFX_NPZ/IDS/FB`).
- NB 64개를 한 번 로드(4~9s). KV는 ATT NB 입력 버퍼에 보관. 고정 prefix(시스템 프롬프트 v2 = 112토큰)는 FP32 K/V를 host.bin에 넣음.
- lm_head: int8 sdot으로 후보 8개 → fp16 재계산, 116 → 34ms. fp16 argmax 포함률 100% (438 위치).
- 빌드: NDK clang `--target=aarch64-linux-android29 -O3 -march=armv8.2-a+fp16+dotprod -lVIPlite -lVIPuser`.
- VIPLite `quant_data` union 버그: scale과 fl을 로컬 변수로 따로 조회해야 함.
- env 옵션:
  - `KTF=1`: teacher forcing. 입력 파일 형식 count, {ntot, nprompt, ids}이고 만드는 도구는 `tf_tool.py make`.
  - `KFB_MIN`: int16 폴백 발동 기준.
  - `KLMBENCH`: lm_head 벤치.

### 7.2 결과 (보드, 시스템 프롬프트 v2, 220문장)
| 구성 | 원본과 같은 답 | 응답 유형 일치 | TF top-1 | NPU/토큰 | 문장당 | NB 총량 |
|---|---|---|---|---|---|---|
| uint8 + 9·12·31층 int16 (예전 calib 20샘플) | 45 | 169 | 86.9% | ≈370ms | ≈9s (TF 11.2s) | 0.88GB |
| 위 + 잘림 시 int16 폴백 28층 | 43 | 170 | 86.3% | 464ms | 14.4s | 1.80GB |
| **MLP 전부 int16 (calib2)** | **90** | **183** | **92.5%** | 772ms | 22.7s | 1.49GB |
| 13층 calib2 uint8 + 19층 int16 | — | — | 측정 중 | — | — | 1.22GB |

- 시스템 프롬프트 없음(예전 NB): 원본과 같은 답 0/220, "할 수⏎" 끊김 110/220.
- 응답 유형은 `leel_report.py`의 `tag()` 기준. TF는 `results/leel` 대신 `work/board/fp32ref_sys2.json`(보드와 같은 프롬프트 ids로 만든 원본 정답 토큰)을 사용.

### 7.3 속도 (TPS)
| 환경 | decode | prefill | "전체 조명 켜 줘" |
|---|---|---|---|
| PC GPU RTX 4070 Ti SUPER FP32 (`qwen35-env:gpu`) | 34.2 tok/s | 3,348 tok/s | 0.21~0.26s |
| PC CPU i7-14700F 8스레드 FP32 | 10.6 tok/s | 181 tok/s | 1.4~1.8s |
| 보드 예전 uint8 | 2.43 tok/s (412ms/단계) | 2.43 (한 토큰씩) | 7.1s |
| 보드 폴백 | 1.98 tok/s (506ms) | 1.98 | — |
| **보드 MLP int16** | **1.23 tok/s** (814ms) | 1.23 | 14.4s |

- "전체 조명 켜 줘" 프롬프트는 125토큰입니다.
  - 시스템 프롬프트 112토큰은 미리 계산해 둡니다(0초).
  - 매번 계산하는 건 13토큰(발화 4 + 답 시작 템플릿 9)이고, 그 뒤 6토큰을 생성해 총 18단계입니다.
- PC 측정은 `work/pc_tps.py`, `work/pc_time.py`. 보드는 르엘 실행 로그의 단계당 평균입니다.

### 7.4 원인: massive activation
- ' 수'(678) 토큰에서 MLP 출력이 L12 566, L13 595, L29 −542, L30 −648까지 튐. 예전 calib은 20샘플이었음.
  - `acuity.sh quantize`가 `--iterations ${ITER:-20}`이라 calib을 더 넣어도 20개만 쓰였음.
  - 그 20개에 이 토큰이 없어서 uint8 눈금이 ±10이 됐고, 값이 잘림.
- 블록 단위 측정(`scripts/diag/mlp_ref_at.py` + `mlp_dev_test.py`):
  - 예전 uint8: L12 566 → 18 (cos 0.667).
  - calib2 int16: 32층 모두 cos 1.0000.
- calib2: 르엘 제외 프롬프트 48개 × 6위치 = 288샘플 (`scripts/calib2/make_calib2.py`). `ITER=288 scripts/requant.sh LxxM int16`.
- 효과 없던 시도 (체인 e0–e7, `chain_run_k.py`):
  - uint8을 calib2로 다시 양자화: 63.2% (눈금 폭발).
  - 17층만 int16: 80.6%.
  - 폴백: 81.9% (보드 TF 86.3%).
  - 전부 int16 MLP: 86.8%.
- **보드 NB 메모리 한계 약 1.8GB.** 1.80GB는 불안정했고, 1.82GB·1.87GB는 로드 중 segfault.


### 7.5 4토큰 일괄 NB(T=4) + 추측 검증 (2026-12-14 오후)
- 빌드: `make_prefill_onnx.py --T 4 --layers a-b` → `pf_build_all.sh` (ATT uint8, L09/12/30/31 int16, MLP 32개 int16, 1.49GB) → `board/stage_pf.py 4 [tag]`
- 실행기: NB 입력 크기로 T 자동 인식. 입력은 4토큰씩, 생성은 [마지막 토큰 + 초안 3개]를 한 번에 돌려 argmax가 맞는 만큼 받아들임. 초안: 생성문 2-gram → 교사 응답 corpus(`board/make_draft_corpus.py` → draft.bin, 르엘 제외) 3/2-gram → 1-gram. `KNOSPEC=1` 추측 끔, `KNOCORP=1` corpus 끔
- 패스당 NPU 665ms (1토큰 NB 772ms보다 빠름). 르엘 앞 약 20문장: m16 22.4s → T=4 10.8s → +추측 8.8s. 초안 수락 약 30%
- TF 220: **91.2% (86/220)** vs m16 92.5% (90/220). 오답이 4행에 고르게 분포 → 버그 아닌 양자화 차이
- MLP 범위 패치(`patch_pf_ranges.py`, 1토큰 calib2 범위 합침): 효과 없음 (45문장 0.897 → 0.884). ATT o 범위 패치(`patch_pf_att_o.py`): 45문장 0.893 (잡음 수준, m16 0.927)
- 르엘 220 (T=4 + 추측): 문장당 **9.7s** (m16 22.7s), FP32와 토큰까지 같은 답 82/220 (m16 90), 초안 수락 28%
