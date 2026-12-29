# Kanana VLM을 GGUF(llama.cpp, CPU)로 실행 (12/28)

## 구조
- 이미지 인코더: `make_vis_cpu.py`로 만든 ONNX (`export_vision_clean.py`, GQA native)
  - FP32 401MB, int8 115MB (MatMulNBits 8비트, 32개마다 눈금)
  - 원본과의 cos: FP32 1.0000, int8 0.988~0.999
  - 기기에서는 `vis_ort.c`(onnxruntime 1.32)로 실행
- LLM: Kanana 텍스트 GGUF를 `kanana_gguf_vl.py`로 llama.cpp `qwen3vl` 구조로 바꾼 것 (가중치 그대로, 메타데이터만 다름)
  - 위치: interleaved mRoPE [24,20,20] (원본 `rope.py`와 같은 방식)
  - full_attention 층(4층마다)만 YaRN (factor 40, 원래 길이 4096), 나머지 층은 기본 RoPE + sliding window 1024
  - llama.cpp 수정: `llama_qwen3vl_kanana.patch` (qwen3vl이 층별 sliding/YaRN 패턴을 읽도록 함). 기준 커밋은 1d113fe
- 실행기 `vlm_gguf.c`: 이미지 토큰 자리에는 이미지 임베딩을 넣고, 나머지 자리에는 토큰 id를 넣음
  - 위치는 원본 모델의 mRoPE 위치(t, h, w)를 그대로 씀
  - 입력 `vq.bin`은 NB 실행 때와 같은 파일 (`scripts/make_img_inputs.py`)

## 발견: 기존 Kanana GGUF/ONNX는 YaRN이 빠져 있었음
- `M8_wallpad_demo/cpu_bench/kanana_text_as_qwen3.py`가 Kanana를 일반 Qwen3(기본 RoPE)로 바꿨음
  - 그래서 4층마다 있는 YaRN(cos/sin ×1.369)과 sliding window가 빠짐
- 확인 방법: 르엘 5문항을 진짜 원본(`M5_kanana/work/board/fp32ref_nosys.json`, YaRN 포함)과 비교
  - 예전 GGUF F16과 YaRN 없는 FP32: 0/5
  - 새 GGUF F16 (YaRN 포함): **5/5 (64토큰 전부 같음)**
  - 새 GGUF int8: 1/5
- 그러므로 M8 비교표의 Kanana CPU 결과("원본 FP32와 같은 답")는 YaRN 없는 FP32와 비교한 숫자임. 새 GGUF로 다시 재야 함.

## PC 결과 (사진 6장 × 질문 3개, 224px, 이미지 토큰 49)
`results/gguf/answers_pc.md`

| 방식 | 원본과 글자까지 같은 답 |
|---|---|
| NPU 분할 (NB, 데브킷) | 2/18 |
| GGUF F16 + 이미지 인코더 FP32 | 17/18 |
| GGUF int8 + 이미지 인코더 FP32 | 8/18 |
| GGUF int8 + 이미지 인코더 int8 | 5/18 |

- GGUF int8 + 이미지 인코더 int8: 글자가 다른 13개도 인원·물건·행동은 모두 사진과 맞음
- 월패드 측정: `wallpad_vlm.sh` (데모 앱의 Kanana CPU GGUF를 잠시 빼고, md5 확인 후 되돌림)

## 월패드 실측 (12/29, CPU 4스레드, 데모 앱 끄고 측정, 음성 앱은 켜짐)
`results/gguf/wallpad/`, 답 전체 `results/gguf/answers_all.md`

| 항목 | NPU 분할 (NB, 데브킷 12/23) | CPU GGUF (월패드) |
|---|---|---|
| 이미지 인코더 | NB int16, 229MB, 5.3초 | ONNX int8, 115MB, **2.8초** (RAM 0.26GB) |
| LLM | NB ATT uint8 / MLP int16, ~1.7GB | GGUF int8(Q8_0), 1.38GB |
| TTFT (이미지 49 + 텍스트 ~28토큰) | 13.3초 | **8.0초** |
| 생성 TPS | 1.4 | **1.7** |
| 메모리 | NPU 1.80GB (한도 1.75GB 초과) | 프로세스 1.42GB + 이미지 인코더 0.26GB |
| 원본과 글자까지 같은 답 | 2/18 | 6/18 (나머지도 사진 내용 맞음, Q5만 설거지→요리) |
| 예시 Q1 "사진 상황 설명" (36토큰) | 이미지 5.3 + 44.3 = 49.6초 (44토큰) | 이미지 2.8 + 26.6 = **29.4초** |

- 같은 실행 파일로 텍스트 5문항도 잼: TTFT 1.94초, 1.84 TPS, 진짜 원본(YaRN 포함)과 같은 답 3/5
  - 12/24 예전 GGUF(YaRN 없음)는 1.60초, 2.2 TPS. 느려진 원인은 아직 확인하지 않음
  - 후보: 이번 빌드는 OpenMP를 끔, sliding window 처리 추가, 측정 때 기기 부하(load avg 7.9)
- 월패드 결과와 PC 결과는 토큰이 조금 다름 (CPU 계산 커널 차이)

## 텍스트 TPS가 12/24보다 낮게 나온 원인 확인 (12/29)
- 월패드에서 Kanana 5문항, 4스레드, 같은 모델 파일(kanana_cpu/model.gguf)로 실행 파일 3개를 번갈아 2회씩 잼 (`results/gguf/wallpad_tps_ab/`)

| 실행 파일 | 1회 | 2회 |
|---|---|---|
| 12/24 그 실행 파일 (Mac 빌드) | 1.94 TPS | 1.79 TPS |
| 이번 빌드 (qwen3vl 패치) | 1.58 TPS | 1.76 TPS |
| 이번 빌드 + OpenMP | 1.64 TPS | 1.62 TPS |

- 12/24와 같은 실행 파일·모델로 다시 재도 2.2가 아니라 1.8~1.9가 나옴 → 차이 대부분은 **기기 상태** 때문
  - 측정 때 음성 앱(com.hdclabs.ondevice.voice)이 CPU를 68~306% 쓰고 있었음
  - 화면 합성(surfaceflinger)도 60~80% 사용, load average 7~15
- PC에서 예전/새 모델 비교: 34.2~35.1 vs 33.9~34.0 TPS (1~2% 차이) → 모델 변경(YaRN·sliding window) 영향은 작음
- 같은 시간대에도 회차마다 ±0.15 TPS 흔들림. 비교는 같은 시간대에 번갈아 재야 함

## 12-29 이미지 인코더도 GGUF (onnxruntime 없이 ggml)
- `kanana_vis_gguf.py`: `model.visual.*`(BF16 safetensors, torch 불필요) → GGUF. 행렬 Q8_0, 정규화·bias·위치표 f32. 225개 텐서, q8_0 116MB / f32 422MB
- `vis_gguf.h`: ggml 계산 그래프를 직접 짬 (llama.cpp mtmd 에 Kanana 비전 구조가 없어서). 18층, GQA 16/8, q/k RMSNorm, 게이트 어텐션(sigmoid), SwiGLU, 2D RoPE(ggml vision rope, full 층 ×1.369), 48x48 위치표 bilinear, LayerNorm+2x2 병합+GELU(erf) → 1280
  - 제약: 패치 수 ≤ 513 (sliding 창 1024 안). 224px = 196 패치
- `vis_gguf.c`: 단독 실행기 (vis_enc.c 와 같은 출력 형식)
- `cpu_chat.c` 에 `V <pv.f32>` 명령: LLM 실행기 안에서 `<dir>/vis.gguf` 로 계산 (첫 사진 때 한 번 읽음) → 프로세스 하나, onnxruntime 불필요

| 비교 (HF 원본 임베딩 대비 cos) | home1 | home2 | home3 | home4 | home5 | home6 |
|---|---|---|---|---|---|---|
| GGUF f32 (PC) | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 0.99995 | 1.00000 |
| GGUF Q8_0 (PC) | 0.99852 | 0.99753 | 0.99533 | 0.99805 | 0.98366 | 0.99747 |
| ONNX int8 (PC, 기존) | 0.99696 | 0.99371 | 0.99905 | 0.99675 | 0.98836 | 0.99503 |
| GGUF Q8_0 (월패드) | 0.99772 | 0.99465 | 0.99873 | | | |

- PC 18문항(LLM Q8_0, greedy 64): 원본 인코더(f32)로 낸 답과 토큰까지 같음 — GGUF Q8_0 인코더 7/18, ONNX int8 인코더 5/18 (`results/gguf/pc_q8_visggufq8.txt`)
- PC `cpu_chat` 안에서 `V` 로 계산한 답 = 단독 실행 결과와 같음 (2문항 확인), 불러오기 0.05초 계산 0.10초
- 월패드 단독 (`vis_gguf`, 음성 앱 켬, load avg 5): 불러오기 0.17초, 계산 4스레드 2.3~2.4초 / 6스레드 2.0초 / 8스레드 3.2~9.6초(불안정). 기존 ONNX: 4.7초(불러오기 약 3초 + 계산 1.7초)
- 앱: `vis.gguf` 가 모델 폴더에 있으면 실행기에 `V` 를 보냄, 없으면 예전 ONNX 방식. 설치 스크립트 v4 는 vis.gguf 만 올리고 ONNX 파일은 지움

## 12-29 GGUF 파일 하나 (원본에서 바로 변환)
- `kanana_o_gguf.py`: 원본 Kanana-2-o 체크포인트(HF safetensors BF16)에서 텍스트(`model.language_model.*`)와 이미지 인코더(`model.visual.*`)를 바로 읽어 GGUF 하나로 씀. 오디오는 뺌. 토크나이저 메타데이터만 기존 텍스트 GGUF 에서 복사
  - `kanana_o_q8_0.gguf` 1.49GB, 텐서 579개 = 텍스트 354 + 비전 225. 기존 두 파일(kanana_vl_q8_0.gguf + kanana_vis_q8_0.gguf)과 텐서가 바이트까지 같음 (md5 b2fc4a2c…)
- llama.cpp 패치 추가(`llama_qwen3vl_kanana.patch`): qwen3vl 구조면 파일에 안 쓰는 텐서(v.*)가 있어도 로드 (`done_getting_tensors(partial)`)
- `vis_gguf.h`: GGUF 에서 v.* 텐서만 읽음 → vis.gguf 든 단일 model.gguf 든 됨
- `cpu_chat`: vis.gguf 없으면 model.gguf 에서 이미지 인코더를 읽음. READY 줄에 `VIS=1` → 앱이 🖼 를 켬
- PC 확인: 단일 GGUF 로 낸 답 토큰·이미지 임베딩이 두 파일 때와 바이트까지 같음
- 앱 v5 (`llmchat_vlm5.apk`) + 설치 스크립트: 기기 `kanana_cpu/model.gguf` 하나만 올림, 예전 인코더 파일(vis.gguf, vis_q8.*, onnxruntime 링크) 지움
