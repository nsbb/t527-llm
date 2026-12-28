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
