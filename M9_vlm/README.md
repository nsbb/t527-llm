# M9: Kanana-2-o-1.3B 이미지+텍스트(VLM) 확인

- 목적: 집 안 사진(사람·물건) + 한국어 질문 → 상황 이해하는지 PC FP32로 먼저 확인 (T527 이식 전 단계)
- 모델: `M5_kanana/work/models/kanana-2-o-1.3b` (이미지 인코더 98.7M + 패치 병합 6.8M + 텍스트 디코더, M5에서 NPU로 올린 건 텍스트 디코더만)
- 사진: `images/home1~6.jpg` = COCO val2014 (CC BY 4.0), 출처·원 캡션은 `images/SOURCES.tsv`
- 실행: `docker run --rm --gpus all -v <repo>:/r qwen35-env:gpu bash -c "pip install -q pillow; cd /r/M9_vlm && python scripts/vlm_fp32.py /r/M5_kanana/work/models/kanana-2-o-1.3b images results/fp32_home.md"`
- 결과: `results/fp32_home.md` / `.json` — 사진 6장 × 질문 3개 × 해상도 2가지(원본 640px급 = 이미지 토큰 260~300, 작게 320x320급 = 88~96), greedy, 최대 128토큰

## 12-23 데브킷(T527) 실측 — 이미지 인코더는 PC FP32 출력 주입, LLM은 NPU
- 설정: 224x224 (이미지 토큰 49), 시스템 문구 "존댓말로 짧게", CTX 128, Kanana pf4_nosys (ATT uint8 / MLP int16), 실행기 `M5_kanana/scripts/board/kanana_runner.c` KVQ 모드 (이미지 행 주입 + mRoPE)
- 결과 표: `results/board_224s.md` — 18문항 답 전체 일치 4/18, 나머지도 의미상 대부분 같음 (인원·물건 맞음, 1건 오타 "아칫이")
- 속도: TTFT 약 16.1초 (프롬프트 93~95토큰 / 4토큰씩 24회), 생성 약 1.4 TPS, 총 20~42초
- 이미지 인코더 NPU: ONNX(opset 16, SDPA 직접 구현, -inf 대신 -1e4) → Acuity import·uint8 quantize 성공 (`scripts/export_vision_onnx.py`, `make_vis_calib.py`, calib는 테스트와 안 겹치는 COCO 18장). NB export·보드 실측은 다음 단계.
