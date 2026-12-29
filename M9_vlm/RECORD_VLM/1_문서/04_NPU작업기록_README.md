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

## 12-23 오후 — 전부 보드(T527) 계산: 이미지 인코더 int16 NB + Kanana
- 이미지 인코더: 자동 export ONNX는 Acuity float에서도 cos 0.79로 틀어짐 → `scripts/export_vision_clean.py`로 NPU 친화 연산만으로 다시 짬 (patch Conv3d→MatMul, GQA→헤드 복제, rotate_half→상수 행렬, 마스크 없음). Acuity float cos 1.0000.
  - uint8: 시뮬레이션 출력 전부 NaN (RMSNorm 제곱근·나눗셈) → **int16** (시뮬 cos 0.9996)
  - 데브킷 int16 NB: 229MB, 사진 1장 NPU 5.3초, 6장 cos 0.9958~0.9996 (실행기 `KVIS` 모드)
- 프롬프트: 보드 Kanana는 앞 3토큰 `<|im_start|>user\n` K/V를 PC 계산값으로 씀(0번 토큰 NPU uint8 값 튐). 시스템 문구 대신 질문 뒤 "존댓말로 짧게 답해 주세요." → 프롬프트 76~78토큰
  - 오전 결과(`board_224s.md`)는 시스템 문구로 시작해 앞 3토큰이 어긋난 상태였음. 0번부터 NPU로 계산하면 더 나빠짐(`board_224s_e2e.md`, 3문항 반복 붕괴)
- 결과 `results/board_224u_e2e.md`: 18문항 모두 사진 내용에 맞는 답 (인원·물건·행동), 1건 토큰 깨짐("아 brush"). TTFT 평균 13.3초 + 이미지 5.3초, 생성 1.4 TPS
- NPU 메모리: 이미지 인코더 0.23 + Kanana 1.46 + 음성 0.11 = 1.80GB > 한계 1.75 → 사진 처리 동안 음성 앱 정지 등 순서 설계 필요
