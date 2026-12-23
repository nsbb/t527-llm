# M9: Kanana-2-o-1.3B 이미지+텍스트(VLM) 확인

- 목적: 집 안 사진(사람·물건) + 한국어 질문 → 상황 이해하는지 PC FP32로 먼저 확인 (T527 이식 전 단계)
- 모델: `M5_kanana/work/models/kanana-2-o-1.3b` (이미지 인코더 98.7M + 패치 병합 6.8M + 텍스트 디코더, M5에서 NPU로 올린 건 텍스트 디코더만)
- 사진: `images/home1~6.jpg` = COCO val2014 (CC BY 4.0), 출처·원 캡션은 `images/SOURCES.tsv`
- 실행: `docker run --rm --gpus all -v <repo>:/r qwen35-env:gpu bash -c "pip install -q pillow; cd /r/M9_vlm && python scripts/vlm_fp32.py /r/M5_kanana/work/models/kanana-2-o-1.3b images results/fp32_home.md"`
- 결과: `results/fp32_home.md` / `.json` — 사진 6장 × 질문 3개 × 해상도 2가지(원본 640px급 = 이미지 토큰 260~300, 작게 320x320급 = 88~96), greedy, 최대 128토큰
