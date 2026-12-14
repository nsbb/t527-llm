# M6 — 한국어 소형 LLM 후보 비교 (2026-12-14)

목적: Kanana-2-o-1.3B보다 작은 한국어 모델이 T527 월패드 비서로 쓸 만한지 PC FP32로 먼저 거른다. 보드 이식은 FP32 품질이 통과한 모델만.

## 후보 (HF config 직접 확인)
| 모델 | 공개 | 구조 | 크기 | 비고 |
|---|---|---|---|---|
| HyperCLOVAX-SEED-Text-Instruct-0.5B (네이버) | Instruct | 표준 Llama, 24층 1024, FFN 4096, GQA 16/8, vocab 110,592 tied | 디코더 ~0.45B | 라이선스 hyperclovax-seed: 상업 가능, "Powered by HyperCLOVA X" 표기·Notice 필요, MAU 1천만 초과/경쟁 서비스는 별도 허가 |
| kanana-2-1.3b-instruct (카카오) | Instruct | Kanana2Tiny 32층 1280 (sliding+full) | 1.3B | HF generate() 캐시와 remote code 불일치 → 캐시 없는 greedy로 평가 |
| Kanana-2-0.9B | **미공개** | — | — | 모델 카드에 언급만 |
| Tri-0.5B (Trillion Labs) | **Base만** | Llama 24층 896, MHA 14/14 | 0.5B | Apache-2.0, few-shot 평가 |
| Polyglot-Ko-1.3B (EleutherAI) | **Base만** | GPT-NeoX 24층 2048 | 1.3B | few-shot 평가 |

## 결과: 르엘 220, 시스템 프롬프트 v2, greedy (`scripts/fp32_leel.py`, 채점 `scripts/compare.py`)
규칙 기반 채점(거친 지표): 정보 조회 84문장은 "확인할 수 없다"면 OK, 기기 제어 명령 40문장은 "처리했다"면 OK, 기기 상태 질문 23문장은 "확인할 수 없다"면 OK.

| 모델 | 정보질문 지어내지 않음 | 제어 처리 | 상태질문 확인불가 | 평균 길이 |
|---|---|---|---|---|
| **Kanana-2-o 1.3B · PC FP32** (현재 사용) | **99%** | **80%** | **78%** | 31.7자 |
| Kanana-2-o 1.3B · T527 m16 | 96% | 58% | 70% | 32.6자 |
| kanana-2-1.3b-instruct · PC FP32 | 75% | 48% | 35% | 50.1자 |
| HCX SEED 0.5B · PC FP32 (공식 형식 tool_list) | 13% | 38% | 4% | 52.4자 |
| HCX SEED 0.5B · PC FP32 (기본 템플릿) | 6% | 40% | 9% | 100.7자 |
| Tri-0.5B Base (few-shot) | 21% | 2% | 0% | — |
| Polyglot-Ko 1.3B Base (few-shot) | 58% | 8% | 52% | 141.5자 (반복·잡문) |

대표 사례 (HCX 0.5B): "우리 집 앞 버스 언제 와?" → "버스 도착 예정 시간은 10분 후입니다." / "가스 밸브상태 어때?" → "가스 밸브는 현재 닫혀 있습니다." / "금리 관련 최신 뉴스" → 2023년 기준금리 기사를 지어냄 / "에어컨 고장났어?" → "에어컨 고장났습니다."

## 결론
- 지금 그대로 쓸 수 있는 후보는 없다. 시스템 프롬프트만으로 "지어내지 말라"를 지키는 건 Kanana-2-o뿐이다.
- HCX SEED 0.5B는 크기(보드에서 int16 전부여도 ~0.9GB, 예상 2.5배 빠름)는 매력적이지만, 그대로 이식하면 정보를 지어내는 비율이 87%다. 쓰려면 월패드 응답 데이터로 **미세조정(SFT)**이 먼저 필요하다 (르엘 220은 평가용이므로 학습 데이터에서 제외).
- Tri/Polyglot은 Base 모델이라 대화 지시를 거의 따르지 않는다.
