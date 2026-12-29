# 한국어 소형 LLM 후보 비교 (M6, 2026-12-14)

출처: `M6_candidates/README.md`, `M6_candidates/scripts/{fp32_leel,compare,bench_tps}.py`

## 결론
- 시스템 프롬프트만으로 월패드 규칙("조회 정보는 지어내지 말 것")을 지키는 건 Kanana-2-o-1.3B뿐 (정보 질문 99%).
- HCX SEED 0.5B: 원본은 정보 질문 87~94% 지어냄 ("버스 10분 후", "가스 밸브 닫혀 있음"). **SFT 후 정보 94% / 제어 92% / 상태 96%, 시스템 프롬프트 불필요** (M6 README). 숫자 복사 실패는 데이터 보강 필요.
- HCX 보드 한 층 실측: ATT uint8 + MLP int16, T=4 기준 24층 약 0.39초/패스 (Kanana T=4 0.72초).
- kanana-2-1.3b-instruct: 75%. HF generate() 캐시와 remote code 불일치로 출력 깨짐 → 캐시 없는 greedy로 평가해야 함.
- Kanana-2-0.9B 미공개, Tri-0.5B·Polyglot-Ko는 Base만.

## 같은 조건 TPS (PC, FP32, decode 64토큰)
| 모델 | 파라미터 | CPU 8스레드 | GPU 4070Ti S |
|---|---|---|---|
| Kanana-2-o 1.3B | 1.53B | 10.8 | 45.6 |
| HCX SEED 0.5B | 0.57B | 20.3 | 71.1 |
| Tri-0.5B | 0.47B | 31.4 | 75.5 |
GPU는 작은 모델에서 호출 오버헤드가 지배적이라 크기 비교로 부적합.

## 주의
- NLU 학습 데이터(train_final_v13) 중 10,545문장이 르엘 220과 근접 중복(문자 bigram 자카드 ≥0.5). 르엘 평가에 쓰는 모델 학습 시 반드시 제거.
- 라이선스: HCX 파생 모델명은 "HyperCLOVA X"로 시작, Kanana 출력으로 학습한 모델 배포 시 "Kanana" 접두어.


## HCX 0.5B 보드 실측 (2026-12-14)
SFT v4, T=4 + 추측 검증, ATT uint8 + MLP int16 (0.59GB): TF 99.3%, 르엘 FP32 동일 194/220, 생성 8.03 tok/s, 입력 13.4 tok/s, 문장당 2.98s. Kanana m16(22.7s, TF 92.5%)보다 빠르고 정확 → 현재 최선 후보. 스크립트: M5_kanana/scripts/hcx/.
