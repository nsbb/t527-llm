# 월패드 NPU(층별 분할 NB) vs CPU(llama.cpp 통짜) — 2026-12-24

- 장소: 월패드 IHN_1300D_AI (T527, RAM 4GB). 음성 앱이 켜진 상태(실제 데모 조건).
- 입력: 르엘 질문 앞 5개를 같은 토큰 id 그대로 사용. greedy, 답은 최대 64토큰.
- NPU: `kanana_runner11`. 층별 NB(어텐션 uint8, MLP int16), 4토큰 일괄 처리, 추측 검증(prompt lookup) 켬.
- CPU: `cpu_ids.c`(llama.cpp, 4스레드, 추측 없음). 모델은 RAM 디스크에 올리고, 읽어 들인 뒤 파일을 지움.
- 원본: PC FP32(transformers), 같은 토큰 id. "같은 답"은 5개 중 토큰까지 똑같은 답의 수.

| 모델 | 방식 | TTFT 평균 | 생성 TPS 평균 | 메모리 (프로세스 RAM + NPU) | 원본과 같은 답 |
|---|---|---|---|---|---|
| HCX 기본 | NPU 분할 | 1.06초 | 4.5 | 351MB + 574MB = 0.93GB | 0/5 |
| HCX 기본 | CPU Q8_0 | **0.51초** | **4.7** | 0.78GB | 2/5 |
| HCX 기본 | CPU F16 | 2.65초 | 2.6 | 1.17GB | **5/5** |
| HCX 파인튜닝 | NPU 분할 | 1.08초 | **7.2** (추측 효과) | 0.93GB | 4/5 |
| HCX 파인튜닝 | CPU Q8_0 | **0.49초** | 4.9 | 0.78GB | 4/5 |
| Kanana | NPU 분할 | 4.1초 | 1.1 | 515MB + 1,460MB = 1.97GB | 0/5 |
| Kanana | CPU Q8_0 | **1.60초** | **2.2** | **1.42GB** | **4/5** |

- 파인튜닝 NPU의 7.2 TPS는 정형 답에서 추측 검증이 잘 맞아서 나온 값입니다(추측을 끄면 약 3.9 TPS, 12/17 데브킷 측정). CPU 쪽에는 아직 추측을 넣지 않았습니다.
- 질문별 답 문장: `run/answers.md`
- 아직 재지 않은 것: CPU로 LLM을 돌릴 때 음성 앱(STT)이 얼마나 느려지는지, CPU 2·6스레드, Q4_0, CPU + 추측 검증, CPU 분할(층별) 구성.

## 재현
- GGUF 변환: `kanana_text_as_qwen3.py`(Kanana 텍스트 디코더 → Qwen3 형식) + llama.cpp `convert_hf_to_gguf.py`. HCX는 토크나이저 해시가 미등록이라 pre-tokenizer를 default로 처리했고, 토큰 id를 직접 넣으므로 결과에는 영향이 없습니다.
- 빌드(Mac, NDK 27): llama.cpp를 `-DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod`로 빌드하고, `cpu_ids.c`를 libllama.a에 링크합니다.
- 원본 답: `fp32_ids.py`. 비교표: `compare.py`
