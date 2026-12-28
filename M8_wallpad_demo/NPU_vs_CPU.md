# 월패드 NPU vs CPU 비교 (2026-12-24)

## 0-1. 단일 모델 ONNX 추가 (12/28, 파인튜닝 제외)

| 모델 | 방식 | 구조 | 파일 형식 | 양자화 (어텐션 / MLP) | 실제 계산 | 저장 용량 | 메모리 (프로세스 RAM + NPU) | TTFT | 생성 TPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HCX SEED 0.5B | NPU 분할 | 블록 분할 | NB | uint8 / int16 | NPU 정수 | 786MB | 351MB + 574MB = 0.93GB | 1.06초 | 4.5 |
| HCX SEED 0.5B | CPU-NB블록 | 블록 분할 | ONNX | uint8 / int16 | float32 | 721MB | 1.78GB | 13.4초 | 0.34 |
| HCX SEED 0.5B | CPU int8 | 단일 모델 | GGUF | int8 / int8 | int8 정수 | 606MB | 0.78GB | 0.51초 | 4.7 |
| HCX SEED 0.5B | CPU F16 | 단일 모델 | GGUF | float16 / float16 | 실수 | 1,137MB | 1.17GB | 2.65초 | 2.6 |
| HCX SEED 0.5B | CPU ONNX int8 | 단일 모델 | ONNX | int8 / int8 (32개마다 눈금) | int8 정수 | 864MB | 0.99GB | 0.78초 | 2.7 |
| HCX SEED 0.5B | CPU ONNX int8 동적 | 단일 모델 | ONNX | int8 / int8 (채널마다 눈금, 입력은 텐서당 1개) | int8 정수 | 796MB | 0.72GB | 0.65초 | 2.6 |
| Kanana-2-o 1.3B | NPU 분할 | 블록 분할 | NB | uint8 (4층 int16) / int16 | NPU 정수 | 약 1.7GB | 515MB + 1,460MB = 1.97GB | 4.1초 | 1.1 |
| Kanana-2-o 1.3B | CPU-NB블록 | 블록 분할 | ONNX | uint8 (4층 int16) / int16 | float32 | 1.8GB | RAM 부족으로 실행 불가 | - | - |
| Kanana-2-o 1.3B | CPU int8 | 단일 모델 | GGUF | int8 / int8 | int8 정수 | 1,378MB | 1.42GB | 1.60초 | 2.2 |
| Kanana-2-o 1.3B | CPU F16 | 단일 모델 | GGUF | float16 / float16 | 실수 | 2,589MB | 2.57GB | 9.07초 | 0.97 |
| Kanana-2-o 1.3B | CPU ONNX int8 | 단일 모델 | ONNX | int8 / int8 (32개마다 눈금) | int8 정수 | 1.78GB | 2.08GB | 1.90초 | 1.5 |
| Kanana-2-o 1.3B | CPU ONNX int8 동적 | 단일 모델 | ONNX | int8 / int8 (채널마다 눈금, 입력은 텐서당 1개) | int8 정수 | 1.62GB | 1.46GB | 1.25초 | 1.7 |

- CPU int8 / CPU F16 = llama.cpp(GGUF). CPU ONNX = onnxruntime 1.32. 모두 CPU 4스레드, 월패드, 르엘 질문 5개 평균.
- CPU ONNX int8 동적은 빠르지만 답이 크게 틀어짐 (원본과 같은 답 HCX 0/5, Kanana 0/5). MLP 마지막 행렬곱 입력의 큰 값 때문에 입력을 텐서당 눈금 1개로 양자화하면 손실이 큼.
- CPU ONNX int8(32개마다 눈금)의 원본과 같은 답: HCX 2/5, Kanana 3/5 (GGUF int8: HCX 2/5, Kanana 4/5).
- ONNX 용량이 GGUF보다 큰 이유: 임베딩을 fp16으로 따로 두고 lm_head를 int8로 한 벌 더 둠 (GGUF는 둘을 8비트 하나로 같이 씀).
- ONNX 8비트를 실수로 계산하는 설정(accuracy_level 0)은 월패드에서 5분 넘게 첫 토큰이 안 나와 중단.

- 코드: `onnx_full/` (export_full.py, quant_nbits.py, quant_int8.py, ort_full.c, mac_oxf.sh). 결과 원본: `onnx_full/run/`

## 0. 전체 정리표 (파인튜닝 제외)

#### 방식 구분

| 번호 | 방식 | 구조 | 파일 형식 | 실행기 | 계산 장치 | 양자화 | 실제 계산 | 추측 검증 (4토큰 일괄) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | NPU 분할 | 블록 분할 (층마다 어텐션 1 + MLP 1) | NB | kanana_runner | NPU | 어텐션 uint8 / MLP int16 (텐서당 눈금 1개) | 정수 (NPU) | 켬 |
| 2-a | CPU Q8_0 | 단일 모델 | GGUF | llama.cpp | CPU 4스레드 | 8비트 Q8_0 (int8, 32개마다 fp16 눈금) | int8 정수 내적 | 끔 |
| 2-b | CPU F16 | 단일 모델 | GGUF | llama.cpp | CPU 4스레드 | 없음 (float16) | f16/f32 실수 | 끔 |
| 3 | CPU-NB양자화 | 블록 분할 (1번과 같음) | ONNX (QDQ) | kanana_runner + onnxruntime 1.22 | CPU 4스레드 | 1번 NB와 같은 표 (어텐션 uint8 / MLP int16) | float32 (값만 uint8/int16로 맞춤) | 켬 |

- Kanana 1번·3번은 어텐션 32개 중 4개(9·12·30·31층)가 int16, 나머지 28개는 uint8.
- 블록 밖(잔차, RMSNorm, lm_head)은 1번·3번 모두 같은 실행기 코드로 CPU에서 계산.

#### 결과 (월패드, 르엘 질문 5개 평균, 음성 앱 켬)

| 모델 | 번호 | 방식 | 파일 형식 | 양자화 | 저장 용량 | 메모리 (프로세스 RAM + NPU) | TTFT | 생성 TPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HCX SEED 0.5B | 1 | NPU 분할 | NB 48개 | uint8 / int16 | 786MB | 351MB + 574MB = 0.93GB | 1.06초 | 4.5 |
| HCX SEED 0.5B | 2-a | CPU Q8_0 | GGUF 1개 | int8 (Q8_0) | 606MB | 0.78GB | 0.51초 | 4.7 |
| HCX SEED 0.5B | 2-b | CPU F16 | GGUF 1개 | float16 | 1,137MB | 1.17GB | 2.65초 | 2.6 |
| HCX SEED 0.5B | 3 | CPU-NB양자화 | ONNX 48개 | uint8 / int16 | 721MB | 1.78GB | 13.4초 | 0.34 |
| Kanana-2-o 1.3B | 1 | NPU 분할 | NB 64개 | uint8 (4층 int16) / int16 | 약 1.7GB | 515MB + 1,460MB = 1.97GB | 4.1초 | 1.1 |
| Kanana-2-o 1.3B | 2-a | CPU Q8_0 | GGUF 1개 | int8 (Q8_0) | 1,378MB | 1.42GB | 1.60초 | 2.2 |
| Kanana-2-o 1.3B | 2-b | CPU F16 | GGUF 1개 | float16 | 2,589MB | 2.57GB | 9.07초 | 0.97 |
| Kanana-2-o 1.3B | 3 | CPU-NB양자화 | ONNX 64개 | uint8 (4층 int16) / int16 | 1.8GB | 월패드 RAM 부족으로 재부팅 (PC에서 3.65GB) | - (PC 23.7초) | - (PC 0.2) |

- 3번 속도는 참고용: onnxruntime이 정수 계산을 안 하고 float32로 풀어서 계산함.
- Kanana 3번 괄호 값은 PC(x86, 8스레드)에서 잰 값이라 월패드와 비교 불가.
- 안 한 것: 원본 FP32 블록 ONNX를 CPU로 끝까지 돌린 측정, 블록 분할 GGUF. (단일 모델 ONNX는 12/28에 측정, 0-1절)

## 측정 조건
- **기기**: 월패드 IHN_1300D_AI (T527, Cortex-A55 8코어 1.8GHz, RAM 4GB, NPU VIP9000 약 2 TOPS, /data 4.7GB). 음성 앱(웨이크워드·STT)을 켜 둔 상태, 즉 실제 데모 조건에서 쟀습니다.
- **입력**: 르엘 질문 앞 5개를 같은 토큰 id로 넣었습니다. greedy, 답은 최대 64토큰입니다.
- **방식**

| 방식 | 내용 |
|---|---|
| NPU 분할 | 층마다 어텐션/MLP NB로 나눔. 어텐션 uint8(텐서당 눈금 1개), MLP int16. Kanana는 4개 층 어텐션도 int16. 4토큰 일괄 + 추측 검증. 실행기 `kanana_runner11` |
| CPU Q8_0 | llama.cpp 단일 모델, 8비트(32개마다 눈금), 4스레드, 추측 없음. 실행기 `cpu_ids` |
| CPU F16 | llama.cpp 단일 모델, 16비트 실수, 4스레드 |
| CPU-NB양자화 | NB와 똑같은 블록 분할·양자화(어텐션 uint8 / MLP int16)를 CPU(onnxruntime)로 실행 |

## 1. 벤치 (5문항 평균)

| 모델 | 방식 | 저장 용량 | 메모리 (프로세스 RAM + NPU) | TTFT | 생성 TPS |
| --- | --- | --- | --- | --- | --- |
| HCX SEED 0.5B 기본 | NPU 분할 | 786MB | 351MB + 574MB = 0.93GB | 1.06초 | 4.5 |
| HCX SEED 0.5B 기본 | CPU Q8_0 | 606MB | 0.78GB | 0.51초 | 4.7 |
| HCX SEED 0.5B 기본 | CPU F16 | 1,137MB | 1.17GB | 2.65초 | 2.6 |
| HCX SEED 0.5B 기본 | CPU-NB양자화 | 721MB | 1.78GB | 13.4초 | 0.34 |
| HCX SEED 0.5B 파인튜닝 | NPU 분할 | 약 0.8GB | 0.93GB | 1.08초 | 7.2 (추측 효과, 끄면 약 3.9) |
| HCX SEED 0.5B 파인튜닝 | CPU Q8_0 | 606MB | 0.78GB | 0.49초 | 4.9 |
| HCX SEED 0.5B 파인튜닝 | CPU F16 | 1,137MB | 1.17GB | 2.43초 | 2.5 |
| HCX SEED 0.5B 파인튜닝 | CPU-NB양자화 | 721MB | 1.78GB | 11.9초 | 0.76 |
| Kanana-2-o 1.3B | NPU 분할 | 약 1.7GB | 515MB + 1,460MB = 1.97GB | 4.1초 | 1.1 |
| Kanana-2-o 1.3B | CPU Q8_0 | 1,378MB | 1.42GB | 1.60초 | 2.2 |
| Kanana-2-o 1.3B | CPU F16 | 2,589MB | 2.57GB | 9.07초 | 0.97 |
| Kanana-2-o 1.3B | CPU-NB양자화 | 약 1.6GB | 월패드: RAM 부족으로 재부팅 (PC에서 3.65GB) | — | — |

- 파인튜닝 NPU의 7.2 TPS는 정해진 꼴의 답에서 추측 검증이 잘 맞아서 나온 값입니다. 추측을 끈 값(약 3.9)은 12/17 데브킷에서 잰 것입니다.
- CPU F16 (12/24 오후): 파일을 mmap 으로 읽었다(Kanana). 메이저 폴트 66회라 디스크 반복 읽기는 없었다. HCX 파인튜닝 F16 은 파일을 RAM 으로 읽음.
- CPU-NB양자화 (12/24 오후)
  - 만든 법: 배포한 NB를 만들 때 쓴 블록 ONNX와 Acuity 양자화 표(.quantize)를 그대로 씀. 가중치와 중간값마다 같은 scale/zero_point로 양자화→역양자화(QDQ)를 넣었음.
    - 스크립트: `M5_kanana/scripts/make_qdq_block.py`, `make_qdq_all.sh`
    - 실행기: `kanana_runner.c -DKORT` + `vip_ort.c`. NPU 호출 자리만 onnxruntime 1.22(안드로이드 공식 AAR)로 바꾸고 4토큰 일괄·추측 검증·KV는 그대로 둠.
  - **속도는 참고용입니다.** onnxruntime은 QDQ를 연산마다 "정수→실수 풀기→실수 계산→다시 양자화"로 돌립니다. 그래서 정수 계산 속도가 아니고, 블록 48개 한 번 지나는 데 3.7~4.4초 걸렸습니다. KV 캐시도 호출마다 실수로 풀어 넣습니다.
  - Kanana는 월패드에서 블록 64개 로드(27.7초)까지는 됐습니다. 그런데 첫 질문 중에 기기가 재부팅됐습니다. PC에서 같은 실행기의 RAM이 3.65GB라 월패드 RAM(3.78GB)을 넘습니다. 그래서 정확도는 PC(x86, docker)에서 같은 실행기로 쟀습니다.
  - Acuity 시뮬레이션(pegasus inference)과 블록 단위 대조는 하지 않았습니다. 대신 답 문장을 FP32·NPU 답과 비교했습니다. 블록 하나는 실제 입력(L05a)으로 FP32와 비교해 cos 0.998 이상을 확인했습니다.
- **CPU-NB양자화로 알 수 있는 것**: NPU 답이 틀어진 게 양자화 방식 탓인지 NPU 실행 탓인지

| 모델 | NPU 분할 vs 원본 (앞부분 일치 토큰) | CPU-NB양자화 vs 원본 | 해석 |
|---|---|---|---|
| HCX 기본 | 0/5 (22, 2, 15, 14, 24) | 1/5 (3, 2, 끝까지, 12, 13) | 비슷하게 틀어짐 → 주로 **양자화 방식 탓** |
| HCX 파인튜닝 | 4/5 | 4/5 | 같음 → 양자화 방식으로 설명됨 |
| Kanana | 0/5 (0, 0, 1, 13, 3) | 0/5 (13, 0, 14, 13, 3) | NPU가 첫 토큰부터 더 틀어짐 → 양자화 방식 말고도 **NPU 실행 쪽 손실이 더 있음** (원인 미확인) |

  - CPU-NB양자화와 NPU 답이 토큰까지 같지는 않습니다. 같은 양자화 표를 썼어도 반올림 순서, 내부 누적 정밀도, Acuity가 합친 연산의 내부 계산이 다르기 때문입니다.
  - Kanana 블록에는 Acuity가 끼워 넣은 transpose 사본(`acuity_mark_perm`) 4개가 있습니다. 이 중 하나는 범위가 0부터 시작합니다(음수 잘림). 이것이 NPU에서 실제로 값을 자르는지는 확인하지 못했습니다. 처음 변환 때는 이 범위를 원래 곱셈 출력에 잘못 붙여 답이 완전히 깨졌고, 고친 뒤 다시 쟀습니다.
- 질문별 답 문장: `cpu_bench/run/answers.md`

## 2. 데모 앱 화면 실측 (질문 2개)
질문은 "오늘 새로운 알림 있어?", "거실 불 꺼 줘"입니다.
- CPU 모델: 이전 대화와 겹치는 앞부분을 재사용하고, 모델을 올릴 때 예열합니다.
- 메모리: 앱 화면의 전체 RAM 사용량입니다(기기 전체, 3.78GB 중).

| 모델 | TTFT | 생성 TPS | "거실 불 꺼 줘" 총 시간 / 답 | 메모리 |
|---|---|---|---|---|
| HCX NPU | 1.0~1.1초 | 4.1~4.9 | 2.7초 / "거실에 불을 **켜**주세요." (틀림) | 1.87GB (NPU 0.73GB 포함) |
| HCX CPU Q8_0 | 0.4초 | 6.4~6.6 | 1.6초 / "거실에 불을 꺼 주세요." | 1.62GB |
| Kanana CPU Q8_0 | 1.0~1.4초 | 3.2~3.3 | 8.0초 / "거실 불을 꺼드릴게요. (실제 조작이 필요하다면…)" | 2.17GB |

## 3. 왜 이렇게 나오나 (요약)
- **생성 속도는 메모리 읽기 속도가 정합니다.** 토큰 하나를 만들 때마다 가중치를 한 번씩 다 읽어야 하고, NPU와 CPU는 같은 DRAM을 씁니다.
  - 실효 대역폭: HCX NPU 약 2.4GB/s, CPU 약 2.7GB/s. Kanana NPU 약 1.5GB/s, CPU 약 3.0GB/s.
- **NPU가 손해 보는 이유**
  - MLP가 int16이라 읽을 바이트가 2배입니다.
  - 한 번 지나갈 때 NB 호출이 48~64회이고, 호출마다 오버헤드가 있습니다.
- **정확도 차이**
  - NPU uint8: 텐서 전체에 눈금이 1개라 이상치(큰 값)에 약합니다.
  - CPU Q8_0: 32개마다 눈금이 있고, 정규화·softmax는 실수로 계산합니다.
  - CPU F16: 1.8배 느리지만 원본과 똑같습니다.
