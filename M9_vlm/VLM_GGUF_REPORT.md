# 월패드 온디바이스 VLM(사진 질문) — GGUF·CPU 정리 (2026-12-29)

Kanana-2-o 1.3B를 월패드(IHN_1300D_AI, T527) CPU에서 돌려 자유 대화와 사진 질문을 하는 데모 앱을 만들었다.
- 최종 형태: **GGUF 파일 하나(1.49GB, int8)** 와 **실행기 프로세스 하나(llama.cpp + 직접 짠 비전 계산)**
- 블록 분할 없음, NPU 안 씀, onnxruntime 안 씀

---

## 1. 요약

| 항목 | 내용 |
|---|---|
| 모델 | Kanana-2-o 1.3B (텍스트 LLM + 이미지 인코더, 오디오 부분은 뺌) |
| 파일 | `kanana_o_q8_0.gguf` 1.49GB, int8(Q8_0). 원본 체크포인트에서 바로 변환 |
| 실행 | 월패드 CPU 4코어, llama.cpp(1d113fe + 패치) |
| 사진 | 예시 사진 3장(COCO) 중 골라 음성·키보드로 질문 |
| 이미지 인코더 | 첫 사진 3.7초(불러오기 1.2 + 계산 2.5), 다음 사진 2.4초 |
| 사진 첫 질문 | TTFT 4.6~6.2초, 3.0~3.1 TPS |
| 같은 사진 다음 질문 | TTFT 1.7초, 3.0 TPS |
| 사진 없이 대화 | TTFT 1.0초, 3.2 TPS (64토큰 20.8초) |
| 메모리 | 실행기 실제 사용 1.37GB (+ 모델 파일 캐시 1.15GB, 회수 가능). 기기 남은 메모리 약 1.5GB |
| 저장공간 | /data 남은 공간 819MB |

---

## 2. 경위

1. **NPU(NB) 방식**: 블록 분할 NB로 VLM을 시도했다(데브킷).
   - 이미지 5.3초, TTFT 13.3초, 1.4 TPS, NPU 메모리 1.80GB로 한계(약 1.75GB)를 넘었다.
   - 원본과 같은 답 2/18.
2. **CPU GGUF 방식 (12-28~29)**: 같은 보드의 CPU로 llama.cpp를 돌렸다. NPU 포팅 전에 CPU 기준선을 먼저 잰다는 원칙에 따른 것이다.
3. **YaRN 누락 발견**
   - Kanana 텍스트 모델은 4층마다(3, 7, 11, …) full attention + YaRN(factor 40)이고, 나머지 층은 sliding window(1024)다.
   - 예전 변환(`kanana_text_as_qwen3.py`)은 이 둘을 빠뜨려서, 예전 GGUF·ONNX·"FP32 기준"이 모두 원본과 달랐다.
   - 진짜 FP32 기준(`M5_kanana/work/board/fp32ref_nosys.json`)으로 르엘 5문항을 다시 채점했다.

| 대상 | 원본과 같은 답 |
|---|---|
| 예전 GGUF F16 / int8 | 0/5 |
| 예전 기준(YaRN 없음) | 0/5 |
| NPU | 0/5 |
| 새 GGUF F16 | 5/5 |
| 새 GGUF int8 | PC 1/5, 월패드 3/5 |

4. **VLM v3 (12-29 오전)**
   - LLM = qwen3vl 구조 GGUF, 이미지 인코더 = ONNX int8(onnxruntime 1.32, 별도 프로세스).
   - 앱에 🖼 사진 질문 기능을 붙였다.
5. **v4**: 이미지 인코더도 GGUF로 만들었다. ggml로 직접 구현해서 LLM 실행기 안에서 계산한다.
6. **v5 (최종)**: 원본 체크포인트에서 텍스트와 이미지 인코더를 바로 변환해 **GGUF 파일 하나**로 만들었다.

---

## 3. 구조

```
[앱 Java]  사진 선택 → 224px PNG → pixel_values(196x1536) → cache/pv.f32
    │  stdin "V cache/pv.f32"
    ▼
[실행기 libcpuchat.so = cpu_chat.c, 프로세스 하나]
    ├ 이미지 인코더 (vis_gguf.h, ggml): model.gguf 의 v.* 텐서 → 임베딩 49x1280 (메모리에 계속 둠)
    └ LLM (llama.cpp qwen3vl): model.gguf 의 텍스트 텐서
         프롬프트의 이미지 토큰 49개 자리에 임베딩을 넣고 생성 → stdout "T id" … "E …"
```

### 3.1 이미지 임베딩과 KV 재사용
- 사진을 고를 때 인코더가 한 번 돌고, 임베딩 49×1280(약 250KB)은 실행기 메모리에 계속 남는다.
- 매 질문 프롬프트 맨 앞(첫 user 턴)에 사진 임베딩이 들어간다. 앞부분(사진 + 이전 대화)이 지난번과 같으면 KV를 그대로 쓰고 새 질문만 계산한다. 사전 입력 프롬프트를 캐시해 쓰는 방식과 같다.
  - 그래서 같은 사진의 다음 질문은 TTFT가 1.7초로 짧다.
- 다른 사진을 고르면 임베딩을 바꾸고 KV를 비운다. "사진 빼고 그냥 대화하기"를 누르면 사진 없는 프롬프트로 바뀐다.

### 3.2 프롬프트
```
<|im_start|>user\n<|vision_start|>(128017) <|image_pad|>(128020) x49 <|vision_end|>(128018) 질문 존댓말로 짧게 답해 주세요.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```
- 대화 기록은 Kanana chat.json 형식을 따른다(이전 답 뒤 `<|im_end|>\n`).

### 3.3 위치 번호 (mRoPE, Qwen3-VL과 같은 interleaved, 구간 [24,20,20])
- 텍스트 토큰: (p, p, p)
- 이미지 블록이 위치 p에서 시작할 때, 7×7 격자의 (행 r, 열 c) 토큰: (p, p+r, p+c)
- 이미지 뒤 텍스트는 p+7부터 이어진다(49가 아님).

### 3.4 이미지 전처리 (PC 기준과 오차 0 확인)
1. PC에서 미리 PIL BICUBIC으로 224×224로 줄여 PNG로 저장한다(`assets/vlm/home<k>_224.png`).
2. 값 = x/127.5 − 1
3. 시간축을 2번 복제한다.
4. Qwen2-VL 패치 순서로 나열한다: 행 = (bh, bw, mh, mw) 7×7×2×2, 열 = (채널 3, 시간 2, py 16, px 16) → [196, 1536]

---

## 4. 모델 변환

### 4.1 원본 → GGUF 하나 (`M9_vlm/gguf/kanana_o_gguf.py`)
```
PYTHONPATH=<llama.cpp>/gguf-py python3 kanana_o_gguf.py <kanana-2-o-1.3b 폴더> <토크나이저용 기존 GGUF> kanana_o_q8_0.gguf q8_0
```
- 원본 safetensors(BF16)를 numpy로 바로 읽는다(torch 불필요, PC 15초).
- 텍스트 `model.language_model.*` → llama.cpp qwen3vl 이름(`blk.N.attn_q` 등). 출력층은 임베딩과 공유라 따로 없다.
- 비전 `model.visual.*` → `v.*` 이름 + `kanana2o_vision.*` 하이퍼파라미터.
- 오디오 `model.audio_tower.*` 는 뺀다.
- 메타데이터
  - 텍스트: YaRN(factor 40, 원래 길이 4096), sliding_window 1024와 층별 패턴, mRoPE 구간 [24,20,20,0]
  - 토크나이저: 기존 텍스트 GGUF(convert_hf_to_gguf로 만든 것)에서 복사
- 양자화: 행렬은 Q8_0(32개마다 눈금), 정규화·bias·위치표는 f32.
- 검증: 텐서 579개(텍스트 354 + 비전 225)가 따로 만든 두 파일과 **바이트까지 같다**. md5 `b2fc4a2c092ccbe2817178c184d91875`.

이전 단계 스크립트(같은 결과를 두 파일로 냄):
- `kanana_gguf_vl.py`: qwen3 텍스트 GGUF → qwen3vl(YaRN·sliding 추가)
- `kanana_vis_gguf.py`: 비전만 GGUF (q8_0 116MB, f32 422MB)

### 4.2 llama.cpp 패치 (`M9_vlm/gguf/llama_qwen3vl_kanana.patch`, 기준 커밋 1d113fe)
1. `src/models/qwen3vl.cpp`
   - `qwen3vl.attention.sliding_window_pattern` + `sliding_window`를 읽는다.
   - SWA를 켠다(`swa_type=STANDARD`, sliding 층은 YaRN 없는 기본 RoPE).
   - `build_attn_inp_kv_iswa`를 사용한다.
2. `src/llama-model.cpp`
   - qwen3vl 구조이면 파일에 안 쓰는 텐서(v.*)가 있어도 로드한다(`done_getting_tensors(partial)`).

### 4.3 이미지 인코더를 ggml로 직접 구현 (`M9_vlm/gguf/vis_gguf.h`)
llama.cpp의 이미지 인코더 지원(mtmd)에는 Kanana 구조가 없어서 계산 그래프를 직접 짰다.

| 부분 | Kanana 비전 인코더 | ggml 구현 |
|---|---|---|
| 패치 임베딩 | Conv3d(3→512, 2×16×16) + bias | 행렬곱 [1536→512] + bias |
| 위치 | 48×48 학습 위치표를 격자에 bilinear(align_corners) 보간 | 불러올 때 C로 계산해서 더함 |
| 층 | 18층, 폭 512, RMSNorm 앞정규화 | 같음 |
| 어텐션 | 헤드 16(K/V 8, GQA), head 128, q/k RMSNorm | mul_mat 브로드캐스트(q 헤드 h → kv h/2) |
| RoPE | 2D (앞 32쌍 = 행, 다음 32쌍 = 열), theta 10000 | `ggml_rope_multi` vision 모드, 구간 [32,32,0,0] |
| full 층 | YaRN 배율 cos/sin ×1.369 | rope attn_factor 1.369 |
| sliding 층 | 창 1024 | 224px = 196 패치라 창 안에 다 들어감 (513 패치 이하만 허용) |
| 게이트 어텐션 | 출력 × sigmoid(gate_proj(x)) | 같음 |
| MLP | SwiGLU 768 | 같음 |
| 병합 | LayerNorm → 2×2 묶음(2048) → fc1 → GELU(erf) → fc2 → 1280 | 같음 |

- GGUF에서 `v.*` 텐서만 메모리로 읽는다(116MB). 그래서 `vis.gguf`든 단일 `model.gguf`든 된다.
- 단독 실행기 `vis_gguf.c`: `vis_gguf <gguf> <pv.f32> <out.f32> [스레드] [gh] [gw]`

---

## 5. 정확도

### 5.1 이미지 임베딩 (HF 원본 임베딩 대비 cos, 사진 6장)

| 인코더 | home1 | home2 | home3 | home4 | home5 | home6 |
|---|---|---|---|---|---|---|
| GGUF f32 (PC) | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 0.99995 | 1.00000 |
| GGUF int8 Q8_0 (PC) | 0.99852 | 0.99753 | 0.99533 | 0.99805 | 0.98366 | 0.99747 |
| ONNX int8 (PC, v3) | 0.99696 | 0.99371 | 0.99905 | 0.99675 | 0.98836 | 0.99503 |
| GGUF int8 Q8_0 (월패드) | 0.99772 | 0.99465 | 0.99873 | | | |

- f32는 원본과 사실상 같다 → 구현이 맞다.
- int8은 ONNX int8과 같은 수준이다.

### 5.2 답 (PC, LLM int8, greedy 64토큰, 18문항 = 사진 6장 × 3)
- 원본 인코더(f32)로 낸 답과 토큰까지 같은 답 수:
  - GGUF int8 인코더 7/18
  - ONNX int8 인코더 5/18
- 단일 GGUF 실행기로 낸 답 = 두 파일로 낸 답 (토큰·임베딩 바이트까지 같음)

### 5.3 월패드 앱에서 나온 답 (v5)

| 사진 | 질문 | 답 | 판정 |
|---|---|---|---|
| 2 주방 | 이 사람 지금 뭐 하고 있어? | 음, 주방에서 설거지하고 있어요. | 틀림 (요리 중). v3 ONNX는 "요리" |
| 2 주방 | 부엌에 뭐가 보여? | 하얀 수납장, 스테인리스 전자레인지, 싱크대, 조리대, 접시, 양념통 | 맞음 |
| 3 거실 | 여기는 어떤 방이야? | 거실이에요. 소파에 사람들이 앉아 있고, 테이블 위엔 노트북이 놓여 있어요. | 맞음 |
| 1 거실 게임 (v3) | 그 사람들 지금 뭐 하고 있어 | 거실 소파에 모여서 TV 보면서 같이 게임하고 있어요. | 맞음 |
| 1 (v3) | 무슨게임 | 사진만으로는 어떤 게임인지 딱 알기 어렵네요. | 적절 |
| 사진 없음 | 오늘 저녁 메뉴 추천해 줘 | 한식(김치찌개·된장찌개·불고기…) 등 목록 | 정상 |

- 설거지/요리 혼동은 18문항 측정의 Q5에서도 나왔고, NPU 버전도 같은 실수를 했다.

---

## 6. 속도·메모리

### 6.1 월패드 앱 버전별 (음성 앱 켬, CPU 4스레드)

| 항목 | v3 (LLM GGUF + ONNX 인코더 별도 프로세스) | v5 (GGUF 하나, 프로세스 하나) |
|---|---|---|
| 모델 파일 | model.gguf 1.38GB + vis_q8.onnx(.data) 115MB + onnxruntime 36MB | model.gguf 1.49GB |
| 이미지 인코더 | 4.7~4.9초 매번 (불러오기 ~3초 + 계산 1.7~1.9초) | 첫 사진 3.7초 (1.2 + 2.5), 다음 2.4초 (0 + 2.4) |
| 사진 첫 질문 TTFT | 4.4~5.0초 | 4.6~6.2초 |
| 같은 사진 다음 질문 TTFT | 1.6초 | 1.7초 |
| 생성 | 2.9~3.1 TPS | 3.0~3.1 TPS |
| 사진 없이 대화 | | TTFT 1.0초, 3.2 TPS |

- 인코더 계산 자체는 ggml(2.4~2.5초)이 onnxruntime(1.7~1.9초)보다 느리다.
- 불러오기가 없어져서 합계는 줄었다.
- 월패드 단독 측정 스레드별 계산 시간: 4스레드 2.3~2.4초, 6스레드 2.0초, 8스레드 3.2~9.6초(음성 앱과 겹쳐 불안정). 앱은 4스레드.

### 6.2 측정 스크립트 기준 (12-29 오전, `results/gguf/wallpad/`, v3 구성)
- 이미지 인코더 2.8초, TTFT 8.0초, 1.7 TPS, LLM RSS 1.42GB, 인코더 0.26GB
- 원본과 같은 답 6/18, 예시 Q1 총 29.4초
- 앱 화면(3.0 TPS)보다 낮은 이유는 측정 당시 기기 부하로 본다. A/B 측정에서 같은 실행 파일도 1.6~1.9 TPS로 흔들렸고, 음성 앱이 CPU 68~306%를 썼다(`results/gguf/wallpad_tps_ab/`).

### 6.3 메모리 (v5 실행기, 사진 질문 후)
- 익명 메모리 1.37GB: 재배열된 LLM 가중치 + 이미지 인코더 116MB + KV 등
- 파일 매핑 1.15GB: 모델 파일 페이지 캐시. 필요하면 시스템이 회수한다.
- 기기 전체: 사용 2.30/3.78GB, MemAvailable 약 1.5GB

---

## 7. 앱 (`M8_wallpad_demo/android`, com.hdclabs.llmchat, 디버그 서명)

### 사용법
- 자유 대화: "하이 원더" 또는 ⌨
- 사진 질문: 🖼 → 사진 1~3 → "사진을 봤어요 · 이미지 인코더 …초" → 질문
  - 사진 모드에서는 🖼 버튼이 보라색으로 켜진다.
- 🖼 → "사진 빼고 그냥 대화하기": 일반 대화로 돌아간다.
- HCX 모델에서 🖼를 누르면 "Kanana 모델에서만 돼요"라고 안내한다.

### 구현 포인트 (`MainActivity.java`, `DemoView.java`)
- 실행기 READY 줄의 `VIS=1`(모델 파일 안에 이미지 인코더 있음) → 🖼 활성화
- 사진 선택: Java에서 pixel_values를 만든다 → `V <pv.f32>` → `IMG ok 49 load <초> run <초>` 응답을 화면 메타에 표시
- 예전 방식 대비(fallback): `vis.gguf`가 있으면 그것을, `vis_q8.onnx`+`libonnxruntime.so`가 있으면 `libvisenc.so` 별도 프로세스를 쓴다.
- 사진 질문 답 제한 시간 45초, 일반 30초

### 실행기 약속 (`cpu_chat.c`)
- 시작: `READY V=<vocab> CTX=<ctx> PFX=0 T=1 PID=<pid> VIS=<0|1>`
- 입력 한 줄 = 프롬프트 토큰 id들 → 출력 `T id` … `E ngen sec passes accepted nprompt prompt_sec`
- `V <pv.f32>`: 사진 인코딩 + 등록. `I <emb.f32>`: 임베딩 파일 직접 등록
- SIGUSR1: 지금 토큰까지만 내고 끝낸다.

---

## 8. 설치·되돌리기 (Mac, 월패드 USB 연결)

| 작업 | 명령 |
|---|---|
| VLM 앱 v5 설치 | `cd ~/llmdemo/vlm && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_install_vlm_app.sh` |
| 12-24 데모 앱으로 되돌리기 | `cd ~/llmdemo && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_restore_1224_app.sh` |

- 설치 스크립트
  1. 기존 APK를 `~/llmdemo/backup_apks/`에 백업한다.
  2. 파일을 md5로 비교해 다른 것만 올린다(`chat.json`, `tok.txt`, `model.gguf`).
  3. 예전 인코더 파일(vis.gguf, vis_q8.*, onnxruntime 링크)을 지운다.
  4. APK를 설치한다.
- 필요한 파일(Mac `~/llmdemo/vlm/`): `llmchat_vlm5.apk`, `kanana_o_q8_0.gguf`, `chat.json`, `tok.txt`
- 기기 `/data/local/tmp/kanana_cpu/` = `model.gguf`(1.49GB, md5 b2fc4a2c…), `chat.json`, `tok.txt`
- 자세한 문제 해결: `M8_wallpad_demo/INSTALL_VLM.md`

---

## 9. 겪은 문제와 해결

| 문제 | 원인 | 해결 |
|---|---|---|
| Kanana 답이 원본과 다름 (0/5) | 예전 변환에서 YaRN·sliding window 누락 | qwen3vl GGUF + llama.cpp 패치 → F16 5/5 |
| `GGML_ASSERT(!hparams.is_swa_any())` | qwen3vl 그래프에 iSWA KV 경로 없음 | qwen3vl.cpp에 iSWA 추가 |
| `INSTALL_FAILED_INSUFFICIENT_STORAGE` | /data 여유 부족(약 0.8GB) | `pm trim-caches`, 안 쓰는 측정 파일 삭제 |
| "not accessible for the namespace" | onnxruntime을 /data 밖(/treadahead)으로 옮김 | /data 안에 둠 (v5에서는 onnxruntime 자체가 없음) |
| "External data path escapes model directory" | vis_q8.onnx.data를 다른 파티션 링크로 둠 | 같은 폴더에 실제 파일 (v5에서는 해당 없음) |
| Mac adb "Operation not permitted" | Mac adb가 `~/` 아래 일부 파일을 못 엶 | 스크립트가 /tmp로 복사해서 push·install |
| llama.cpp "wrong number of tensors" (단일 GGUF) | 파일에 텍스트 외 텐서(v.*)가 있음 | qwen3vl이면 partial load 허용하는 패치 |
| adb가 자주 끊김 | 월패드 USB | 케이블을 다시 꽂고 재실행 (스크립트는 md5로 건너뜀) |

---

## 10. 한계·다음 할 일
- 사진은 앱에 넣은 예시 3장뿐이다(카메라 없음). 224px 고정이고, 513 패치 이하만 된다.
- 설거지/요리 혼동처럼 세부 동작을 틀리는 경우가 있다. int8 인코더 오차인지 모델 한계인지 f32 인코더로 확인해 보면 된다(f32 GGUF 422MB 있음).
- 예시 사진 임베딩은 고정이라 미리 계산해 두면 인코더 시간을 0초로 만들 수 있다(아직 안 함).
- ggml 인코더 계산(2.4초)이 onnxruntime(1.7초)보다 느리다. 스레드·연산 최적화 여지가 있다.
- SELinux Enforcing 월패드와 빈 월패드에 새로 설치하는 경우는 아직 확인하지 않았다.

---

## 11. 파일 위치

| 무엇 | 위치 |
|---|---|
| 변환 스크립트 | `M9_vlm/gguf/kanana_o_gguf.py` (최종), `kanana_gguf_vl.py`, `kanana_vis_gguf.py` |
| llama.cpp 패치 | `M9_vlm/gguf/llama_qwen3vl_kanana.patch` (기준 1d113fe) |
| 이미지 인코더 구현 | `M9_vlm/gguf/vis_gguf.h`, 단독 실행기 `vis_gguf.c` |
| 앱 실행기 | `M8_wallpad_demo/cpu_bench/cpu_chat.c` → `jniLibs/arm64-v8a/libcpuchat.so` |
| 앱 | `M8_wallpad_demo/android/` (Windows 빌드: `AndroidStudioProjects/t527_llm_chat`) |
| 측정 결과 | `M9_vlm/results/gguf/` (PC 18문항, 월패드 로그, TPS A/B) |
| 설명 문서 | `M9_vlm/VLM_STRUCTURE.md`, `M9_vlm/gguf/README.md`, `M8_wallpad_demo/README.md`, `M8_wallpad_demo/INSTALL_VLM.md` |
| 화면 캡처 | `M8_wallpad_demo/screenshot_vlm_v5.png`, `screenshot_chat_v5.png`, `screenshot_vlm.png`(v3) |
| 모델 파일 (깃 제외) | PC `M9_vlm/gguf/kanana_o_q8_0.gguf`, Mac `~/llmdemo/vlm/kanana_o_q8_0.gguf` |
| 예전 버전 모델 (깃 제외) | PC `M9_vlm/gguf/kanana_vl_q8_0.gguf`, `M9_vlm/work/vis_gguf/kanana_vis_{q8_0,f32}.gguf`, `M9_vlm/work/vis_cpu/vis_q8.onnx(.data)` |
| 원래 Kanana 텍스트 GGUF (12-24 앱용) | Mac `~/llmdemo/kanana_q8_0.gguf` (md5 56e0a2e3…) |
| 백업 APK | Mac `~/llmdemo/backup_apks/`, 12-24 앱 `~/llmdemo/llmchat_demo.apk` |
| 깃 | nsbb/t527-llm, 커밋 03617cf(v3) → 4fdf27b(v4) → df37c94(v5) |
