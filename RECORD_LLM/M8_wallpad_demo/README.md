# T527 월패드 온디바이스 LLM 데모

월패드(IHN_1300D_AI, Allwinner T527 NPU, RAM 4GB) 한 대에서 LLM이 돌아갑니다. 인터넷과 서버는 쓰지 않습니다.
"하이 원더"라고 부르거나 터치로 질문하면, 월패드 NPU에서 LLM이 답을 만듭니다.

| 모델 | 양자화 (NPU) | 월패드 실측 |
|---|---|---|
| HCX SEED 0.5B | 어텐션 uint8 · MLP int16 | TTFT 0.7~1.1초, 5~6.6 TPS |
| HCX SEED 0.5B 파인튜닝 v6b (상식 보존) | 같음 | "거실 불 켜줘" TTFT 1.1초·총 2.3초, "대한민국의 수도는" → 서울 (총 2.5초) |
| Kanana-2-o 1.3B | 같음 | TTFT 2.6~5초, 1.2~1.3 TPS |

모델 가중치(`*.nb`, `host.bin`)와 토크나이저(`tok.txt`)는 저장소에 넣지 않았습니다. 이들 파일을 만드는 과정은 이 저장소의 M5_kanana, M6_candidates에 있습니다.

![데모 화면](screenshot_demo.png)

## 구성

| 경로 | 내용 |
|---|---|
| `android/` | 데모 앱 `com.hdclabs.llmchat` 안드로이드 스튜디오 프로젝트 전체 (M7 채팅 앱을 데모용으로 바꾼 것, jniLibs 포함) |
| `../M5_kanana/scripts/board/kanana_runner.c` | NPU LLM 실행기 소스. 앱에는 `libkrunner.so`라는 이름으로 넣는다 |
| `wallpad/` | 월패드 부팅 서비스와 저장공간 스크립트 |
| `mac/` | 월패드에 USB로 연결한 Mac에서 쓰는 스크립트와 운영 README |
| `models/<폴더>/` | 모델별 `chat.json`(프롬프트 형식)과 `blocks.txt`(NB 블록 구성) |

### 앱 (`android/`)
- **`DemoView.java`**: 어두운 원더 스타일 화면.
  - 웨이크 시 띵 소리 + 테두리 반짝임
  - 큰 글씨 말풍선
  - CPU·NPU·RAM 그래프
  - 모델 선택 창
  - ⚙ 길게 누르기 → 디버그 화면
- **`MainActivity.java`**: 실행기를 자식 프로세스로 띄운다(`KCHAT=1`).
  - stdin으로 토큰 id를 보내고, stdout으로 `T id`/`E ...`를 받는다.
  - 음성 이벤트는 `127.0.0.1:7788`로 받는다. 부팅 서비스가 보낸다.
  - 생성을 멈출 때: 하이원더, 🎤 버튼, 또는 질문을 보내고 30초가 지나면 실행기에 `SIGUSR1`을 보낸다.
  - 모델을 바꿀 때: 음성 앱 끄기 → 모델 로드 → 음성 앱 켜기. NPU 메모리 한계가 약 1.75GB이기 때문이다.
  - 로드가 139로 실패하면(NPU 메모리 조각화) `127.0.0.1:7789`로 재부팅을 요청한다. 재부팅은 1회까지.
- `app/src/main/jniLibs/arm64-v8a/` (저장소에 포함):
  - `libkrunner.so`: `runner/`를 빌드한 결과 (kanana_runner10)
  - `libVIPlite.so`, `libVIPuser.so`: 보드의 `/vendor/lib64`에서 복사

```bash
CL=<NDK>/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe
$CL --target=aarch64-linux-android29 -O3 -march=armv8.2-a+fp16+dotprod -Iinc M5_kanana/scripts/board/kanana_runner.c \
    -o libkrunner.so -Llib -lVIPlite -lVIPuser -lm      # inc/: VIPLite v1.13 헤더, lib/: 보드 /vendor/lib64 의 so
```

### 월패드 (`wallpad/`)
- **`llmdemo.rc`**: `/system/etc/init/`에 둔다(`adb root; adb remount`).
  - `on boot`에서 `vendor.audio.output.active.mic=DMIC`를 설정한다. 이 값이 없으면 디지털 마이크 입력이 거의 0이 된다.
  - 부팅이 끝나면 `llmdemo_boot.sh`를 root로 실행한다.
- **`llmdemo_boot.sh`**:
  - zram 보조 파일(1GB)을 해제한다.
  - 음성 앱 로그(웨이크워드·VAD·STT)를 앱으로 넘긴다. 앱이 직접 logcat을 읽으면 Android 13의 로그 접근 허용 창이 매번 뜨기 때문이다.
  - 재부팅 요청을 기다린다.
- **`offload_kanana.sh`**: `/data`가 모자랄 때 NB 일부를 빈 파티션(`/treadahead`, `/Reserve0`)으로 옮기고 심볼릭 링크로 연결한다.

### 음성
기존 음성 앱 `com.hdclabs.ondevice.voice`(웨이크워드 → VAD → Conformer STT)를 그대로 쓴다. 이 저장소에는 포함하지 않았다.

운영 방법(설치, 원상복구, 모델 교체, 주의사항)은 `mac/README.md`에 있다.

## 12-24 NPU/CPU 비교판 (모델 3개)
- 앱 모델 목록: ① HCX SEED 0.5B **NPU**(uint8/int16, `/data/local/tmp/hcxorig_pf4`) ② HCX SEED 0.5B **CPU**(Q8_0, `hcxorig_cpu/model.gguf`) ③ Kanana-2-o 1.3B **CPU**(Q8_0, `kanana_cpu/model.gguf`)
- 지움: HCX 파인튜닝 NB(hcx6b_pf4, /mnt/scratch 일부 포함), Kanana NPU NB(kanana_pf4_nosys, /treadahead·/Reserve0 일부 포함). /data 여유 약 0.6GB
- CPU 실행기 `cpu_bench/cpu_chat.c` (llama.cpp, CPU 전용 빌드) → APK 안 `libcpuchat.so`. NPU 실행기와 같은 stdin/stdout 약속(READY/T/E/X, SIGUSR1 중단)
  - 이전 대화와 같은 앞부분 KV 재사용, 로드 때 예열(첫 질문 TTFT에 파일 읽기 안 섞이게)
  - env: KTH 스레드(기본 4), KCTX 문맥(기본 512), KEOS 끝 토큰
- CPU 폴더 = chat.json + tok.txt(NPU 폴더와 같은 파일) + model.gguf
- 앱 화면 실측(음성 앱 켠 상태, 2문항): HCX NPU TTFT 1.0~1.1초·4.1~4.9 TPS / HCX CPU 0.4초·6.4~6.6 TPS / Kanana CPU 1.0~1.4초·3.2~3.3 TPS

## 12-29 사진 질문 (VLM) 추가

![사진 질문 화면](screenshot_vlm.png)

- 구조: 이미지 인코더 = 단일 ONNX int8 (onnxruntime, CPU) / LLM = 단일 GGUF int8 Q8_0 (llama.cpp, CPU). 블록 분할·NPU 아님
- 🖼 버튼 → 예시 사진 3장(COCO, `assets/vlm/`) 중 하나 → 월패드 CPU에서 이미지 인코더 → 그 사진에 대해 음성·키보드로 질문. Kanana에서만 켜짐
- 이미지 처리: `assets/vlm/home<k>_224.png`(PC에서 bicubic 224로 줄인 것) → Java에서 pixel_values(196x1536, Qwen2-VL 패치 순서, PC와 오차 0) → `libvisenc.so`(`M9_vlm/gguf/vis_enc.c`, onnxruntime 1.32) → 임베딩 49x1280 → 실행기에 `I <파일>`
- 실행기 `cpu_bench/cpu_chat.c`: 이미지 토큰(128020) 자리에 임베딩, 위치는 Kanana mRoPE 규칙 (PC에서 `vlm_gguf`와 토큰까지 같음). 같은 사진의 다음 질문은 사진 부분 KV를 재사용 (TTFT 5.0초 → 1.6초)
- 프롬프트: `<|im_start|>user\n<|vision_start|><|image_pad|>x49<|vision_end|>질문 존댓말로 짧게 답해 주세요.<|im_end|>...`
- 월패드 파일 (`/data/local/tmp/kanana_cpu/`): `model.gguf` = `M9_vlm/gguf/kanana_vl_q8_0.gguf`(qwen3vl 구조, YaRN 포함, md5 92c58c9b…), `vis_q8.onnx(.data)` 115MB, `libonnxruntime.so` → `../ortlib132/` 링크 (APK에 넣지 않음. SELinux Permissive라 앱이 읽을 수 있음)
- 설치 방법 문서: [INSTALL_VLM.md](INSTALL_VLM.md)
- 설치: Mac에서 `cd ~/llmdemo/vlm && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_install_vlm_app.sh` 한 줄 (스크립트 `M9_vlm/gguf/wallpad_install_vlm_app.sh`). 기존 APK 백업 → 파일별 md5 비교해 다른 것만 올림 → APK 설치. 빈 월패드에도 됨
- 저장공간이 빠듯해 `pm trim-caches` 후 설치됨 (/data 여유 약 0.8GB)
- 월패드 실측(앱 화면): 사진 첫 질문 TTFT 5.0초·3.1 TPS, 같은 사진 다음 질문 TTFT 1.6초·3.0~3.1 TPS
- 12-29 15:10 사진을 3장(home1~3)으로 줄임. 공간 확보로 측정용 파일(ortlib 1.22, cpu_ids 등)을 지움
  - 주의: `libonnxruntime.so`는 /data 안에 둬야 함 (`/treadahead`로 옮기면 링커가 막음: "not accessible for the namespace")
  - 주의: `vis_q8.onnx.data`는 `vis_q8.onnx`와 같은 폴더에 실제 파일로 둬야 함 (onnxruntime 1.32가 폴더 밖 링크를 거부)
  - 확인: 사진 2 "이 사람 지금 뭐 하고 있어?" → "음, 주방에서 요리하고 있어요." 이미지 인코더 4.7초(불러오기 포함, 계산 1.7초), TTFT 4.4초, 3.0 TPS

## 12-29 v5: 모델 GGUF 파일 하나 (텍스트 + 이미지 인코더)
![사진 질문 v5](screenshot_vlm_v5.png) ![자유 대화 v5](screenshot_chat_v5.png)
- 기기 `kanana_cpu/` = `model.gguf`(kanana_o_q8_0.gguf 1.49GB) + chat.json + tok.txt 뿐. onnxruntime·별도 인코더 없음. 실행기 프로세스 하나 (`M9_vlm/gguf/README.md`)
- 월패드 앱 실측 (음성 앱 켬, load avg 5.6, CPU 4스레드)

| 항목 | 값 |
|---|---|
| 이미지 인코더, 첫 사진 | 3.7초 (불러오기 1.19초 + 계산 2.50초) |
| 이미지 인코더, 다음 사진 | 2.4초 (불러오기 0초 + 계산 2.44초) |
| 사진 첫 질문 | TTFT 4.6~6.2초, 3.0~3.1 TPS |
| 같은 사진 다음 질문 | TTFT 1.7초, 3.0 TPS |
| 사진 없이 대화 | TTFT 1.0초, 3.2 TPS ("오늘 저녁 메뉴 추천해 줘" 64토큰 20.8초) |
| 실행기 메모리 | 익명 1.37GB + 파일 매핑 1.15GB(페이지 캐시, 회수 가능). 기기 남은 메모리 1.46~1.55GB |

- 답 예: 사진 2 "이 사람 지금 뭐 하고 있어?" → "음, 주방에서 설거지하고 있어요." (요리 중인 사진 — v3 ONNX 때는 "요리"라고 답함. 인코더 int8 차이로 보임, 확인 안 함) / "부엌에 뭐가 보여?" → 수납장·전자레인지·싱크대·조리대·접시·양념통 / 사진 3 "여기는 어떤 방이야?" → "거실이에요. 소파에 사람들이 앉아 있고, 테이블 위엔 노트북이 놓여 있어요."
