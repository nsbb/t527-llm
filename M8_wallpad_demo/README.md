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
| `../M7_chat_app/android/` | 데모 앱 `com.hdclabs.llmchat` (홈 화면 앱, M7 채팅 앱을 데모용으로 바꾼 것) |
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
- 직접 넣어야 하는 파일 (`app/src/main/jniLibs/arm64-v8a/`, 저장소에 없음):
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
