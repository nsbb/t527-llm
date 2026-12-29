# 월패드 데모 앱 설치 방법 (자유 대화 + 사진 질문)

앱: `com.hdclabs.llmchat` (디버그 서명, `install -r` 로 덮어 설치)
모델: Kanana-2-o 1.3B, 전부 CPU
- LLM: GGUF 8비트(Q8_0), llama.cpp
- 이미지 인코더: ONNX int8, onnxruntime 1.32

## 1. 준비

- 월패드를 Mac에 USB로 연결한다. `~/Library/Android/sdk/platform-tools/adb devices` 에 `device` 로 보여야 한다.
  - adb가 사라지면 케이블을 다시 꽂는다.
- 월패드 /data 여유가 0.8GB 이상 있어야 한다. 처음 설치라면 모델이 1.5GB 들어가므로 약 2.3GB가 필요하다.
- Mac `~/llmdemo/vlm/` 에 아래 파일이 모두 있어야 한다.

| 파일 | 크기 | 설명 |
|---|---|---|
| llmchat_vlm3.apk | 18MB | 앱 (예시 사진 3장 포함) |
| kanana_vl_q8_0.gguf | 1.38GB | LLM (qwen3vl 구조, YaRN 포함), md5 92c58c9bbdb8ce0f8917e12b0d5b0c85 |
| vis_q8.onnx, vis_q8.onnx.data | 0.2MB + 115MB | 이미지 인코더 |
| libonnxruntime.so | 36MB | onnxruntime 1.32, md5 072a7708d8093e8a2dfe09de7e516a32 |
| chat.json, tok.txt | | 대화 형식, 토크나이저 |
| wallpad_install_vlm_app.sh | | 설치 스크립트 |

- 같은 파일의 PC 쪽 원본 위치
  - `t527-llm/M9_vlm/gguf/kanana_vl_q8_0.gguf`
  - `t527-llm/M9_vlm/work/vis_cpu/vis_q8.onnx(.data)`
  - 스크립트는 git의 `M9_vlm/gguf/wallpad_install_vlm_app.sh`

## 2. 설치 (Mac 터미널, 한 줄)

```
cd ~/llmdemo/vlm && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_install_vlm_app.sh
```

스크립트가 하는 일:
1. 기존 앱 APK를 `~/llmdemo/backup_apks/backup_llmchat_<날짜>.apk` 로 백업하고, 앱을 잠시 끈다.
2. 파일을 md5로 비교해 다른 것만 올린다. 이미 같은 파일은 "그대로"로 표시한다.
   - `/data/local/tmp/ortlib132/libonnxruntime.so`
   - `/data/local/tmp/kanana_cpu/` 아래 `libonnxruntime.so`(위 파일로 가는 링크), `chat.json`, `tok.txt`, `vis_q8.onnx`, `vis_q8.onnx.data`, `model.gguf`
3. 앱을 다시 켜고, 캐시를 정리한 뒤 APK를 설치하고 홈 화면(데모 앱)을 띄운다.

정상이면 마지막 줄 근처에 `APK 설치 Success` 가 나온다. 파일이 모두 같을 때는 15초 정도 걸린다.

## 3. 설치 확인

- 화면 위쪽에 "Kanana-2-o 1.3B CPU · 8비트(Q8_0) · 준비됨" 이 보인다.
- 오른쪽 아래 🖼 → 사진 1~3 중 하나 → "사진을 봤어요 · 이미지 인코더 약 3~5초" 가 나온다.
- "하이 원더" 또는 ⌨ 로 질문한다. 예: 사진 2 "이 사람 지금 뭐 하고 있어?" → "음, 주방에서 요리하고 있어요."
- 일반 대화로 돌아가려면 🖼 → "사진 빼고 그냥 대화하기" 를 누른다.

12-29 월패드 실측:

| 항목 | 값 |
|---|---|
| 이미지 인코더 | 4.7초 (계산 1.7초, 나머지는 불러오기) |
| 사진 첫 질문 | TTFT 4.4~5.0초 |
| 같은 사진 다음 질문 | TTFT 1.6초 |
| 생성 | 2.9~3.1 TPS |

## 4. 되돌리기

```
A=~/Library/Android/sdk/platform-tools/adb
$A install -r ~/llmdemo/backup_apks/backup_llmchat_1229_1457.apk      # 사진 기능 이전 앱
$A shell "su 0 rm /data/local/tmp/kanana_cpu/model.gguf"
$A push ~/llmdemo/kanana_q8_0.gguf /data/local/tmp/kanana_cpu/model.gguf   # 원래 Kanana, md5 56e0a2e343223e2ef58c7a4e934afa3a
```
- 이전 앱은 사진 파일(vis_q8.*)이 있어도 쓰지 않는다. 공간이 필요하면 지운다.

## 5. 문제가 생겼을 때

| 증상 | 원인 | 해결 |
|---|---|---|
| `INSTALL_FAILED_INSUFFICIENT_STORAGE` | /data 여유 부족 | `adb shell pm trim-caches 4G` 후 다시 실행한다. 그래도 안 되면 `/data/local/tmp` 의 안 쓰는 측정 파일을 지운다 |
| `adb: failed to open ...apk: Operation not permitted` | Mac adb가 `~/` 아래 APK를 못 여는 경우 | 스크립트는 이미 `/tmp` 로 복사해서 설치한다. 직접 설치할 때도 `/tmp` 에 복사해서 한다 |
| 화면에 "이미지 인코더 실패 … not accessible for the namespace" | `libonnxruntime.so` 가 /data 밖(예: /treadahead)에 있음 | /data/local/tmp/ortlib132/ 에 실제 파일로 둔다 |
| 화면에 "External data path escapes model directory" | `vis_q8.onnx.data` 가 다른 폴더로 가는 링크임 | `vis_q8.onnx` 와 같은 폴더에 실제 파일로 둔다 |
| 🖼 를 누르면 "사진 질문은 Kanana 모델에서만 돼요" | HCX 모델이 선택돼 있음 | 위쪽 모델 칩에서 Kanana로 바꾼다 |
| 🖼 를 누르면 "이미지 인코더 파일(vis_q8.onnx)이 아직 없어요" | kanana_cpu 에 vis_q8.onnx 나 libonnxruntime.so 가 없음 | 설치 스크립트를 다시 실행한다 |
| adb 가 목록에서 사라짐 | 월패드 USB가 자주 끊김 | 케이블을 다시 꽂고 스크립트를 다시 실행한다. md5로 건너뛰므로 처음부터 다시 해도 된다 |

참고: 월패드 SELinux가 Permissive라서 앱이 `/data/local/tmp` 의 모델과 라이브러리를 읽을 수 있다. Enforcing 인 월패드에서는 확인하지 않았다.
