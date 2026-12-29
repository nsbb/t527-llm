# M7 — T527 온디바이스 LLM 자유 대화 앱 (토이)

모델을 골라 T527 NPU에서 바로 대화하는 시험용 APK. 화면에 답마다 전체 시간, 입력 처리 시간, 답 토큰 수, TPS(전체·생성 구간), NPU 호출 수가 나온다.

## 구조
- **실행기**: `M5_kanana/scripts/board/kanana_runner.c`의 대화 모드(`KCHAT=1`). stdin 한 줄 = 프롬프트 토큰 id → stdout `T <id>` 스트리밍, 끝에 `E ngen sec passes accepted nprompt prompt_sec`. 보드 측정과 같은 코드(4토큰 일괄 + 추측 검증, VIPlite 직접 호출).
  APK에는 `jniLibs/arm64-v8a/libkrunner.so`(= kanana_runner9 바이너리) + `libVIPlite.so`/`libVIPuser.so`(보드 /vendor와 md5 동일)로 넣고, 앱이 자식 프로세스로 실행한다(`useLegacyPackaging true`로 파일로 풀림). 네이티브가 죽어도 앱은 살아 있고 종료 코드가 화면에 남는다.
- **토크나이저**: `BpeTokenizer.java` (byte-level BPE). `tools/export_tok.py`가 HF tokenizer.json을 `tok.txt`로 변환. PC에서 HF와 599/599 일치 확인(`tools/jtest/TokTest.java`, HCX·Qwen2.5·Qwen2.5 SFT·Kanana-2-o).
  Android 정규식(ICU)은 `UNICODE_CHARACTER_CLASS` 미지원 → 플래그 없이 컴파일(ICU는 기본 유니코드).
- **대화 템플릿**: `tools/make_chat_json.py` → `chat.json` (head / user_pre / user_post / hist_user_post / asst_end). 보드 측정 프롬프트와 토큰 완전 일치 검증.
- **모델**: 보드 폴더 `/data/local/tmp/<dir>`에 NB·host.bin + `chat.json` + `tok.txt`. 목록은 `MainActivity.MODELS`.

## 2026-12-15 보드 확인 (데브킷 51…, 앱 안에서)
- MLP int16(HCX·Kanana), ATT+MLP int16(Qwen2.5) NB 모두 앱 프로세스에서 로드·실행됨 (터짐 없음). Kanana 1.49GB 로드 18초.

| 모델 | 문장당 (한 턴) | 생성 구간 TPS | 비고 |
|---|---|---|---|
| HCX SEED 0.5B + SFT v4 | 1.9–3.7초 | 6.7–9.4 | "고마워" → 반복 붕괴 (PC FP32도 같음 = 모델 문제), 숫자 바꿈 → 숫자 복원으로 교정 |
| Qwen2.5-0.5B + SFT v4 | 2.7–5.5초 | 5.8–8.8 | 숫자 그대로, "로봇청소기" 거짓 처리 |
| Kanana-2-o 1.3B + 시스템 프롬프트 v2 | 5.3–18초 | 1.6–4.3 | 프롬프트 125토큰 처리에 3초, 위급 안내는 가장 나음 |

- 이전 대화 기억을 켜면 프롬프트가 길어져 느려지고(128토큰 문맥), SFT 모델은 한 턴만 학습해 답이 무너질 수 있음 → 기본 꺼짐.

## 빌드·실행
```
# Windows 쪽 프로젝트: C:\Users\nsbb\AndroidStudioProjects\t527_llm_chat (이 폴더 android/ 가 소스 사본, .so 제외)
# jniLibs/arm64-v8a: libkrunner.so(= kanana_runner9), libVIPlite.so, libVIPuser.so 복사 후
powershell.exe -Command "cd C:\Users\nsbb\AndroidStudioProjects\t527_llm_chat; .\gradlew.bat assembleDebug"
adb install -r app/build/outputs/apk/debug/app-debug.apk
# 시험용 자동 입력 (adb로는 한글 입력 불가):
adb shell am start -n com.hdclabs.llmchat/.MainActivity --ei model 0 --es q "거실 불 켜줘|고마워"
```

## 2026-12-15~16 변경
- **모델 목록 7개**:
  - HCX SFT v4
  - **HCX SFT v6b (상식 보존, 12-16)**
  - HCX 원본
  - Qwen2.5 SFT v4
  - Qwen2.5 원본
  - Kanana + 시스템 프롬프트 v2
  - Kanana 원본 (시스템 프롬프트 없음)
  - 보드 폴더가 없으면 "아직 보드에 없음"으로 표시합니다. 목록은 앱을 켤 때 계산하므로, 모델을 새로 올린 뒤에는 앱을 다시 켜야 합니다.
- **지표 (답마다)**: `TTFT · TPS · 총 시간`, 둘째 줄에 입력 토큰 · 답 토큰 · 전체 기준 TPS · NPU 통과 수.
  - TTFT = 첫 토큰 시각 − 입력 시각 + 토크나이저 시간
  - TPS = (답 토큰 − 1) ÷ (총 시간 − TTFT)
- **스크롤**: TextView를 선택 불가로 바꿨습니다(선택 가능하면 setText 때 맨 위로 튐). 맨 아래에 있을 때만 새 줄을 따라 내려갑니다.
- **종료 코드 139/134**: 다른 프로세스(adb 측정 등)가 NPU를 쓰는 중이라는 안내를 띄웁니다. NPU는 한 프로세스만 쓸 수 있습니다.
- **한글 입력**: 보드의 awbms가 화이트리스트에 없는 IME 바인딩을 막습니다(`com.google` 등 접두어만 허용). Gboard(Google 서명 APK)를 설치하고 `settings put secure show_ime_with_hard_keyboard 1`로 해결했습니다(sunxi-keyboard가 하드웨어 키보드로 잡히기 때문).
