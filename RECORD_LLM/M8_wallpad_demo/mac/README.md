# 월패드 LLM 데모 (2026-12-22)

## 구성
- 월패드에 남은 앱: com.hdclabs.llmchat(우리 앱, 홈 화면) · com.hdclabs.ondevice.voice(웨이크워드·STT) · 키보드
- 우리 앱이 음성 앱 로그(WAKEWORD!/VAD/STT)를 직접 읽음 → 띵 + 테두리 반짝임 + "듣고있어요…" → 인식 문장 말풍선 → LLM 답
  (READ_LOGS 권한 필요: adb shell pm grant com.hdclabs.llmchat android.permission.READ_LOGS — 재설치하면 다시)
- 입력: ① "하이 원더" 음성 ② 화면 왼쪽 아래 마이크 버튼(강제 웨이크업) ③ 오른쪽 아래 키보드 버튼 ④ Mac: ./ask.sh "질문"
- 모델 변경: 화면 오른쪽 위 ⚙ → 상단 드롭다운 → "데모 화면" 버튼으로 복귀. 또는 ./demo.sh hcx|kanana
  Kanana는 RAM 부족으로 음성 앱이 죽을 수 있음(터치/Mac 입력 사용)

## 부팅 시 자동 (Mac 불필요)
- /system/etc/init/llmdemo.rc → root로 /data/local/tmp/llmdemo_boot.sh 실행: zram 보조 파일 1GB 해제 + 음성 앱 로그를 우리 앱(127.0.0.1:7788)으로 전달
- 디지털 마이크 경로 setprop vendor.audio.output.active.mic DMIC (원래 기존 월패드 앱이 하던 것. 없으면 마이크 입력 ~0)
- 127.0.0.1:7789 로 REBOOT 받으면 재부팅 (앱이 모델 로드 실패 시 요청)
- 우리 앱이 홈이라 자동 실행. 마지막에 고른 모델을 올리고 나서 음성 앱을 켬. 로그 접근 허용 창 안 뜸

## 모델 교체
- 화면의 모델 칩이나 ⚙ → 모델 선택 (⚙ 길게 누르면 예전 디버그 화면)
- 교체 순서: 음성 앱 끔 → 모델 로드 → 음성 앱 켬 (NPU 메모리 한계 ~1.75GB, Kanana 1.46 + 음성 0.17)
- 같은 부팅에서 Kanana를 두 번째로 올리면 NPU 메모리 조각화로 실패 → 앱이 자동 재부팅하고 그 모델로 시작 (약 1분 30초)

## 원상복구 (기존 월패드로)
- 먼저: adb root; adb remount; adb shell rm /system/etc/init/llmdemo.rc  (부팅 서비스 제거)
- 주의: 앱 삭제 때 앱 데이터(설정·DB)도 같이 지워짐. APK 재설치 = 공장 초기 상태의 앱
- backup_apks/ 에 지운 앱 APK 6개(2026-12-22 버전) 있음
  adb shell cmd package install-existing <패키지>   (시스템 기본 버전 복원)
  adb install -r backup_apks/<패키지>.apk             (12월 업데이트 버전으로)
  대상: com.hdclabs.wallpadux kr.co.icontrols.wallpadcall com.hdclabs.wallpadserver com.hdclabs.wallpadcontrol com.hdclabs.swvpn com.hdclabs.wallpadupdate
- 홈 되돌리기: adb shell cmd package set-home-activity com.hdclabs.wallpadux/.MainActivity
- 화면 꺼짐 시간 원래값: adb shell settings put system screen_off_timeout 120000
- 음성 앱 멘트 음량을 0으로 해 둠 (원래 wallpadux가 관리)
- 모델 삭제: adb shell rm -rf /data/local/tmp/hcxorig_pf4 /data/local/tmp/kanana_pf4_nosys

## 12-22 18:00 추가
- 모델 3개: HCX 원본(/data/local/tmp/hcxorig_pf4), HCX 르엘 파인튜닝 v4(hcx_pf4), Kanana(kanana_pf4_nosys)
- /data 부족으로 일부 NB를 빈 파티션에 두고 심볼릭 링크:
  - hcx_pf4/nb/L00m~L07m → /mnt/scratch/llm/hcx_pf4/ (adb remount 오버레이 영역)
  - kanana nb/L02m,L03m → /treadahead/llm/, L01m → /Reserve0/llm/
  - 원상복구 시 이 폴더들도 지울 것
- awlog 상한: persist.debug.logcat.size=1024 limit=4, kernel_log.size=512 limit=2 (약 5MB)
- 실행기 kanana_runner10: SIGUSR1 → 생성 즉시 중단. 앱은 하이원더/마이크 버튼/보낸 뒤 30초에 보냄
- 앱 설치는 /data 일반 여유가 약 240MB 이상이어야 됨 (안드로이드 저장공간 부족 기준)
