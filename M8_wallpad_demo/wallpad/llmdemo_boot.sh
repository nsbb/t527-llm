#!/system/bin/sh
# 월패드 LLM 데모 부팅 서비스 (init: /system/etc/init/llmdemo.rc, root)
# 1) zram writeback 보조 파일(1GB) 해제 → 저장공간 확보
# 2) 음성 앱 로그(웨이크워드·VAD·STT) → 채팅 앱(127.0.0.1:7788) 전달 — 앱이 logcat을 직접 읽으면 매번 '로그 접근 허용' 창이 뜸
LOG=/data/local/tmp/llmdemo_boot.log
echo "$(date) boot" >> $LOG
setprop vendor.audio.output.active.mic DMIC
sh /data/local/tmp/free_zram.sh >> $LOG 2>&1
# 채팅 앱 요청: "REBOOT" → 재부팅 (Kanana 등 큰 모델을 같은 부팅에서 두 번째 올리면 NPU 메모리 조각화로 로드 실패 → 재부팅이 유일한 정리법)
( while true; do
    nc -l -s 127.0.0.1 -p 7789 > /data/local/tmp/llmdemo_cmd < /dev/null 2>/dev/null
    if grep -q REBOOT /data/local/tmp/llmdemo_cmd; then echo "$(date) reboot by app" >> $LOG; sync; reboot; fi
    sleep 1
  done ) &
while true; do
  logcat -T 1 -v brief WakewordDetector:D VadCapture:D OnDeviceVoiceService:D '*:S' | while IFS= read -r l; do
    ev=""
    case "$l" in
      *WAKEWORD!*) ev="WAKE" ;;
      *"force wakeup: "*) ev="WAKE" ;;
      *"VAD: speech"*) ev="PROC" ;;
      *"STT: ["*) ev="STT $l" ;;
      *VAD_SUMMARY*) case "$l" in *exit=OK*) ;; *) ev="NOSPEECH" ;; esac ;;
    esac
    [ -n "$ev" ] && echo "$ev" | nc -w 1 127.0.0.1 7788 > /dev/null 2>&1
  done
  sleep 2
done
