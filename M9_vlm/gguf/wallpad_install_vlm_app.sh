#!/bin/bash
# 월패드 데모 앱(사진 질문 포함) 한 번에 설치. 이미 깔린 파일은 md5 맞으면 건너뜀. 빈 월패드에도 설치 가능.
# 폴더 L 에 필요: llmchat_vlm3.apk kanana_vl_q8_0.gguf vis_q8.onnx vis_q8.onnx.data libonnxruntime.so chat.json tok.txt  (Mac ~/llmdemo/vlm)
# usage: A=<adb> bash wallpad_install_vlm_app.sh [L=~/llmdemo/vlm]
# 되돌리기: ~/llmdemo/backup_apks/backup_llmchat_*.apk install -r, model.gguf 를 ~/llmdemo/kanana_q8_0.gguf 로
set -u; L=${1:-$HOME/llmdemo/vlm}; A=${A:-adb}; K=/data/local/tmp/kanana_cpu; O=/data/local/tmp/ortlib132
sh_() { $A shell "su 0 sh -c '$1'" | tr -d '\r'; }
m5() { md5 -q "$1" 2>/dev/null || md5sum "$1" | cut -d' ' -f1; }
dm5() { sh_ "md5sum $1 2>/dev/null" | cut -d' ' -f1; }
put() { # put <로컬> <기기경로>: md5 다르면 지우고 올림
  local w=$(m5 "$1") h=$(dm5 "$2")
  if [ "$w" = "$h" ]; then echo "  그대로 $2"; return 0; fi
  sh_ "rm -f $2"; $A push "$1" "$2" >/dev/null; sh_ "chmod 644 $2"
  h=$(dm5 "$2"); [ "$w" = "$h" ] && echo "  올림 $2" || { echo "  실패 $2 ($h != $w)"; exit 3; }
}
$A get-state >/dev/null 2>&1 || { echo "adb 연결 없음"; exit 1; }
for f in llmchat_vlm3.apk kanana_vl_q8_0.gguf vis_q8.onnx vis_q8.onnx.data libonnxruntime.so chat.json tok.txt; do [ -f "$L/$f" ] || { echo "없음: $L/$f"; exit 1; }; done
echo "== 시작 $(date)"; sh_ "df -h /data | tail -1"
P=$($A shell pm path com.hdclabs.llmchat 2>/dev/null | sed 's/package://' | tr -d '\r')
if [ -n "$P" ]; then mkdir -p ~/llmdemo/backup_apks; B=~/llmdemo/backup_apks/backup_llmchat_$(date +%m%d_%H%M).apk; $A pull "$P" "$B" >/dev/null && echo "기존 APK 백업 $B"; sh_ "pm disable-user --user 0 com.hdclabs.llmchat" >/dev/null; fi
sh_ "mkdir -p $K $O && chmod 777 $K"
put "$L/libonnxruntime.so" $O/libonnxruntime.so
sh_ "rm -f $K/libonnxruntime.so; ln -s $O/libonnxruntime.so $K/libonnxruntime.so"
put "$L/chat.json" $K/chat.json; put "$L/tok.txt" $K/tok.txt
put "$L/vis_q8.onnx" $K/vis_q8.onnx; put "$L/vis_q8.onnx.data" $K/vis_q8.onnx.data   # .data 는 같은 폴더에 실제 파일로 (링크 불가)
put "$L/kanana_vl_q8_0.gguf" $K/model.gguf
[ -n "$P" ] && sh_ "pm enable --user 0 com.hdclabs.llmchat" >/dev/null
$A shell pm trim-caches 4G >/dev/null
cp "$L/llmchat_vlm3.apk" /tmp/llmchat_install.apk   # Mac: adb가 ~/ 아래 APK를 못 여는 경우가 있어 /tmp 에서 설치
R=$($A install -r /tmp/llmchat_install.apk 2>&1); echo "$R" | grep -q Success && echo "  APK 설치 Success" || { echo "  APK 설치 실패: $R"; exit 4; }
$A shell "am start -a android.intent.action.MAIN -c android.intent.category.HOME" >/dev/null 2>&1
sh_ "ls -la $K; df -h /data | tail -1"; echo "== 끝 $(date)"
