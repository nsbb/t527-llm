#!/bin/bash
# 월패드 데모 앱에 사진 질문(VLM) 넣기: Kanana CPU 모델을 qwen3vl GGUF(YaRN 포함)로 교체 + 이미지 인코더 + onnxruntime + 새 APK.
# 되돌리기: 백업 APK(backup_llmchat_<날짜>.apk) install -r, kanana_cpu/model.gguf 를 원래 kanana_q8_0.gguf 로, vis_q8.* · libonnxruntime.so 삭제.
# usage: A=<adb> bash wallpad_install_vlm_app.sh <dir: llmchat_vlm.apk kanana_vl_q8_0.gguf kanana_q8_0.gguf vis_q8.onnx vis_q8.onnx.data>
set -u; L=$1; A=${A:-adb}; K=/data/local/tmp/kanana_cpu
sh_() { $A shell "su 0 sh -c '$1'"; }
echo "== 시작 $(date)"; sh_ "df -h /data | tail -1"
B=$L/backup_llmchat_$(date +%m%d_%H%M).apk; $A pull "$($A shell pm path com.hdclabs.llmchat | sed 's/package://' | tr -d '\r')" $B >/dev/null && ls -la $B || { echo "APK 백업 실패 → 중단"; exit 1; }
ORIG=$(md5 -q $L/kanana_q8_0.gguf); VL=$(md5 -q $L/kanana_vl_q8_0.gguf); DEV=$(sh_ "md5sum $K/model.gguf" | cut -d" " -f1)
echo "device model.gguf=$DEV orig=$ORIG vl=$VL"
sh_ "pm disable-user --user 0 com.hdclabs.llmchat"
if [ "$DEV" != "$VL" ]; then
  [ "$DEV" = "$ORIG" ] || { echo "기기 model.gguf 가 원본도 VL도 아님 → 중단"; sh_ "pm enable --user 0 com.hdclabs.llmchat"; exit 2; }
  sh_ "rm $K/model.gguf"; $A push $L/kanana_vl_q8_0.gguf $K/model.gguf >/dev/null; sh_ "chmod 644 $K/model.gguf"
  DEV=$(sh_ "md5sum $K/model.gguf" | cut -d" " -f1); echo "새 model.gguf md5 $DEV (기대 $VL)"; [ "$DEV" = "$VL" ] || { echo "push 실패"; exit 3; }
fi
$A push $L/vis_q8.onnx $L/vis_q8.onnx.data $K/ >/dev/null; sh_ "cp /data/local/tmp/ortlib132/libonnxruntime.so $K/ && chmod 644 $K/vis_q8.onnx $K/vis_q8.onnx.data $K/libonnxruntime.so"
sh_ "ls -la $K"
sh_ "pm enable --user 0 com.hdclabs.llmchat"
$A install -r $L/llmchat_vlm.apk
$A shell "am start -a android.intent.action.MAIN -c android.intent.category.HOME" >/dev/null
sh_ "df -h /data | tail -1"; echo "== 끝 $(date)"
