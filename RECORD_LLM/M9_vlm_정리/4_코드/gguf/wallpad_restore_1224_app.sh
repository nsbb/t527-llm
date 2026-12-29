#!/bin/bash
# 사진 기능 이전(12-24) 데모 앱으로 되돌리기: llmchat_demo.apk(md5 71efbc4c…) + 원래 Kanana GGUF(md5 56e0a2e3…).
# vis_q8.* · libonnxruntime.so 는 남겨 둠 (이전 앱은 안 씀, 다시 VLM 깔 때 재사용)
# usage: A=<adb> bash wallpad_restore_1224_app.sh
set -u; A=${A:-adb}; K=/data/local/tmp/kanana_cpu; G=~/llmdemo/kanana_q8_0.gguf; APK=~/llmdemo/llmchat_demo.apk
sh_() { $A shell "su 0 sh -c '$1'" | tr -d '\r'; }
W=$(md5 -q $G); [ "$W" = 56e0a2e343223e2ef58c7a4e934afa3a ] || { echo "원본 GGUF md5 다름"; exit 1; }
echo "== 시작 $(date)"
sh_ "pm disable-user --user 0 com.hdclabs.llmchat" >/dev/null
H=$(sh_ "md5sum $K/model.gguf" | cut -d" " -f1)
if [ "$H" != "$W" ]; then sh_ "rm -f $K/model.gguf"; $A push $G $K/model.gguf >/dev/null; sh_ "chmod 644 $K/model.gguf"; H=$(sh_ "md5sum $K/model.gguf" | cut -d" " -f1); fi
[ "$H" = "$W" ] && echo "  model.gguf 원본 ($H)" || { echo "  model.gguf 실패 $H"; exit 3; }
sh_ "pm enable --user 0 com.hdclabs.llmchat" >/dev/null
cp $APK /tmp/llmchat_install.apk; R=$($A install -r -d /tmp/llmchat_install.apk 2>&1); echo "$R" | grep -q Success && echo "  APK 설치 Success" || { echo "  APK 실패: $R"; exit 4; }
$A shell "am start -a android.intent.action.MAIN -c android.intent.category.HOME" >/dev/null 2>&1
sh_ "df -h /data | tail -1"; echo "== 끝 $(date)"
