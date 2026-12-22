#!/bin/zsh
# Mac 키보드 입력 → 월패드 채팅창. 사용: ./ask.sh "질문"  (인자 없으면 대화형)
export ANDROID_SERIAL=00a75779d0c10862014
send() { q=${1//\'/}; /usr/local/bin/adb shell "am start -f 0x20000000 -n com.hdclabs.llmchat/.MainActivity --es q '$q'" >/dev/null; echo "→ $q"; }
if [ -n "$1" ]; then send "$*"; exit; fi
while IFS= read -r "line?질문> "; do [ -n "$line" ] && send "$line"; done
