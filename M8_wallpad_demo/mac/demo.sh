#!/bin/zsh
# 월패드 데모: ./demo.sh hcx (HCX 원본 + 음성)  |  ./demo.sh kanana (Kanana 원본, RAM 부족으로 음성 앱이 죽을 수 있음)
export ANDROID_SERIAL=00a75779d0c10862014
adb=/usr/local/bin/adb
$adb shell input keyevent 224
$adb shell am force-stop com.hdclabs.llmchat; sleep 2
case "$1" in
  hcx)    $adb shell am start -n com.hdclabs.llmchat/.MainActivity --ei model 0 >/dev/null ;;
  kanana) $adb shell am start -n com.hdclabs.llmchat/.MainActivity --ei model 5 >/dev/null ;;
  *) echo "usage: $0 hcx|kanana"; exit 1 ;;
esac
sleep 25
$adb shell "grep MemAvailable /proc/meminfo; pidof com.hdclabs.ondevice.voice >/dev/null && echo voice=ON || echo voice=OFF"
