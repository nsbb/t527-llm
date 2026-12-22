#!/bin/zsh
# 월패드 모델 전환: ./switch_model.sh kanana | hcx   (모델 사본은 Mac /Users/nsbb/llmdemo 에 보관)
export ANDROID_SERIAL=00a75779d0c10862014
adb=/usr/local/bin/adb; T=/data/local/tmp
$adb shell am force-stop com.hdclabs.llmchat
case "$1" in
  kanana)
    $adb shell su 0 sh $T/free_zram.sh
    $adb shell rm -rf $T/hcxorig_pf4
    $adb push /Users/nsbb/llmdemo/kanana_pf4_nosys $T/ | tail -1
    $adb shell am start -n com.hdclabs.llmchat/.MainActivity --ei model 5 ;;
  hcx)
    $adb shell rm -rf $T/kanana_pf4_nosys
    $adb push /Users/nsbb/llmdemo/hcxorig_pf4 $T/ | tail -1
    $adb shell am start -n com.hdclabs.llmchat/.MainActivity --ei model 0 ;;
  *) echo "usage: $0 kanana|hcx"; exit 1 ;;
esac
$adb shell "df -h /data | tail -1; grep MemAvailable /proc/meminfo"
