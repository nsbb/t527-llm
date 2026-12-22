#!/bin/zsh
# hcx_pf4(르엘 파인튜닝) → 월패드. /data 여유가 모자라 MLP NB 8개(약 164MB)는 /mnt/scratch/llm 에 두고 심볼릭 링크
export ANDROID_SERIAL=00a75779d0c10862014
adb=/usr/local/bin/adb
cd ~/llmdemo/hcx_pf4 >/dev/null || exit 1
$adb root >/dev/null; sleep 3; $adb wait-for-device
OFF=(L00m L01m L02m L03m L04m L05m L06m L07m)
$adb shell "mkdir -p /mnt/scratch/llm/hcx_pf4 /data/local/tmp/hcx_pf4/nb && chmod 755 /mnt/scratch/llm /mnt/scratch/llm/hcx_pf4"
for b in $OFF; do $adb push nb/${b}_int16.nb /mnt/scratch/llm/hcx_pf4/ >/dev/null || exit 1; done
for f in blocks.txt chat.json draft.bin host.bin prompts_leel.bin tok.txt; do $adb push $f /data/local/tmp/hcx_pf4/ >/dev/null || exit 1; done
for f in nb/*.nb; do b=$(basename $f .nb | cut -c1-4); [[ ${OFF[(ie)$b]} -le ${#OFF} ]] && continue; $adb push $f /data/local/tmp/hcx_pf4/nb/ >/dev/null || exit 1; done
for b in $OFF; do $adb shell ln -sf /mnt/scratch/llm/hcx_pf4/${b}_int16.nb /data/local/tmp/hcx_pf4/nb/${b}_int16.nb; done
$adb shell "chmod 644 /mnt/scratch/llm/hcx_pf4/*; chown -R shell:shell /data/local/tmp/hcx_pf4; chmod -R a+rX /data/local/tmp/hcx_pf4; ls /data/local/tmp/hcx_pf4/nb | wc -l; du -sLk /data/local/tmp/hcx_pf4; df -h /data /mnt/scratch | tail -2"
