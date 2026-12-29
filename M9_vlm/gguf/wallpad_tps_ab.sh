#!/bin/bash
# 월패드 텍스트 TPS 비교 (같은 시간대, 같은 모델 파일 kanana_cpu/model.gguf, 5문항, 4스레드):
#   old = 12/24 실행 파일(Mac 빌드), vl = 이번 빌드(qwen3vl 패치), omp = 이번 빌드 + OpenMP. 2회 반복. 모델 파일은 건드리지 않음.
# usage: A=<adb> bash wallpad_tps_ab.sh <local_dir: cpu_ids_vl cpu_ids_omp prompts.bin>
L=$1; A=${A:-adb}; D=/data/local/tmp/tps_ab
sh_() { $A shell "su 0 sh -c '$1'"; }
sh_ "pm disable-user --user 0 com.hdclabs.llmchat"; sh_ "mkdir -p $D && chmod 777 $D"
for f in cpu_ids_vl cpu_ids_omp prompts.bin; do $A push $L/$f $D/ >/dev/null || exit 2; done
sh_ "cp /data/local/tmp/cpu_ids $D/cpu_ids_old; chmod 755 $D/cpu_ids_*"
sh_ "cd $D && nohup sh -c \"sleep 20; for r in 1 2; do for b in old vl omp; do (uptime; top -b -n 1 -m 6) > top_\\\${b}_\\\$r.txt; ./cpu_ids_\\\$b /data/local/tmp/kanana_cpu/model.gguf prompts.bin out_\\\${b}_\\\$r.txt 5 64 4 128010 2>/dev/null | grep -E AVG > \\\${b}_\\\$r.log; done; done; touch done\" > /dev/null 2>&1 &"
for i in $(seq 1 150); do sleep 20; $A shell "ls $D/done" 2>/dev/null | grep -q done && break; done
mkdir -p $L/tps_ab; $A pull $D/. $L/tps_ab/ >/dev/null
for f in $L/tps_ab/*_[12].log; do echo "$(basename $f) $(cat $f)"; done
sh_ "rm -rf $D"; sh_ "pm enable --user 0 com.hdclabs.llmchat"; $A shell "am start -a android.intent.action.MAIN -c android.intent.category.HOME" >/dev/null; echo "== 끝 $(date)"
