# Mac에서 실행: 월패드 CPU F16 측정 (HCX 파인튜닝, Kanana) → 원래 모델 3개 복구 → 데모 앱 다시 켬
export PATH=$PATH:~/Library/Android/sdk/platform-tools; cd /tmp/llmb
A() { for i in 1 2 3 4 5 6; do adb wait-for-device; out=$(adb shell "$1" 2>&1) && { echo "$out"; return 0; }; sleep 5; done; return 1; }
P() { f=$1; dst=$2; sz=$(stat -f %z $f); for t in 1 2 3; do adb wait-for-device; adb push $f $dst > /dev/null 2>&1; got=$(A "stat -c %s $dst" | tr -d '\r'); [ "$got" = "$sz" ] && return 0; echo "push $f $got/$sz retry $t"; done; return 1; }
T=/data/local/tmp
echo "start $(date +%T)"
adb push cpu_ids $T/cpu_ids > /dev/null; A "chmod 755 $T/cpu_ids; mkdir -p $T/pr $T/f16" > /dev/null
for p in prompts_hcx6b_pf4.bin prompts_kanana_pf4_nosys.bin; do P $p $T/pr/$p; done
A "su 0 pm disable-user --user 0 com.hdclabs.llmchat" ; sleep 5
run() { g=$1; pr=$2; env=$3; shift 3; tag=${g%.gguf}
  for try in 1 2 3; do
    A "rm -f $T/cpu_$tag.done" > /dev/null
    A "cd $T; nohup sh -c '$env ./cpu_ids f16/$g pr/$pr cpuout_$tag.txt 5 64 4 $* > cpu_$tag.log 2>&1; echo \$? > cpu_$tag.done' > /dev/null 2>&1 < /dev/null &" > /dev/null
    while ! A "ls $T/cpu_$tag.done" > /dev/null 2>&1; do sleep 10; done
    n=$(A "grep -c gen_tps $T/cpu_$tag.log" | tr -d '\r'); [ "${n:-0}" -ge 6 ] && { echo "== $tag ($env)"; A "grep -E '^load|^\[|^AVG' $T/cpu_$tag.log"; A "grep -E 'MemAvailable' /proc/meminfo"; return; }
    echo "$tag run fail (${n:-0}) retry $try"; A "tail -3 $T/cpu_$tag.log; cat $T/cpu_$tag.done"
  done; }
# 1) HCX 파인튜닝 F16: Kanana CPU GGUF 잠시 지움
A "rm -f $T/kanana_cpu/model.gguf" > /dev/null
P hcx6b_f16.gguf $T/f16/hcx6b_f16.gguf && run hcx6b_f16.gguf prompts_hcx6b_pf4.bin "X=0" 100257 100273 100275
A "rm -f $T/f16/hcx6b_f16.gguf" > /dev/null
# 2) Kanana F16 (2.59GB): HCX CPU GGUF + HCX NPU 폴더 잠시 지움, mmap 으로 읽음
A "rm -f $T/hcxorig_cpu/model.gguf; rm -rf $T/hcxorig_pf4; df -h /data | tail -1"
P kanana_f16.gguf $T/f16/kanana_f16.gguf && run kanana_f16.gguf prompts_kanana_pf4_nosys.bin "CPU_MMAP=1" 128010
A "rm -f $T/f16/*" > /dev/null
# 3) 복구
echo "restore $(date +%T)"
rm -rf /tmp/llmb/hcxorig_pf4; cp -R ~/llmdemo/hcxorig_pf4 /tmp/llmb/hcxorig_pf4
for t in 1 2 3; do adb wait-for-device; adb push /tmp/llmb/hcxorig_pf4 $T/ > /dev/null 2>&1; got=$(A "du -sk $T/hcxorig_pf4 | cut -f1" | tr -d '\r'); echo "hcxorig_pf4 ${got}KB"; [ "${got:-0}" -gt 780000 ] && break; done
P hcxorig_q8_0.gguf $T/hcxorig_cpu/model.gguf
P kanana_q8_0.gguf $T/kanana_cpu/model.gguf
A "ls -l $T/hcxorig_cpu/model.gguf $T/kanana_cpu/model.gguf; ls $T/hcxorig_pf4; df -h /data | tail -1"
A "su 0 pm enable --user 0 com.hdclabs.llmchat"; sleep 2
A "am start -a android.intent.action.MAIN -c android.intent.category.HOME" > /dev/null
echo "ALLDONE $(date +%T)"
