# Mac 에서 실행: "NB 양자화 그대로 CPU"(kanana_runner_ort + QDQ ONNX) 를 월패드에서 NPU 측정과 같은 방식으로 5문항
# 인자: 모델들 (hcxorig_pf4 hcx6b_pf4 kanana_pf4_nosys)
export PATH=$PATH:~/Library/Android/sdk/platform-tools; cd /tmp/llmb
A() { for i in 1 2 3 4 5 6; do adb wait-for-device; out=$(adb shell "$1" 2>&1) && { echo "$out"; return 0; }; sleep 5; done; return 1; }
T=/data/local/tmp
echo "start $(date +%T)"
adb push ortlib $T/ > /dev/null; adb push kanana_runner_ort $T/kanana_runner_ort > /dev/null; A "chmod 755 $T/kanana_runner_ort; ls -l $T/ortlib"
A "su 0 pm disable-user --user 0 com.hdclabs.llmchat"; sleep 3
A "rm -f $T/kanana_cpu/model.gguf $T/hcxorig_cpu/model.gguf; df -h /data | tail -1"     # 공간 확보 (끝나고 복구)
for m in "$@"; do
  d=ort_$m
  for f in host.bin draft.bin prompts_leel.bin chat.json; do cp ~/llmdemo/$m/$f /tmp/llmb/$d/ 2>/dev/null; done
  for t in 1 2 3; do adb wait-for-device; adb push /tmp/llmb/$d $T/ > /dev/null 2>&1; n=$(A "ls $T/$d/ort/*.onnx | wc -l" | tr -d '\r'); want=$(ls /tmp/llmb/$d/ort/*.onnx | wc -l | tr -d ' '); [ "$n" = "$want" ] && break; echo "push $d $n/$want retry $t"; done
  A "cd $T; rm -f ort_$m.done; nohup sh -c 'LD_LIBRARY_PATH=$T/ortlib ./kanana_runner_ort $d $d/prompts_leel.bin ort_$m.txt 0 64 > ort_$m.log 2>&1 & P=\$!; hwm=0; while kill -0 \$P 2>/dev/null; do h=\$(grep VmHWM /proc/\$P/status | tr -s \" \" | cut -d\" \" -f2); [ -n \"\$h\" ] && hwm=\$h; n=\$(grep -c ttft ort_$m.log); [ \$n -ge 5 ] && kill \$P; sleep 1; done; echo VmHWM_KB \$hwm >> ort_$m.log; echo 1 > ort_$m.done' > /dev/null 2>&1 < /dev/null &" > /dev/null
  while ! A "ls $T/ort_$m.done" > /dev/null 2>&1; do sleep 15; done
  echo "== $m"; A "grep -E 'ttft|VmHWM|ORT|fail|error' $T/ort_$m.log | tail -12"
  adb pull $T/ort_$m.txt /tmp/llmb/ > /dev/null 2>&1; adb pull $T/ort_$m.log /tmp/llmb/ > /dev/null 2>&1
  A "rm -rf $T/$d"
done
echo "restore $(date +%T)"
for t in 1 2 3; do adb wait-for-device; adb push kanana_q8_0.gguf $T/kanana_cpu/model.gguf > /dev/null 2>&1; got=$(A "stat -c %s $T/kanana_cpu/model.gguf" | tr -d '\r'); [ "$got" = "$(stat -f %z kanana_q8_0.gguf)" ] && break; done
for t in 1 2 3; do adb wait-for-device; adb push hcxorig_q8_0.gguf $T/hcxorig_cpu/model.gguf > /dev/null 2>&1; got=$(A "stat -c %s $T/hcxorig_cpu/model.gguf" | tr -d '\r'); [ "$got" = "$(stat -f %z hcxorig_q8_0.gguf)" ] && break; done
A "ls -l $T/hcxorig_cpu/model.gguf $T/kanana_cpu/model.gguf; du -sk $T/hcxorig_pf4; df -h /data | tail -1"
A "su 0 pm enable --user 0 com.hdclabs.llmchat"; sleep 2; A "am start -a android.intent.action.MAIN -c android.intent.category.HOME" > /dev/null
echo "ALLDONE $(date +%T)"
