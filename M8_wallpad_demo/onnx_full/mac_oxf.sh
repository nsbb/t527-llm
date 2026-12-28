# Mac에서 실행: 월패드 CPU 통짜 ONNX 측정. usage: mac_oxf.sh <dir(/tmp/llmb/oxf_*)> <prompts.bin> "<eos ids>" <variant>...
# 공간 확보로 CPU GGUF 2개를 잠시 지우고, 끝나면 복구 + 데모 앱 다시 켬
export PATH=$PATH:~/Library/Android/sdk/platform-tools; cd /tmp/llmb
A() { for i in 1 2 3 4 5 6; do adb wait-for-device; out=$(adb shell "$1" 2>&1) && { echo "$out"; return 0; }; sleep 5; done; return 1; }
P() { f=$1; dst=$2; sz=$(stat -f %z $f); for t in 1 2 3; do adb wait-for-device; adb push $f $dst > /dev/null 2>&1; got=$(A "stat -c %s $dst" | tr -d '\r'); [ "$got" = "$sz" ] && return 0; echo "push $f $got/$sz retry $t"; done; return 1; }
T=/data/local/tmp; OL=${ORTLIB:-ortlib}; D=$1; PR=$2; EOS=$3; shift 3; tag=$(basename $D)
echo "start $(date +%T) $tag $*"
adb push ort_full $T/ort_full > /dev/null; [ -d $OL ] && adb push $OL $T/ > /dev/null; A "chmod 755 $T/ort_full; mkdir -p $T/pr $T/oxf" > /dev/null
P $PR $T/pr/$(basename $PR)
A "su 0 pm disable-user --user 0 com.hdclabs.llmchat"; sleep 5
A "rm -f $T/kanana_cpu/model.gguf $T/hcxorig_cpu/model.gguf; df -h /data | tail -1"
for v in "$@"; do
  A "rm -f $T/oxf/*" > /dev/null
  P $D/$v.onnx $T/oxf/$v.onnx && P $D/$v.onnx.data $T/oxf/$v.onnx.data || { echo "push fail $v"; continue; }
  A "rm -f $T/oxf_${tag}_$v.done $T/oxf_${tag}_$v.log" > /dev/null
  A "cd $T; nohup sh -c 'LD_LIBRARY_PATH=$T/$OL ./ort_full oxf/$v.onnx pr/$(basename $PR) oxfout_${tag}_$v.txt 5 64 4 $EOS > oxf_${tag}_$v.log 2>&1; echo \$? > oxf_${tag}_$v.done' > /dev/null 2>&1 < /dev/null &" > /dev/null
  while ! A "ls $T/oxf_${tag}_$v.done" > /dev/null 2>&1; do sleep 10; done
  echo "== $tag $v (exit $(A "cat $T/oxf_${tag}_$v.done" | tr -d '\r'))"; A "cat $T/oxf_${tag}_$v.log | tail -8"; A "grep MemAvailable /proc/meminfo"
  adb pull $T/oxf_${tag}_$v.log $T/oxfout_${tag}_$v.txt /tmp/llmb/ > /dev/null 2>&1
done
A "rm -f $T/oxf/*" > /dev/null
echo "restore $(date +%T)"
P hcxorig_q8_0.gguf $T/hcxorig_cpu/model.gguf
P kanana_q8_0.gguf $T/kanana_cpu/model.gguf
A "ls -l $T/hcxorig_cpu/model.gguf $T/kanana_cpu/model.gguf; du -sk $T/hcxorig_pf4; df -h /data | tail -1"
A "su 0 pm enable --user 0 com.hdclabs.llmchat"; sleep 2
A "am start -a android.intent.action.MAIN -c android.intent.category.HOME" > /dev/null
echo "ALLDONE $(date +%T)"
