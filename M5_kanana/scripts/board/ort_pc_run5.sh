# usage (docker 안): run5.sh <모델 폴더> <출력 이름>   — 5문항 끝나면 멈춤
cd $1; LD_LIBRARY_PATH=/m5/work/ort_pc/lib KORT_TH=${KORT_TH:-8} /m5/work/ort_pc/kanana_runner_ort_x86 . prompts_leel.bin $2.txt 0 64 > $2.log 2>&1 & P=$!
while kill -0 $P 2>/dev/null; do n=$(grep -c ttft $2.log); [ $n -ge 5 ] && kill $P; sleep 1; done; echo finished
