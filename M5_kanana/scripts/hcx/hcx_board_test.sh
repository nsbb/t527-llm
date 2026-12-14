#!/bin/bash
# HCX 보드 측정: 스테이징 → TF 220 (정확도) → 르엘 220 추측 검증 (속도·답) → 르엘 앞 40 추측 없음 (속도 비교) → 디코딩
# usage: ./hcx_board_test.sh [tag]
TAG=$1; M5=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana; M6=$M5/../M6_candidates
A=/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe; D=/data/local/tmp/hcx_pf4$TAG; R=/data/local/tmp/kanana_board/kanana_runner6
W=$M5/work/hcx/res$TAG; mkdir -p $W
cd $M5/scripts/hcx && python3 stage_hcx.py 4 $TAG || exit 1
$A shell "cd /data/local/tmp/kanana_board && KTF=1 $R $D $D/tf.bin $D/tf_out.txt > $D/tf.log 2>&1"
$A pull $D/tf_out.txt $W/tf_out.txt > /dev/null; $A pull $D/tf.log $W/tf.log > /dev/null
python3 $M5/scripts/board/tf_tool.py score $M5/work/hcx/board_pf4/fp32ref.json $W/tf_out.txt; tail -1 $W/tf.log
$A shell "cd /data/local/tmp/kanana_board && $R $D $D/prompts_leel.bin $D/out_leel.txt 0 64 > $D/run_leel.log 2>&1"
$A pull $D/out_leel.txt $W/out_leel.txt > /dev/null; $A pull $D/run_leel.log $W/run_leel.log > /dev/null
$A shell "cd /data/local/tmp/kanana_board && head -c 0 /dev/null; KNOSPEC=1 KNOCORP=1 $R $D $D/prompts_leel.bin $D/out_nospec.txt 0 64 > $D/run_nospec.log 2>&1 & sleep 1; while ! grep -q '^\[40/' $D/run_nospec.log 2>/dev/null; do sleep 3; done; pkill kanana_runner6"
$A pull $D/run_nospec.log $W/run_nospec.log > /dev/null
docker run --rm --name hcxdec -v $M5:/m5 -v $M6:/m6 qwen35-env:v1 python3 /m5/scripts/board/decode_board.py /m5/work/hcx/res$TAG/out_leel.txt hcx_t527$TAG 64 /m6/work/hcx_sft4 100273,100275,100257 2>&1 | tail -1
date
