#!/bin/bash
# 모델 공통 보드 측정: 스테이징 → TF 220 → 르엘 220 추측 검증 → 르엘 220 추측 없음 → 디코딩 (results/leel/<NAME>_t527[_nospec].json)
# usage: ./board_test.sh <name> <tokenizer_dir(/m5,/m2,/m4 경로)>
NAME=$1; TOKDIR=$2; T=4; M5=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana; TOP=$M5/..
A=/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe; D=/data/local/tmp/${NAME}_pf$T; R="KMASKCLIP=1 /data/local/tmp/kanana_board/kanana_runner8"
W=$M5/work/$NAME/res; mkdir -p $W; BD=$M5/work/$NAME/board_pf$T
EOS=$(python3 -c "import json;print(','.join(map(str,json.load(open('$BD/meta.json'))['EOS'])))")
cd $M5/scripts/port && python3 stage.py $NAME $T || exit 1
$A shell "cd /data/local/tmp/kanana_board && KTF=1 $R $D $D/tf.bin $D/tf_out.txt > $D/tf.log 2>&1"
$A pull $D/tf_out.txt $W/tf_out.txt > /dev/null; $A pull $D/tf.log $W/tf.log > /dev/null
python3 $M5/scripts/board/tf_tool.py score $BD/fp32ref.json $W/tf_out.txt; tail -1 $W/tf.log
$A shell "cd /data/local/tmp/kanana_board && $R $D $D/prompts_leel.bin $D/out_leel.txt 0 64 > $D/run_leel.log 2>&1"
$A pull $D/out_leel.txt $W/out_leel.txt > /dev/null; $A pull $D/run_leel.log $W/run_leel.log > /dev/null
$A shell "cd /data/local/tmp/kanana_board && KNOSPEC=1 KNOCORP=1 $R $D $D/prompts_leel.bin $D/out_nospec.txt 0 64 > $D/run_nospec.log 2>&1"
$A pull $D/out_nospec.txt $W/out_nospec.txt > /dev/null; $A pull $D/run_nospec.log $W/run_nospec.log > /dev/null
for v in "out_leel ${NAME}_t527" "out_nospec ${NAME}_t527_nospec"; do set -- $v
  docker run --rm -v $M5:/m5 -v $TOP/M2_qwen:/m2 -v $TOP/M4_qwen35:/m4 -v $TOP/M6_candidates:/m6 qwen35-env:v1 python3 /m5/scripts/board/decode_board.py /m5/work/$NAME/res/$1.txt $2 64 $TOKDIR $EOS 2>&1 | tail -1
done
date
