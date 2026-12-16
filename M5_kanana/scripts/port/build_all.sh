#!/bin/bash
# 모델 공통 T토큰 NB 세트 빌드: ATT uint8 (ATT16="03 11"로 지정한 층만 int16), MLP 전부 int16 (Kanana m16 / HCX와 같은 정밀도)
# usage: NAME=qwen25 ./build_all.sh   (ITER·NL은 work/<NAME>/board_pf<T>/meta.json에서 읽음, 층별 calib가 생기는 대로 8병렬)
cd "$(dirname "$0")/.."; T=${T:-4}; NAME=${NAME:?NAME 필요}
META=../work/$NAME/board_pf$T/meta.json
until [ -f $META ]; do sleep 20; done
ITER=$(python3 -c "import json;print(json.load(open('$META'))['ITER'])"); NL=$(python3 -c "import json;print(json.load(open('$META'))['NL'])")
export ONNXROOT=/m5/work/chain/onnx_${NAME}pf$T ITER NAME T
echo "NAME=$NAME NL=$NL ITER=$ITER"
job() { B=$1; QT=$2; QT=$QT ./build_block.sh $B; }
export -f job
for L in $(seq -w 0 $((NL-1))); do
  qa=uint8; for x in $ATT16; do [ "$x" = "$L" ] && qa=int16; done
  echo "L${L}a $qa"; echo "L${L}m int16"
done | xargs -P 8 -L 1 bash -c 'job $0 $1'
