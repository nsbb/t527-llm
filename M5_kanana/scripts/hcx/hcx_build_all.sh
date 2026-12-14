#!/bin/bash
# HCX SEED 0.5B T-token NB 세트: ATT uint8 (HCX_ATT16="03 11" 처럼 지정한 층만 int16), MLP 전부 int16 (Kanana m16과 같은 정밀도)
# usage: ITER=<calib 창 수> ./hcx_build_all.sh   (층별 ONNX/calib가 생기는 대로 8개 병렬)
cd "$(dirname "$0")/.."; T=${T:-4}
export ONNXROOT=/m5/work/chain/onnx_hcxpf$T ITER=${ITER:?ITER 필요}
job() {
  B=$1; QT=$2; d=../work/chain/onnx_hcxpf$T/$B
  until [ -f $d/calib/dataset_abs.txt ]; do sleep 15; done
  QT=$QT ./build_block.sh $B
}
export -f job; export T
for L in $(seq -w 0 23); do
  qa=uint8; for x in $HCX_ATT16; do [ "$x" = "$L" ] && qa=int16; done
  echo "L${L}a $qa"; echo "L${L}m int16"
done | xargs -P 8 -L 1 bash -c 'job $0 $1'
