#!/bin/bash
# T-token NB set with m16 precision: ATT uint8 (L09/L12/L30/L31 int16), MLP int16. Waits for each layer's ONNX/calib.
# usage: T=4 ./pf_build_all.sh  (8 parallel jobs)
cd "$(dirname "$0")"; T=${T:-4}
export ONNXROOT=/m5/work/chain/onnx_pf$T ITER=${ITER:-96}
job() {
  B=$1; QT=$2; d=../work/chain/onnx_pf$T/$B
  until [ -f $d/calib/dataset_abs.txt ]; do sleep 20; done
  QT=$QT ./build_block.sh $B
}
export -f job; export T
for L in $(seq -w 0 31); do
  case $L in 09|12|30|31) qa=int16;; *) qa=uint8;; esac
  echo "L${L}a $qa"; echo "L${L}m int16"
done | xargs -P 8 -L 1 bash -c 'job $0 $1'
