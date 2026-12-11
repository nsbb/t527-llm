#!/bin/bash
# 이미 import된 블록을 다시 양자화+export. usage: ONNXROOT=/m5/... ITER=288 requant.sh L00a uint8
B=$1; QT=$2; cd "$(dirname "$0")"
LOG=../work/chain/logs/requant_$(basename $ONNXROOT)_${B}_$QT.log
./acuity.sh quantize $B $QT > $LOG 2>&1 && ./acuity.sh export $B $QT >> $LOG 2>&1
f=..${ONNXROOT#/m5}/$B/wksp_${QT}_nbg_unify/network_binary.nb
[ -f $f ] && [ $f -nt ..${ONNXROOT#/m5}/$B/blk_${QT}.quantize ] && echo "$B $QT OK" || echo "$B $QT FAIL"
