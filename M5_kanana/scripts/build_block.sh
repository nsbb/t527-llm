#!/bin/bash
# full Acuity pipeline for one chain block: import -> inputmeta(+patch) -> quantize uint8 -> export
B=$1
M4=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana
export ONNXROOT=${ONNXROOT:-/m5/work/chain/onnx}
QT=${QT:-uint8}   # int16 전용 블록은 uint8 단계 없이 바로
LOG=$M4/work/chain/logs/$(basename $ONNXROOT)_${B}_$QT.log
mkdir -p $M4/work/chain/logs
cd $M4/scripts
{
./acuity.sh import $B
./acuity.sh inputmeta $B
docker run --rm -v $M4:/m5 python:3.11-slim sh -c "cd $ONNXROOT/$B && sed -i 's#^  - path: dataset.txt#  - path: $ONNXROOT/$B/calib/dataset_abs.txt#; s/category: image/category: undefined/; s/reverse_channel: true/reverse_channel: false/' blk_inputmeta.yml && chmod -R a+rwX ."
./acuity.sh quantize $B $QT
./acuity.sh export $B $QT
docker run --rm -v $M4:/m5 python:3.11-slim chmod -R a+rwX $ONNXROOT/$B
} > $LOG 2>&1
if [ -f $M4${ONNXROOT#/m5}/$B/wksp_${QT}_nbg_unify/network_binary.nb ]; then echo "$B $QT OK $(stat -c %s $M4${ONNXROOT#/m5}/$B/wksp_${QT}_nbg_unify/network_binary.nb)"; else echo "$B FAIL"; fi
