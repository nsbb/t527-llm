#!/bin/bash
# full Acuity pipeline for one chain block: import -> inputmeta(+patch) -> quantize uint8 -> export
B=$1
M4=/home/nsbb/travail/claude/T527/t527-llm/M4_qwen35
export ONNXROOT=${ONNXROOT:-/m4/work/chain/onnx}
LOG=$M4/work/chain/logs/$(basename $(dirname $ONNXROOT))_$B.log
mkdir -p $M4/work/chain/logs
cd $M4/scripts
{
./acuity.sh import $B
./acuity.sh inputmeta $B
docker run --rm -v $M4:/m4 python:3.11-slim sh -c "cd $ONNXROOT/$B && sed -i 's#^  - path: dataset.txt#  - path: $ONNXROOT/$B/calib/dataset_abs.txt#; s/category: image/category: undefined/; s/reverse_channel: true/reverse_channel: false/' blk_inputmeta.yml && chmod -R a+rwX ."
./acuity.sh quantize $B uint8
./acuity.sh export $B uint8
docker run --rm -v $M4:/m4 python:3.11-slim chmod -R a+rwX $ONNXROOT/$B
} > $LOG 2>&1
if [ -f $M4${ONNXROOT#/m4}/$B/wksp_uint8_nbg_unify/network_binary.nb ]; then echo "$B OK $(stat -c %s $M4${ONNXROOT#/m4}/$B/wksp_uint8_nbg_unify/network_binary.nb)"; else echo "$B FAIL"; fi
