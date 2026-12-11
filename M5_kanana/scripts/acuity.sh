#!/bin/bash
# Acuity 6.12 pipeline for one M4 block dir (CLAUDE.md recipe: docker t527-npu:v1.2 + LD_LIBRARY_PATH)
# usage: acuity.sh <import|inputmeta|quantize|infer|export> <block_dir_name e.g. L00> [qtype=uint8] [extra]
set -euo pipefail
STEP=$1; B=$2; QT=${3:-uint8}
M4=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana
ACUITY612=/home/nsbb/travail/T527/acuity-toolkit-binary-6.12.0
VIVANTE57=/home/nsbb/VeriSilicon/VivanteIDE5.7.2
N=blk
W=${ONNXROOT:-/m5/work/onnx}/$B
LIBS='export LD_LIBRARY_PATH=/acuity612/bin/lib:/acuity612/bin/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH'
case $QT in
  uint8) QARGS="--quantizer asymmetric_affine --qtype uint8 --algorithm kl_divergence";;
  int16) QARGS="--quantizer dynamic_fixed_point --qtype int16 --algorithm kl_divergence";;
  pcq) QARGS="--quantizer perchannel_symmetric_affine --qtype int8 --algorithm kl_divergence";;
  uint4) QARGS="--quantizer asymmetric_affine --qtype uint4 --algorithm kl_divergence";;
  pcq4) QARGS="--quantizer perchannel_symmetric_affine --qtype int4 --algorithm kl_divergence";;
  hybrid) QARGS="--quantizer asymmetric_affine --qtype uint8 --algorithm kl_divergence";;
esac
run() { docker run --rm -e ONNXROOT -v $M4:/m5 -v $ACUITY612:/acuity612:ro -v $VIVANTE57:/vivante57:ro -w $W t527-npu:v1.2 bash -c "$1"; }
case $STEP in
  import)
    run "$LIBS; /acuity612/bin/pegasus import onnx --model block.onnx --output-model $N.json --output-data $N.data 2>&1 | tail -25";;
  inputmeta)
    run "$LIBS; /acuity612/bin/pegasus generate inputmeta --model $N.json --input-meta-output ${N}_inputmeta.yml 2>&1 | tail -3";;
  quantize)
    run "$LIBS; /acuity612/bin/pegasus quantize --model $N.json --model-data $N.data --device CPU --with-input-meta ${N}_inputmeta.yml --rebuild-all --model-quantize ${N}_${QT}.quantize $QARGS --batch-size 1 --iterations ${ITER:-20} 2>&1 | tail -15";;
  hybridq)  # re-quantize with customized_quantize_layers in blk_hybrid.quantize
    run "$LIBS; /acuity612/bin/pegasus quantize --model $N.json --model-data $N.data --device CPU --with-input-meta ${N}_inputmeta.yml --hybrid --model-quantize ${N}_hybrid.quantize $QARGS --batch-size 1 --iterations 20 2>&1 | tail -30";;
  infer)  # host inference on calib sample 0 ; dtype float32 or quantized
    DT=${4:-quantized}
    run "$LIBS; /acuity612/bin/pegasus inference --model $N.json --model-data $N.data --with-input-meta ${N}_inputmeta.yml --device CPU --dtype $DT $( [ $DT = quantized ] && echo --model-quantize ${N}_${QT}.quantize ) --iterations 1 --output-dir infer_${DT}_${QT} 2>&1 | tail -8";;
  export)
    run 'VSIM=/vivante57/cmdtools/vsimulator; COMMON=/vivante57/cmdtools/common
      export REAL_GCC=/usr/bin/gcc VIVANTE_VIP_HOME=/vivante57 VIVANTE_SDK_DIR=$VSIM
      export LD_LIBRARY_PATH=/acuity612/bin/lib:/acuity612/bin/lib/x86_64-linux-gnu:$VSIM/lib:$COMMON/lib:$VSIM/lib/x64_linux:$VSIM/lib/x64_linux/vsim:$LD_LIBRARY_PATH
      export EXTRALFLAGS="-Wl,--disable-new-dtags -Wl,-rpath,$VSIM/lib -Wl,-rpath,$COMMON/lib -Wl,-rpath,$VSIM/lib/x64_linux -Wl,-rpath,$VSIM/lib/x64_linux/vsim"
      cd /acuity612/bin && ./pegasus export ovxlib --model '$W/$N'.json --model-data '$W/$N'.data --dtype quantized --model-quantize '$W/$N'_'$QT'.quantize --with-input-meta '$W/$N'_inputmeta.yml --pack-nbg-unify --optimize VIP9000NANOSI_PLUS_PID0X10000016 --viv-sdk $VSIM --target-ide-project linux64 --batch-size 1 --output-path '$W'/wksp_'$QT'/ 2>&1 | tail -8';;
esac
