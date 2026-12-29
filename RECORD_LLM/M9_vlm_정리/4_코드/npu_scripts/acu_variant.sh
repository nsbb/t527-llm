#!/bin/bash
# 이미지 인코더 변형 하나: Acuity import → inputmeta(calib 18장) → float/양자화 시뮬레이션 → (선택) NB export
# usage: acu_variant.sh <variant dir under work/vision> <uint8|int16> [export]
set -u
V=$1; Q=$2; EXP=${3:-}
M9=/home/nsbb/travail/claude/T527/t527-llm/M9_vlm; D=$M9/work/vision/$V; W=/m9/work/vision/$V
ACUITY612=/home/nsbb/travail/T527/acuity-toolkit-binary-6.12.0; VIVANTE57=/home/nsbb/VeriSilicon/VivanteIDE5.7.2
mkdir -p $D/calib; cp $M9/work/vision/clean/calib/*.npy $D/calib/ 2>/dev/null
ls $D/calib/*.npy | sed "s#$M9#/m9#" > $D/calib/dataset.txt; echo /m9/work/vision/clean/block_in.npy > $D/test_ds.txt
case $Q in uint8) QA="--quantizer asymmetric_affine --qtype uint8";; int16) QA="--quantizer dynamic_fixed_point --qtype int16";; esac
docker run --rm --name acu_${V}_$Q -v $M9:/m9 -v $ACUITY612:/acuity612:ro -v $VIVANTE57:/vivante57:ro -w $W t527-npu:v1.2 bash -c "
export LD_LIBRARY_PATH=/acuity612/bin/lib:/acuity612/bin/lib/x86_64-linux-gnu:\$LD_LIBRARY_PATH; P=/acuity612/bin/pegasus
[ -f blk.json ] || { \$P import onnx --model block.onnx --output-model blk.json --output-data blk.data > imp.log 2>&1; tail -1 imp.log; }
if [ ! -f blk_inputmeta.yml ]; then \$P generate inputmeta --model blk.json --input-meta-output blk_inputmeta.yml > /dev/null 2>&1
 sed -i 's#^  - path: dataset.txt#  - path: $W/calib/dataset.txt#; s/category: image/category: undefined/; s/reverse_channel: true/reverse_channel: false/' blk_inputmeta.yml
 sed 's#$W/calib/dataset.txt#$W/test_ds.txt#' blk_inputmeta.yml > test_inputmeta.yml
 \$P inference --model blk.json --model-data blk.data --with-input-meta test_inputmeta.yml --device CPU --dtype float32 --iterations 1 --output-dir inf_f32 > inf_f32.log 2>&1; fi
cp blk.data blk_$Q.data
\$P quantize --model blk.json --model-data blk_$Q.data --device CPU --with-input-meta blk_inputmeta.yml --rebuild-all --model-quantize blk_$Q.quantize $QA --algorithm kl_divergence --batch-size 1 --iterations 18 > q_$Q.log 2>&1; tail -1 q_$Q.log
\$P inference --model blk.json --model-data blk_$Q.data --with-input-meta test_inputmeta.yml --device CPU --dtype quantized --model-quantize blk_$Q.quantize --iterations 1 --output-dir inf_$Q > inf_$Q.log 2>&1
if [ -n '$EXP' ]; then VSIM=/vivante57/cmdtools/vsimulator; COMMON=/vivante57/cmdtools/common
 export REAL_GCC=/usr/bin/gcc VIVANTE_VIP_HOME=/vivante57 VIVANTE_SDK_DIR=\$VSIM
 export LD_LIBRARY_PATH=\$VSIM/lib:\$COMMON/lib:\$VSIM/lib/x64_linux:\$VSIM/lib/x64_linux/vsim:\$LD_LIBRARY_PATH
 export EXTRALFLAGS=\"-Wl,--disable-new-dtags -Wl,-rpath,\$VSIM/lib -Wl,-rpath,\$COMMON/lib -Wl,-rpath,\$VSIM/lib/x64_linux -Wl,-rpath,\$VSIM/lib/x64_linux/vsim\"
 (cd /acuity612/bin && ./pegasus export ovxlib --model $W/blk.json --model-data $W/blk_$Q.data --dtype quantized --model-quantize $W/blk_$Q.quantize --with-input-meta $W/blk_inputmeta.yml --pack-nbg-unify --optimize VIP9000NANOSI_PLUS_PID0X10000016 --viv-sdk \$VSIM --target-ide-project linux64 --batch-size 1 --output-path $W/wksp_$Q/ > $W/export_$Q.log 2>&1; tail -1 $W/export_$Q.log)
fi
chmod -R a+rwX ."
python3 - <<PY
import numpy as np, glob
ref = np.load('$M9/work/vision/clean/block_ref.npy').ravel()
for t in ('inf_f32', 'inf_$Q'):
    f = [x for x in glob.glob('$D/' + t + '/*.tensor') if 'pixel' not in x]
    if not f: print('$V', t, 'missing'); continue
    y = np.loadtxt(f[0], dtype=np.float32); print('$V', t, 'cos %.4f' % (y @ ref / np.linalg.norm(y) / np.linalg.norm(ref)), 'nan', int(np.isnan(y).sum()))
PY
ls -la $D/wksp_${Q}_nbg_unify/network_binary.nb 2>/dev/null
