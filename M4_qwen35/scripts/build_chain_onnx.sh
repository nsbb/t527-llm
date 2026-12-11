#!/bin/bash
# inside qwen35-env container: build all 24 layer ONNX (+calib/golden) into /m4/work/chain/onnx
set -e
export CALIB=/m4/work/chain/calib ONNXROOT=/m4/work/chain/onnx
for L in $(seq 0 23); do
  LL=$(printf %02d $L)
  if [ $(( (L+1) % 4 )) -eq 0 ]; then
    python /m4/scripts/make_qwen35_block_onnx.py --layer $L --out $ONNXROOT/L$LL > /dev/null
    python /m4/scripts/verify_onnx_and_make_calib.py --layer $L --dir $ONNXROOT/L$LL | python -c "import json,sys;d=json.load(sys.stdin);print('L$LL full',d['ort_vs_ref_min_cos'])"
  else
    python /m4/scripts/make_linear_split_onnx.py --layer $L | sed "s/^/L$LL linear /"
  fi
done
chmod -R a+rwX /m4/work/chain
