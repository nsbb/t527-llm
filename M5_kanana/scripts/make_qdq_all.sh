#!/bin/bash
# 배포된 NB(Mac ~/llmdemo/<모델>/nb)와 md5가 같은 쪽(wksp 또는 nbg_bak)의 .quantize 로 블록마다 QDQ ONNX 생성
# usage: make_qdq_all.sh <onnx 폴더 이름> <배포 모델 폴더 이름>   예) onnx_hcxorigpf4 hcxorig_pf4
set -u
CH=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/work/chain; S=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/scripts
src=$1; dep=$2; out=/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/work/qdq/$dep; mkdir -p $out
ssh nsbb@192.168.190.44 "cd ~/llmdemo/$dep && cat blocks.txt && md5 -r nb/*.nb" > $out/deployed.txt
grep -E '^L[0-9]+[am] ' $out/deployed.txt | while read name nb rest; do
  want=$(grep " $nb\$" $out/deployed.txt | cut -d' ' -f1)
  d=$CH/$src/$name; q=""
  for cand in "wksp_uint8_nbg_unify:blk_uint8.quantize" "wksp_int16_nbg_unify:blk_int16.quantize" "nbg_bak:blk_uint8.quantize.orig" "nbg_bak:blk_int16.quantize.orig"; do
    w=${cand%%:*}; f=${cand##*:}
    [ -f $d/$w/network_binary.nb ] && [ -f $d/$f ] && [ "$(md5sum $d/$w/network_binary.nb | cut -d' ' -f1)" = "$want" ] && { q=$d/$f; break; }
  done
  [ -z "$q" ] && { echo "$name: 배포 NB와 같은 양자화 파일 없음 (want $want)"; continue; }
  python3 $S/make_qdq_block.py $d $q $out/$name.onnx $out/$name.io 2>&1 | tail -1 | sed "s|$CH/||"
done
echo "DONE $(ls $out/*.onnx | wc -l) blocks, $(du -sh $out | cut -f1)"
