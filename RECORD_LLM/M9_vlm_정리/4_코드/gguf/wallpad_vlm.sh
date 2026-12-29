#!/bin/bash
# 월패드 VLM(GGUF) 측정: 이미지 인코더 int8 ONNX(CPU) → 이미지 임베딩 → Kanana GGUF int8(qwen3vl 구조) 사진 질문 18개.
# 저장공간 때문에 데모 앱의 Kanana CPU GGUF(kanana_cpu/model.gguf)를 잠시 빼고, 끝나면 같은 파일(md5 확인)로 되돌린 뒤 앱을 다시 켬.
# usage: A=<adb> bash wallpad_vlm.sh <local_dir>   (local_dir: vlm_gguf vis_ort cpu_ids_vl kanana_vl_q8_0.gguf vis_q8.onnx(.data) pv/ vq.bin prompts.bin kanana_q8_0.gguf)
set -u
L=$1; A=${A:-adb}; D=/data/local/tmp/vlm_gguf; K=/data/local/tmp/kanana_cpu/model.gguf
sh_() { $A shell "su 0 sh -c '$1'"; }
echo "== 시작 $(date)"; sh_ "df -h /data | tail -1"
ORIG=$(md5sum $L/kanana_q8_0.gguf | cut -d" " -f1); DEV=$(sh_ "md5sum $K" | cut -d" " -f1)
echo "kanana_cpu md5 device=$DEV local=$ORIG"; [ "$ORIG" = "$DEV" ] || { echo "md5 다름 → 중단"; exit 1; }
sh_ "pm disable-user --user 0 com.hdclabs.llmchat"; sh_ "rm $K"; sh_ "mkdir -p $D/emb && chmod 777 $D $D/emb"
for f in vlm_gguf vis_ort cpu_ids_vl kanana_vl_q8_0.gguf vis_q8.onnx vis_q8.onnx.data vq.bin prompts.bin; do $A push $L/$f $D/ >/dev/null || exit 2; done
$A push $L/pv $D/ >/dev/null; sh_ "chmod 755 $D/vlm_gguf $D/vis_ort $D/cpu_ids_vl"; sh_ "df -h /data | tail -1"
# 측정 (기기에서 분리 실행 → done 파일)
sh_ "cd $D && nohup sh -c \"LD_LIBRARY_PATH=/data/local/tmp/ortlib132 ./vis_ort vis_q8.onnx pv emb 4 6 3 > vis.log 2>&1; ./vlm_gguf kanana_vl_q8_0.gguf vq.bin vlm_out.txt 18 64 4 128010 > vlm_dev.log 2>&1; VLM_EMB=emb ./vlm_gguf kanana_vl_q8_0.gguf vq.bin vlm_e2e_out.txt 18 64 4 128010 > vlm_e2e.log 2>&1; ./cpu_ids_vl kanana_vl_q8_0.gguf prompts.bin text_out.txt 5 64 4 128010 > text.log 2>&1; touch done\" > /dev/null 2>&1 &"
for i in $(seq 1 120); do sleep 20; $A shell "ls $D/done" 2>/dev/null | grep -q done && break; done
mkdir -p $L/out; for f in vis.log vlm_dev.log vlm_out.txt vlm_e2e.log vlm_e2e_out.txt text.log text_out.txt; do $A pull $D/$f $L/out/ >/dev/null; done
tail -2 $L/out/vis.log $L/out/vlm_e2e.log $L/out/text.log
# 원상복구
sh_ "rm -rf $D"; $A push $L/kanana_q8_0.gguf $K >/dev/null; sh_ "chmod 644 $K"
DEV=$(sh_ "md5sum $K" | cut -d" " -f1); echo "복구 md5 $DEV (원본 $ORIG)"
sh_ "pm enable --user 0 com.hdclabs.llmchat"; $A shell "am start -a android.intent.action.MAIN -c android.intent.category.HOME" >/dev/null
sh_ "df -h /data | tail -1"; echo "== 끝 $(date)"
