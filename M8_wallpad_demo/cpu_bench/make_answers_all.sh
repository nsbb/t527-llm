# docker(qwen35-env) 안에서 /w/M8_wallpad_demo 기준 실행 → 질문별 답 비교 문서
R=cpu_bench/run; O=onnx_full/run
python cpu_bench/answers_pretty.py HCX_SEED_0.5B /w/M6_candidates/work/models/HyperCLOVAX-SEED-Text-Instruct-0.5B $R/prompts_hcxorig_pf4.bin \
  "원본_FP32_(PC)=$R/fp32_hcxorig.txt" "NPU_분할_(NB)=$R/npu_hcxorig_pf4.txt" "CPU_분할_(ONNX)=$R/ort_hcxorig_pf4.txt" \
  "CPU_int8_(GGUF)=$R/cpuout_hcxorig_q8_0_t4.txt" "CPU_int8_(ONNX)=$O/oxfout_oxf_hcx_q8b32a4.txt" "CPU_F16_(GGUF)=$R/cpuout_hcxorig_f16_t4.txt" -- \
  Kanana-2-o_1.3B cpu_bench/hf_kanana $R/prompts_kanana_pf4_nosys.bin \
  "원본_FP32_(PC)=$R/fp32_kanana.txt" "NPU_분할_(NB)=$R/npu_kanana_pf4_nosys.txt" "CPU_분할_(ONNX,_PC에서_실행)=$R/ort_kanana_pc.txt" \
  "CPU_int8_(GGUF)=$R/cpuout_kanana_q8_0_t4.txt" "CPU_int8_(ONNX)=$O/oxfout_oxf_kanana_q8b32a4.txt" "CPU_F16_(GGUF)=$R/cpuout_kanana_f16.txt"
