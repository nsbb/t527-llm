"""통짜 ONNX → MatMulNBits (가중치 bits비트, 32개마다 눈금 = llama.cpp Q8_0 과 같은 묶음 크기). usage: python quant_nbits.py <fp32.onnx> <out.onnx> [bits=8] [accuracy_level=0]"""
import sys, onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig
bits = int(sys.argv[3]) if len(sys.argv) > 3 else 8; acc = int(sys.argv[4]) if len(sys.argv) > 4 else 0
m = onnx.load(sys.argv[1])
cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=acc or None, bits=bits)
q = MatMulNBitsQuantizer(m, algo_config=cfg); q.process()
q.model.save_model_to_file(sys.argv[2], use_external_data_format=True)
print("saved", sys.argv[2], "bits", bits, "acc", acc)
