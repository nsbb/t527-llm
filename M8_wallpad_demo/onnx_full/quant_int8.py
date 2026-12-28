"""통짜 ONNX → int8 동적 양자화 (MatMul 가중치 int8, 채널별 눈금; 실행 중 입력을 uint8로 바꿔 MatMulInteger). 임베딩(Gather)은 fp16 그대로.
usage: python quant_int8.py <fp32.onnx> <int8.onnx>"""
import sys
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"], use_external_data_format=True)
print("saved", sys.argv[2])
