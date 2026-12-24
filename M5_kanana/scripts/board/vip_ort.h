// NPU(VIPLite) API 대신 onnxruntime(CPU)으로 같은 블록을 돌리는 흉내 층 — kanana_runner.c 를 -DKORT 로 빌드할 때 씀.
// 블록 = QDQ ONNX(make_qdq_block.py: NB와 같은 scale/zero_point/fl 로 가중치·중간값을 정수 반올림) + .io(입출력 양자화).
// 실행기는 NPU 때와 똑같이 정수 버퍼를 채우고 읽는다. 여기서 버퍼 → 실수로 풀어 ORT 실행 → 출력을 같은 형식 정수로 되돌림.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef float vip_float_t;
typedef int32_t vip_int32_t;
typedef uint32_t vip_uint32_t;
typedef int vip_status_e;
#define VIP_SUCCESS 0

enum { VIP_BUFFER_FORMAT_FP32 = 0, VIP_BUFFER_FORMAT_FP16, VIP_BUFFER_FORMAT_UINT8, VIP_BUFFER_FORMAT_INT8, VIP_BUFFER_FORMAT_UINT16, VIP_BUFFER_FORMAT_INT16 };
enum { VIP_BUFFER_QUANTIZE_NONE = 0, VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT = 1, VIP_BUFFER_QUANTIZE_TF_ASYMM = 2 };
enum { VIP_BUFFER_MEMORY_TYPE_DEFAULT = 0 };
enum { VIP_BUFFER_OPER_TYPE_FLUSH = 0, VIP_BUFFER_OPER_TYPE_INVALIDATE = 1 };
enum { VIP_CREATE_NETWORK_FROM_MEMORY = 1 };
enum { VIP_NETWORK_PROP_INPUT_COUNT = 0, VIP_NETWORK_PROP_OUTPUT_COUNT = 1 };
enum { VIP_BUFFER_PROP_DATA_FORMAT = 0, VIP_BUFFER_PROP_NUM_OF_DIMENSION, VIP_BUFFER_PROP_SIZES_OF_DIMENSION, VIP_BUFFER_PROP_QUANT_FORMAT,
       VIP_BUFFER_PROP_FIXED_POINT_POS, VIP_BUFFER_PROP_TF_SCALE, VIP_BUFFER_PROP_TF_ZERO_POINT };

typedef struct {
    uint32_t num_of_dims;
    uint32_t sizes[6];
    uint32_t data_format;
    uint32_t quant_format;
    union { struct { int32_t fixed_point_pos; } dfp; struct { float scale; int32_t zeroPoint; } affine; } quant_data;
    uint32_t memory_type;
} vip_buffer_create_params_t;

typedef struct ort_net *vip_network;
typedef struct ort_buf *vip_buffer;

extern const char *ort_next_path;   // blk_load 가 vip_create_network 직전에 블록 ONNX 경로를 넣음

vip_status_e vip_init(void);
vip_status_e vip_create_network(const void *data, size_t size, int type, vip_network *net);
vip_status_e vip_query_network(vip_network net, int prop, void *value);
vip_status_e vip_query_input(vip_network net, int index, int prop, void *value);
vip_status_e vip_query_output(vip_network net, int index, int prop, void *value);
vip_status_e vip_create_buffer(const vip_buffer_create_params_t *p, int size_of_param, vip_buffer *buf);
uint32_t vip_get_buffer_size(vip_buffer buf);
vip_status_e vip_prepare_network(vip_network net);
vip_status_e vip_set_input(vip_network net, int index, vip_buffer buf);
vip_status_e vip_set_output(vip_network net, int index, vip_buffer buf);
void *vip_map_buffer(vip_buffer buf);
vip_status_e vip_flush_buffer(vip_buffer buf, int type);
vip_status_e vip_run_network(vip_network net);
