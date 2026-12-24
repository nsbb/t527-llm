// vip_ort.h 구현: 블록 하나 = onnxruntime 세션 하나. 입출력 양자화는 <블록>.io 에서 읽음.
// env: KORT_TH = 스레드 수(기본 4)
#include "vip_ort.h"
#include "onnxruntime_c_api.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MX 8
const char *ort_next_path;
static const OrtApi *G;
static OrtEnv *env;
static OrtSessionOptions *so;
static OrtMemoryInfo *mi;
#define CK(x) do { OrtStatus *st_ = (x); if (st_) { fprintf(stderr, "ORT: %s (%s)\n", G->GetErrorMessage(st_), #x); exit(9); } } while (0)

typedef struct { char name[64]; int i16; float sc; int zp; int nd; int64_t shape[6]; size_t n; } io_t;
struct ort_buf { void *p; size_t bytes; };
struct ort_net {
    OrtSession *s; int nin, nout; io_t in[MX], out[MX]; char path[512]; int dumped;
    struct ort_buf *ib[MX], *ob[MX];
    float *fi[MX], *fo[MX]; OrtValue *vi[MX], *vo[MX];
    const char *inames[MX], *onames[MX];
};

vip_status_e vip_init(void) {
    if (G) return 0;
    G = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    CK(G->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "kort", &env));
    CK(G->CreateSessionOptions(&so));
    int th = getenv("KORT_TH") ? atoi(getenv("KORT_TH")) : 4;
    CK(G->SetIntraOpNumThreads(so, th));
    CK(G->SetInterOpNumThreads(so, 1));
    CK(G->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    CK(G->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
    return 0;
}

vip_status_e vip_create_network(const void *data, size_t size, int type, vip_network *out) {
    (void)data; (void)size; (void)type;
    struct ort_net *n = calloc(1, sizeof(*n));
    CK(G->CreateSession(env, ort_next_path, so, &n->s));
    snprintf(n->path, sizeof n->path, "%s", ort_next_path);
    char io[1024]; snprintf(io, sizeof io, "%s", ort_next_path);
    char *dot = strrchr(io, '.'); strcpy(dot, ".io");
    FILE *f = fopen(io, "r"); if (!f) { fprintf(stderr, "open %s failed\n", io); exit(9); }
    char kind[8], fmt[8];
    io_t t;
    while (fscanf(f, "%7s %63s %7s %f %d %d", kind, t.name, fmt, &t.sc, &t.zp, &t.nd) == 6) {
        t.n = 1; for (int k = 0; k < t.nd; k++) { long long d; if (fscanf(f, "%lld", &d) != 1) exit(9); t.shape[k] = d; t.n *= d; }
        t.i16 = !strcmp(fmt, "i16");
        if (!strcmp(kind, "in")) n->in[n->nin++] = t; else n->out[n->nout++] = t;
    }
    fclose(f);
    for (int i = 0; i < n->nin; i++) n->inames[i] = n->in[i].name;
    for (int i = 0; i < n->nout; i++) n->onames[i] = n->out[i].name;
    *out = n; return 0;
}

vip_status_e vip_query_network(vip_network n, int prop, void *v) { *(uint32_t *)v = prop == VIP_NETWORK_PROP_INPUT_COUNT ? n->nin : n->nout; return 0; }

static void qq(const io_t *t, int prop, void *v) {
    switch (prop) {
    case VIP_BUFFER_PROP_DATA_FORMAT: *(uint32_t *)v = t->i16 ? VIP_BUFFER_FORMAT_INT16 : VIP_BUFFER_FORMAT_UINT8; break;
    case VIP_BUFFER_PROP_NUM_OF_DIMENSION: *(uint32_t *)v = t->nd; break;
    case VIP_BUFFER_PROP_SIZES_OF_DIMENSION: for (int k = 0; k < t->nd; k++) ((uint32_t *)v)[k] = (uint32_t)t->shape[t->nd - 1 - k]; break;   // NB 순서(역순)
    case VIP_BUFFER_PROP_QUANT_FORMAT: *(uint32_t *)v = t->i16 ? VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT : VIP_BUFFER_QUANTIZE_TF_ASYMM; break;
    case VIP_BUFFER_PROP_FIXED_POINT_POS: *(int32_t *)v = t->i16 ? (int32_t)lrint(-log2(t->sc)) : 0; break;
    case VIP_BUFFER_PROP_TF_SCALE: *(float *)v = t->sc; break;
    case VIP_BUFFER_PROP_TF_ZERO_POINT: *(int32_t *)v = t->zp; break;
    }
}
vip_status_e vip_query_input(vip_network n, int i, int prop, void *v) { qq(&n->in[i], prop, v); return 0; }
vip_status_e vip_query_output(vip_network n, int i, int prop, void *v) { qq(&n->out[i], prop, v); return 0; }

vip_status_e vip_create_buffer(const vip_buffer_create_params_t *p, int sz, vip_buffer *b) {
    (void)sz; size_t n = 1; for (unsigned k = 0; k < p->num_of_dims; k++) n *= p->sizes[k];
    struct ort_buf *x = malloc(sizeof(*x)); x->bytes = n * (p->data_format == VIP_BUFFER_FORMAT_INT16 ? 2 : 1); x->p = calloc(1, x->bytes);
    *b = x; return 0;
}
uint32_t vip_get_buffer_size(vip_buffer b) { return (uint32_t)b->bytes; }
void *vip_map_buffer(vip_buffer b) { return b->p; }
vip_status_e vip_flush_buffer(vip_buffer b, int t) { (void)b; (void)t; return 0; }
vip_status_e vip_set_input(vip_network n, int i, vip_buffer b) { n->ib[i] = b; return 0; }
vip_status_e vip_set_output(vip_network n, int i, vip_buffer b) { n->ob[i] = b; return 0; }

vip_status_e vip_prepare_network(vip_network n) {
    for (int i = 0; i < n->nin; i++) {
        n->fi[i] = malloc(n->in[i].n * 4);
        CK(G->CreateTensorWithDataAsOrtValue(mi, n->fi[i], n->in[i].n * 4, n->in[i].shape, n->in[i].nd, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &n->vi[i]));
    }
    for (int i = 0; i < n->nout; i++) {
        n->fo[i] = malloc(n->out[i].n * 4);
        CK(G->CreateTensorWithDataAsOrtValue(mi, n->fo[i], n->out[i].n * 4, n->out[i].shape, n->out[i].nd, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &n->vo[i]));
    }
    return 0;
}

vip_status_e vip_run_network(vip_network n) {
    for (int i = 0; i < n->nin; i++) {   // 정수 버퍼 → 실수 (NPU 입력과 같은 값)
        const io_t *t = &n->in[i]; float *y = n->fi[i];
        if (t->i16) { const int16_t *s = n->ib[i]->p; for (size_t k = 0; k < t->n; k++) y[k] = s[k] * t->sc; }
        else { const uint8_t *s = n->ib[i]->p; for (size_t k = 0; k < t->n; k++) y[k] = (s[k] - t->zp) * t->sc; }
    }
    const char *dp = getenv("KORT_DUMP");   // 디버그: 이 이름이 들어간 블록의 첫 실행 입력을 <블록>.in<i>.f32 로 저장
    if (dp && !n->dumped && strstr(n->path, dp)) {
        for (int i = 0; i < n->nin; i++) { char fn[600]; snprintf(fn, sizeof fn, "%s.in%d.f32", n->path, i); FILE *f = fopen(fn, "wb"); fwrite(n->fi[i], 4, n->in[i].n, f); fclose(f); }
        n->dumped = 1;
    }
    CK(G->Run(n->s, NULL, n->inames, (const OrtValue *const *)n->vi, n->nin, n->onames, n->nout, n->vo));
    for (int i = 0; i < n->nout; i++) {   // 실수 → 같은 형식 정수 (그래프 끝 Q/DQ 를 거친 값이라 정확히 떨어짐)
        const io_t *t = &n->out[i]; const float *x = n->fo[i];
        if (t->i16) { int16_t *d = n->ob[i]->p; for (size_t k = 0; k < t->n; k++) { long v = lrintf(x[k] / t->sc); d[k] = v < -32768 ? -32768 : v > 32767 ? 32767 : v; } }
        else { uint8_t *d = n->ob[i]->p; for (size_t k = 0; k < t->n; k++) { long v = lrintf(x[k] / t->sc) + t->zp; d[k] = v < 0 ? 0 : v > 255 ? 255 : v; } }
    }
    return 0;
}
