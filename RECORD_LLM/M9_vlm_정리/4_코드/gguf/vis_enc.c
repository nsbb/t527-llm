// 앱용 이미지 인코더 실행기 (onnxruntime CPU, APK 안 libvisenc.so): 사진 1장 pixel_values → 이미지 임베딩 파일.
// usage: vis_enc <vis_q8.onnx> <pv.f32 [196x1536]> <out.f32 [49x1280]> [threads=4]
// 출력(stdout): "VIS load <초> run <초> rows <n>" 또는 "VIS fail <이유>"
#include "onnxruntime_c_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
static const OrtApi *G;
#define CK(x) do { OrtStatus *s_ = (x); if (s_) { printf("VIS fail %s\n", G->GetErrorMessage(s_)); fflush(stdout); _exit(9); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    if (argc < 4) { printf("VIS fail usage\n"); return 1; }
    int th = argc > 4 ? atoi(argv[4]) : 4;
    size_t N = 196 * 1536; float *pv = malloc(4 * N);
    FILE *f = fopen(argv[2], "rb"); if (!f || fread(pv, 4, N, f) != N) { printf("VIS fail read %s\n", argv[2]); return 2; } fclose(f);
    G = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    double t0 = now();
    OrtEnv *env; CK(G->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "vis", &env));
    OrtSessionOptions *so; CK(G->CreateSessionOptions(&so));
    CK(G->SetIntraOpNumThreads(so, th)); CK(G->SetInterOpNumThreads(so, 1));
    CK(G->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    OrtSession *s; CK(G->CreateSession(env, argv[1], so, &s));
    double t1 = now();
    OrtMemoryInfo *mi; CK(G->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
    const char *in_n[] = {"pixel_values"}, *out_n[] = {"image_embeds"};
    int64_t sh[3] = {1, 196, 1536};
    OrtValue *iv; CK(G->CreateTensorWithDataAsOrtValue(mi, pv, 4 * N, sh, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &iv));
    OrtValue *ov = NULL; CK(G->Run(s, NULL, in_n, (const OrtValue *const *)&iv, 1, out_n, 1, &ov));
    double t2 = now();
    float *y; CK(G->GetTensorMutableData(ov, (void **)&y));
    OrtTensorTypeAndShapeInfo *ti; CK(G->GetTensorTypeAndShape(ov, &ti)); size_t M; CK(G->GetTensorShapeElementCount(ti, &M));
    char tmp[1024]; snprintf(tmp, sizeof tmp, "%s.tmp", argv[3]);
    FILE *o = fopen(tmp, "wb"); if (!o || fwrite(y, 4, M, o) != M) { printf("VIS fail write\n"); return 3; } fclose(o); rename(tmp, argv[3]);
    printf("VIS load %.2f run %.2f rows %zu\n", t1 - t0, t2 - t1, M / 1280); fflush(stdout);
    _exit(0);
}
