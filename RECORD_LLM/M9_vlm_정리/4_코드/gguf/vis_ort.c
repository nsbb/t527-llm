// 이미지 인코더 CPU 실행기 (onnxruntime): 사진별 pixel_values(.f32, [1,196,1536]) → 이미지 임베딩(.f32, [49,1280]) + 시간·메모리.
// usage: vis_ort <vis.onnx> <pv_dir> <out_dir> <threads> [n_img=6] [repeat=1]   (pv_dir/home<k>.f32 → out_dir/home<k>.f32)
#include "onnxruntime_c_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static const OrtApi *G;
#define CK(x) do { OrtStatus *s_ = (x); if (s_) { fprintf(stderr, "ORT: %s (line %d)\n", G->GetErrorMessage(s_), __LINE__); exit(9); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long kb(const char *key) { FILE *f = fopen("/proc/self/status", "r"); char l[256]; long v = -1; size_t k = strlen(key);
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, k)) { v = atol(l + k + 1); break; } fclose(f); return v; }
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 1; }
    int th = atoi(argv[4]), nimg = argc > 5 ? atoi(argv[5]) : 6, rep = argc > 6 ? atoi(argv[6]) : 1;
    setvbuf(stdout, NULL, _IONBF, 0);
    G = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env; CK(G->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "vis", &env));
    OrtSessionOptions *so; CK(G->CreateSessionOptions(&so));
    CK(G->SetIntraOpNumThreads(so, th)); CK(G->SetInterOpNumThreads(so, 1));
    CK(G->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    double tl = now(); OrtSession *s; CK(G->CreateSession(env, argv[1], so, &s));
    printf("load %.2fs threads %d RSS %ld MB\n", now() - tl, th, kb("VmRSS") / 1024);
    OrtMemoryInfo *mi; CK(G->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
    const char *in_n[] = {"pixel_values"}, *out_n[] = {"image_embeds"};
    int64_t sh[3] = {1, 196, 1536}; size_t N = 196 * 1536; float *pv = malloc(4 * N);
    double st = 0; int nr = 0;
    for (int k = 1; k <= nimg; k++) {
        char fn[512]; snprintf(fn, sizeof fn, "%s/home%d.f32", argv[2], k);
        FILE *f = fopen(fn, "rb"); if (!f || fread(pv, 4, N, f) != N) { fprintf(stderr, "read fail %s\n", fn); return 2; } fclose(f);
        for (int r = 0; r < rep; r++) {
            OrtValue *iv; CK(G->CreateTensorWithDataAsOrtValue(mi, pv, 4 * N, sh, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &iv));
            OrtValue *ov = NULL; double t0 = now();
            CK(G->Run(s, NULL, in_n, (const OrtValue *const *)&iv, 1, out_n, 1, &ov));
            double dt = now() - t0; st += dt; nr++;
            float *y; CK(G->GetTensorMutableData(ov, (void **)&y));
            OrtTensorTypeAndShapeInfo *ti; CK(G->GetTensorTypeAndShape(ov, &ti)); size_t M; CK(G->GetTensorShapeElementCount(ti, &M)); G->ReleaseTensorTypeAndShapeInfo(ti);
            if (r == 0) { snprintf(fn, sizeof fn, "%s/home%d.f32", argv[3], k); FILE *o = fopen(fn, "wb"); fwrite(y, 4, M, o); fclose(o); }
            printf("[home%d] image %.2fs (%zu floats)\n", k, dt, M);
            G->ReleaseValue(ov); G->ReleaseValue(iv);
        }
    }
    printf("AVG image %.2fs | peak RSS(VmHWM) %ld MB\n", st / nr, kb("VmHWM") / 1024);
    fflush(stdout); _exit(0);
}
