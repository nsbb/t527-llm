// 통짜 ONNX(KV 캐시 입출력) CPU 실행기: cpu_ids(llama.cpp)와 같은 prompts.bin·출력 형식·측정 항목.
// usage: ort_full <model.onnx> <prompts.bin> <out.txt> <count> <max_new> <threads> [eos ids...]
// 모델 입력: input_ids int64 [1,S], past_k/past_v float [L,KVH,P,HD] / 출력: logits [1,V], present_k/present_v
#include "onnxruntime_c_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include <unistd.h>
static const OrtApi *G;
#define CK(x) do { OrtStatus *s_ = (x); if (s_) { fprintf(stderr, "ORT: %s (line %d)\n", G->GetErrorMessage(s_), __LINE__); exit(9); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long kb(const char *key) { FILE *f = fopen("/proc/self/status", "r"); char l[256]; long v = -1; size_t k = strlen(key);
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, k)) { v = atol(l + k + 1); break; } fclose(f); return v; }
int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 1; }
    int cnt = atoi(argv[4]), max_new = atoi(argv[5]), th = atoi(argv[6]); int eos[8], neos = 0;
    for (int i = 7; i < argc && neos < 8; i++) eos[neos++] = atoi(argv[i]);
    setvbuf(stdout, NULL, _IONBF, 0);
    G = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env; CK(G->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "full", &env));
    OrtSessionOptions *so; CK(G->CreateSessionOptions(&so));
    CK(G->SetIntraOpNumThreads(so, th)); CK(G->SetInterOpNumThreads(so, 1));
    CK(G->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    double tl = now(); OrtSession *s; CK(G->CreateSession(env, argv[1], so, &s));
    OrtAllocator *al; CK(G->GetAllocatorWithDefaultOptions(&al));
    // past_k 모양에서 L, KVH, HD 읽기
    OrtTypeInfo *ti; CK(G->SessionGetInputTypeInfo(s, 1, &ti)); const OrtTensorTypeAndShapeInfo *tsi; CK(G->CastTypeInfoToTensorInfo(ti, &tsi));
    int64_t kd[4]; CK(G->GetDimensions(tsi, kd, 4)); G->ReleaseTypeInfo(ti);
    printf("load %.2fs threads %d RSS %ld MB  L=%lld KVH=%lld HD=%lld\n", now() - tl, th, kb("VmRSS") / 1024, (long long)kd[0], (long long)kd[1], (long long)kd[3]);
    const char *in_n[] = {"input_ids", "past_k", "past_v"}, *out_n[] = {"logits", "present_k", "present_v"};
    OrtMemoryInfo *mi; CK(G->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
    FILE *pf = fopen(argv[2], "rb"); int np; fread(&np, 4, 1, pf); FILE *out = fopen(argv[3], "w");
    double sttft = 0, stps = 0; int nd = 0;
    for (int pi = 0; pi < np && pi < cnt; pi++) {
        int n; fread(&n, 4, 1, pf); int32_t *ids32 = malloc(4 * n); fread(ids32, 4, n, pf);
        int64_t *ids = malloc(8 * n); for (int i = 0; i < n; i++) ids[i] = ids32[i];
        int64_t z[4] = {kd[0], kd[1], 0, kd[3]};
        OrtValue *pk, *pv; CK(G->CreateTensorAsOrtValue(al, z, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &pk)); CK(G->CreateTensorAsOrtValue(al, z, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &pv));
        int64_t tok1; int64_t *cur = ids; int64_t S = n;
        double t0 = now(), ttft = 0; int ngen = 0; fprintf(out, "%d", pi);
        while (1) {
            int64_t sh[2] = {1, S}; OrtValue *iv; CK(G->CreateTensorWithDataAsOrtValue(mi, cur, 8 * S, sh, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &iv));
            const OrtValue *ins[3] = {iv, pk, pv}; OrtValue *outs[3] = {NULL, NULL, NULL};
            CK(G->Run(s, NULL, in_n, ins, 3, out_n, 3, outs));
            G->ReleaseValue(iv); G->ReleaseValue(pk); G->ReleaseValue(pv); pk = outs[1]; pv = outs[2];
            float *lg; CK(G->GetTensorMutableData(outs[0], (void **)&lg));
            OrtTensorTypeAndShapeInfo *li; CK(G->GetTensorTypeAndShape(outs[0], &li)); size_t V; CK(G->GetTensorShapeElementCount(li, &V)); G->ReleaseTensorTypeAndShapeInfo(li);
            int a = 0; for (size_t v = 1; v < V; v++) if (lg[v] > lg[a]) a = (int)v;
            G->ReleaseValue(outs[0]);
            if (!ngen) ttft = now() - t0;
            fprintf(out, " %d", a); ngen++;
            int stop = 0; for (int e = 0; e < neos; e++) stop |= a == eos[e];
            if (stop || ngen >= max_new) break;
            tok1 = a; cur = &tok1; S = 1;
        }
        G->ReleaseValue(pk); G->ReleaseValue(pv);
        fprintf(out, "\n"); fflush(out);
        double dt = now() - t0, tps = ngen > 1 ? (ngen - 1) / (dt - ttft) : 0;
        printf("[%d] prompt %d tok ttft %.2fs gen %d tok %.2fs gen_tps %.2f\n", pi + 1, n, ttft, ngen, dt, tps); fflush(stdout);
        sttft += ttft; stps += tps; nd++; free(ids); free(ids32);
    }
    { struct rusage ru; getrusage(RUSAGE_SELF, &ru);
      printf("AVG ttft %.2fs gen_tps %.2f | peak RSS(VmHWM) %ld MB | major faults %ld\n", sttft / nd, stps / nd, kb("VmHWM") / 1024, ru.ru_majflt); }
    fflush(stdout); fflush(out); _exit(0);   // ORT 종료 정리 중 안드로이드에서 abort(FORTIFY mutex) → 정리 없이 끝냄
}
