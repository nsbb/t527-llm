// usage: vis_gguf <kanana_vis.gguf> <pv.f32> <out.f32> [threads=4] [gh=14] [gw=14]
// 출력: "VIS load <s> run <s> rows <n>" 또는 "VIS fail ..."  (vis_enc.c 와 같은 형식)
#include "vis_gguf.h"
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf pv.f32 out.f32 [threads] [gh] [gw]\n", argv[0]); return 2; }
    int th = argc > 4 ? atoi(argv[4]) : 4, gh = argc > 5 ? atoi(argv[5]) : 14, gw = argc > 6 ? atoi(argv[6]) : 14;
    ggml_log_set(NULL, NULL);
    double t0 = now(); visg *m = visg_load(argv[1], th);
    if (!m) { printf("VIS fail load %s\n", argv[1]); return 1; }
    double t1 = now(); int n = gh * gw, pw = (int)m->pe_w->ne[0];
    float *pv = (float *)malloc((size_t)n * pw * 4); FILE *f = fopen(argv[2], "rb");
    if (!f || fread(pv, 4, (size_t)n * pw, f) != (size_t)n * pw) { printf("VIS fail read %s\n", argv[2]); return 1; } fclose(f);
    int rows = n / (m->M * m->M); float *out = (float *)malloc((size_t)rows * m->out_D * 4);
    int rc = visg_encode(m, pv, gh, gw, out); double t2 = now();
    if (rc) { printf("VIS fail encode %d\n", rc); return 1; }
    char tmp[1024]; snprintf(tmp, sizeof tmp, "%s.tmp", argv[3]); f = fopen(tmp, "wb");
    if (!f || fwrite(out, 4, (size_t)rows * m->out_D, f) != (size_t)rows * m->out_D) { printf("VIS fail write\n"); return 1; }
    fclose(f); rename(tmp, argv[3]);
    printf("VIS load %.2f run %.2f rows %d\n", t1 - t0, t2 - t1, rows); fflush(stdout);
    _exit(0);
}
