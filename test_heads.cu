// Multi-head correctness harness. Not part of the kernel.
// Launches flashattention.cu once with ((T + BR - 1) / BR) * H blocks and checks
// every head against the CPU reference. Output is pre-filled with NaN so any
// element the kernel never writes shows up as a failure.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#include "flashattention.cu"

static void fill(float* p, size_t n, unsigned s)
{
    for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; p[i] = ((float)((s >> 8) & 0xFFFF) / 32768.0f) - 1.0f; }
}

static void reference(const float* Q, const float* K, const float* V, float* O, int T)
{
    float* r = (float*)malloc((size_t)T * sizeof(float));
    for (int i = 0; i < T; ++i)
    {
        float m = -INFINITY;
        for (int j = 0; j < T; ++j)
        {
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s += Q[(size_t)i*D + k] * K[(size_t)j*D + k];
            r[j] = s / sqrtf(D);
            if (r[j] > m) m = r[j];
        }
        float l = 0.0f;
        for (int j = 0; j < T; ++j) l += expf(r[j] - m);
        for (int k = 0; k < D; ++k)
        {
            float a = 0.0f;
            for (int j = 0; j < T; ++j) a += expf(r[j] - m) / l * V[(size_t)j*D + k];
            O[(size_t)i*D + k] = a;
        }
    }
    free(r);
}

int main()
{
    int Hs[] = {1, 3, 8};
    int Ts[] = {1, 31, 32, 33, 63, 64, 65, 200, 512, 1000};
    int bad = 0;

    printf("BR=%d  TH=%d  D=%d\n\n", BR, TH, D);
    printf("H   T      blocks  worst error  result\n");
    for (int H : Hs) for (int T : Ts)
    {
        size_t n = (size_t)H * T * D;
        float *q = (float*)malloc(n*4), *k = (float*)malloc(n*4), *v = (float*)malloc(n*4);
        float *o = (float*)malloc(n*4), *r = (float*)malloc(n*4);
        fill(q, n, 1); fill(k, n, 2); fill(v, n, 3);

        float *dq, *dk, *dv, *dO;
        cudaMalloc(&dq, n*4); cudaMalloc(&dk, n*4); cudaMalloc(&dv, n*4); cudaMalloc(&dO, n*4);
        cudaMemcpy(dq, q, n*4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, k, n*4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v, n*4, cudaMemcpyHostToDevice);
        cudaMemset(dO, 0xFF, n*4);                       // NaN: unwritten output fails

        int blocks = ((T + BR - 1) / BR) * H;
        flashAttention<<<blocks, TH>>>(dq, dk, dv, dO, T);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("%-3d %-6d CUDA error: %s\n", H, T, cudaGetErrorString(e)); return 1; }
        cudaMemcpy(o, dO, n*4, cudaMemcpyDeviceToHost);

        for (int h = 0; h < H; ++h) { size_t off = (size_t)h * T * D; reference(q + off, k + off, v + off, r + off, T); }
        float worst = 0.0f; bool nan = false;
        for (size_t i = 0; i < n; ++i)
        {
            if (std::isnan(o[i])) { nan = true; break; }
            float d = fabsf(o[i] - r[i]); if (d > worst) worst = d;
        }
        bool ok = !nan && worst < 1e-4f;
        if (!ok) ++bad;
        if (nan) printf("%-3d %-6d %-7d %-12s FAIL\n", H, T, blocks, "NaN");
        else     printf("%-3d %-6d %-7d %-12.2e %s\n", H, T, blocks, worst, ok ? "ok" : "FAIL");

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dO);
        free(q); free(k); free(v); free(o); free(r);
    }
    printf("\n%s\n", bad ? "HEADS BROKEN" : "all heads match");
    return bad != 0;
}
