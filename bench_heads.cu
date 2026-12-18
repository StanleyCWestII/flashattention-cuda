// Multi-head benchmark harness. Not part of the kernel.
// One launch per measurement, ((T + BR - 1) / BR) * H blocks, best of 20 after warmup.
// Starts with ~1 s of work so the GPU leaves its idle clock state before timing.

#include <cstdio>
#include <cuda_runtime.h>

#include "flashattention.cu"

int main()
{
    const int TMAX = 4096, HMAX = 32;
    size_t n = (size_t)HMAX * TMAX * D;
    float *q, *k, *v, *o;
    cudaMalloc(&q, n*4); cudaMalloc(&k, n*4); cudaMalloc(&v, n*4); cudaMalloc(&o, n*4);
    cudaMemset(q, 0, n*4); cudaMemset(k, 0, n*4); cudaMemset(v, 0, n*4);

    for (int r = 0; r < 60; ++r) flashAttention<<<((TMAX + BR - 1) / BR) * HMAX, TH>>>(q, k, v, o, TMAX);
    cudaDeviceSynchronize();

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("%s   BR=%d TH=%d D=%d, FP32\n\n", prop.name, BR, TH, D);
    printf("H    T      ms        TFLOP/s\n");
    for (int H : {1, 16, 32}) for (int T : {512, 1024, 2048, 4096})
    {
        int blocks = ((T + BR - 1) / BR) * H;
        for (int w = 0; w < 3; ++w) flashAttention<<<blocks, TH>>>(q, k, v, o, T);
        float best = 1e30f;
        for (int r = 0; r < 20; ++r)
        {
            cudaEventRecord(a);
            flashAttention<<<blocks, TH>>>(q, k, v, o, T);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
        }
        double flops = 4.0 * H * (double)T * T * D;     // QK^T and PV, per head
        printf("%-4d %-6d %-9.3f %.2f\n", H, T, best, flops / (best * 1e-3) / 1e12);
    }
    return 0;
}
