// Profiling harness (mine, not part of the kernel).
// One warmup launch, then ONE profiled launch: H=16 heads, T=4096, D=64.
#include <cstdio>
#include <cuda_runtime.h>
#include "../flashattention.cu"
int main(){
  const int T = 4096, H = 16;
  size_t n = (size_t)H * T * D;
  float *q, *k, *v, *o;
  cudaMalloc(&q, n*4); cudaMalloc(&k, n*4); cudaMalloc(&v, n*4); cudaMalloc(&o, n*4);
  float* h = (float*)malloc(n*4);
  unsigned s = 1; for (size_t i = 0; i < n; ++i) { s = s*1664525u + 1013904223u; h[i] = ((float)((s>>8)&0xFFFF)/32768.0f) - 1.0f; }
  cudaMemcpy(q, h, n*4, cudaMemcpyHostToDevice); cudaMemcpy(k, h, n*4, cudaMemcpyHostToDevice); cudaMemcpy(v, h, n*4, cudaMemcpyHostToDevice);
  int grid = ((T + BR - 1) / BR) * H;
  flashAttention<<<grid, TH>>>(q, k, v, o, T);   // launch 0: warmup
  flashAttention<<<grid, TH>>>(q, k, v, o, T);   // launch 1: the one ncu profiles
  cudaError_t e = cudaDeviceSynchronize();
  printf("grid %d blocks x %d threads, H=%d T=%d: %s\n", grid, TH, H, T, cudaGetErrorString(e));
  return 0;
}
