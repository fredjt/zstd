/*
 * H2D bandwidth probe (pinned host memory).
 *
 * Used during the G10/G19 work to size the pinned staging buffers : measures
 * cudaHostRegister cost and cudaMemcpyAsync H2D bandwidth per allocation size.
 *
 * Build (repository root) :
 *   nvcc -O2 -arch=native tests/perf/h2d_bw.cu -o tests/perf/h2d_bw
 * Run : tests/perf/h2d_bw   (prints one line per size)
 */
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <time.h>
static double now(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec/1e9;}
int main(){
    for (size_t mb = 1; mb <= 1024; mb *= 2) {
        size_t const n = mb*1024*1024;
        void* p = malloc(n);
        double t0 = now();
        cudaError_t e = cudaHostRegister(p, n, cudaHostRegisterDefault);
        double t1 = now();
        void* d; cudaMalloc(&d, n);
        cudaStream_t s; cudaStreamCreate(&s);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaMemcpyAsync(d, p, n, cudaMemcpyHostToDevice, s);
        cudaEventRecord(a, s);
        cudaMemcpyAsync(d, p, n, cudaMemcpyHostToDevice, s);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        double t2 = now();
        cudaHostUnregister(p);
        double t3 = now();
        printf("size=%4zuMB register=%.3fms H2D=%.3fms (%.1f GB/s) unregister=%.3fms err=%s\n",
               mb, (t1-t0)*1e3, ms, (double)n/ms/1e6, (t3-t2)*1e3, cudaGetErrorString(e));
        cudaFree(d); free(p);
    }
    return 0;
}
