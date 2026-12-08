/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */
/*
 * CPU match-finding cost probe.
 *
 * Used during the G6 analysis : compresses a synthetic rnd/rep buffer at one
 * level and reports total time and per-128KB-block cost, to compare the CPU
 * match finder against the GPU pipeline per block.
 *
 * Build (repository root, against a plain non-CUDA libzstd.a) :
 *   gcc -O2 -Ilib tests/perf/cpu_mf.c -o tests/perf/cpu_mf lib/libzstd.a -lpthread
 * On a ZSTD_CUDA=1 tree, libzstd.a also needs the compiled
 * zstd_cuda_matchfinder object and the CUDA runtime - see the full link
 * line in tests/perf/run_perf.sh.
 * Run : tests/perf/cpu_mf <level> <sizeMB> <rnd|rep>
 */
/* Measure CPU match finding (ZSTD_buildSeqStore) vs FSE (compressSequences) per 128KB block. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
static double now(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec/1e9;}
int main(int argc, char** argv) {
    int const lvl = atoi(argv[1]);
    size_t const n = (size_t)atoi(argv[2]) * 1024 * 1024;
    int const rnd = !strcmp(argv[3], "rnd");
    char* src = (char*)malloc(n);
    char* dst = (char*)malloc(ZSTD_compressBound(n));
    if (rnd) { unsigned s=12345; for (size_t i=0;i<n;i++){s=s*1103515245u+12345u; src[i]=(char)(s>>16);} }
    else { static const char pat[]="the quick brown fox jumps over the lazy dog. 0123456789. ";
            size_t const pl=sizeof(pat)-1; for (size_t i=0;i<n;i++) src[i]=pat[i%pl]; }
    ZSTD_CCtx* c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, lvl);
    /* warm-up */
    { ZSTD_CCtx* w = ZSTD_createCCtx(); ZSTD_CCtx_setParameter(w, ZSTD_c_compressionLevel, lvl);
      ZSTD_compress2(w, dst, ZSTD_compressBound(n), src, n); ZSTD_freeCCtx(w); }
    double t0 = now();
    size_t const r = ZSTD_compress2(c, dst, ZSTD_compressBound(n), src, n);
    double const dt = now() - t0;
    if ((int64_t)r < 0) { printf("ERROR %s\n", ZSTD_getErrorName(r)); return 1; }
    printf("cpu L%d %zuMB %s csize=%zu total=%.1f MiB/s (%.4f ms/block)\n", lvl, n>>20, rnd?"rnd":"rep",
           r, (double)n/dt/1e6, (double)dt/(n>>17)*1000.0);
    ZSTD_freeCCtx(c);
    return 0;
}
