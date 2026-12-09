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
 * gpu_mf_stubs.c - the three host-profiling helpers the GPU match finder
 * (lib/compress/zstd_cuda_matchfinder.cu) references but does not define.
 * The in-process build defines them in zstd_cuda_matchfinder_wrapper.c;
 * the daemon and the comparison tools do not link the wrapper, so they get
 * these no-op stubs instead (ZSTD_GPU_HOSTPROF stays off). ZSTD_gpuHostNow
 * keeps a real clock : the .cu calls it on every block even when profiling
 * is disabled, and a constant would be fine but a monotonic clock costs
 * ~20 ns and keeps the option of turning profiling on later.
 */

#include <time.h>

double ZSTD_gpuHostNow(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void ZSTD_gpuHostProfPhase(unsigned phase, double t0, double t1)
{
    (void)phase; (void)t0; (void)t1;
}

void ZSTD_gpuHostProfReport(void)
{
}
