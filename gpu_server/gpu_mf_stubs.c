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
#include <stdio.h>
#include <stdlib.h>

#include "zstd_gpu_mf_remote.h"   /* G43 phase 2b : the remote-transport entry points (G45 added the eighth, loadDict) */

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

/* ------------------------------------------------------------------------
 * G43 phase 2b : the remote match-finder transport
 * (lib/compress/zstd_gpu_mf_remote.c) is library-only. The daemon and the
 * comparison tools compile zstd_cuda_matchfinder.cu directly, and since
 * phase 2b the .cu dispatches remote contexts through these entry points ;
 * these builds never create one - the daemon hosts the real match finder,
 * gpu_mf_local is the in-process reference - so ZSTD_gpuMfRemote_wanted()
 * returns 0 and every match finder here has remoteFd == -1 : the stubs
 * below keep the link whole and are unreachable. Should one ever be
 * reached, they report and degrade quietly (create yields a NULL match
 * finder -> the caller falls back to the CPU) ; nothing here may abort a
 * daemon that is serving live sessions.
 * ---------------------------------------------------------------------- */

static void remote_stub_unreachable(const char* op)
{
    fprintf(stderr, "zstd: internal error : %s reached in a daemon/tool build "
                    "(the remote match finder is library-only)\n", op);
}

int ZSTD_gpuMfRemote_wanted(void)
{
    return 0;   /* these builds never act as a remote client */
}

int ZSTD_gpuMfRemote_giveUp(void)
{
    return 0;
}

size_t ZSTD_gpuMfRemote_create(ZSTD_GpuMatchFinder** outMF,
                               ZSTD_GpuCompressionParameters const* cParams,
                               size_t srcSizeHint)
{
    (void)cParams; (void)srcSizeHint;
    remote_stub_unreachable("ZSTD_gpuMfRemote_create");
    if (outMF) *outMF = NULL;   /* NULL match finder -> the caller falls back to the CPU */
    return 0;
}

size_t ZSTD_gpuMfRemote_chunkBegin(ZSTD_GpuMatchFinder* gpuMF,
                                   void const* src, size_t srcSize)
{
    (void)gpuMF; (void)src; (void)srcSize;
    remote_stub_unreachable("ZSTD_gpuMfRemote_chunkBegin");
    return 0;
}

size_t ZSTD_gpuMfRemote_nextBlock(ZSTD_GpuMatchFinder* gpuMF,
                                  ZSTD_GpuSequence* dst, size_t dstCapacity)
{
    (void)gpuMF; (void)dst; (void)dstCapacity;
    remote_stub_unreachable("ZSTD_gpuMfRemote_nextBlock");
    return 0;
}

size_t ZSTD_gpuMfRemote_block(ZSTD_GpuMatchFinder* gpuMF,
                              ZSTD_GpuSequence* dst, size_t dstCapacity,
                              void const* src, size_t srcSize)
{
    (void)gpuMF; (void)dst; (void)dstCapacity; (void)src; (void)srcSize;
    remote_stub_unreachable("ZSTD_gpuMfRemote_block");
    return 0;
}

size_t ZSTD_gpuMfRemote_reset(ZSTD_GpuMatchFinder* gpuMF)
{
    (void)gpuMF;
    remote_stub_unreachable("ZSTD_gpuMfRemote_reset");
    return 0;
}

/* G45 : the dict-injection entry point. The daemon hosts a local match
 * finder (remoteFd == -1), so the .cu's remote dispatch never reaches
 * this; returning 0 keeps a (theoretical) reach graceful : the frame
 * continues without dict matches instead of failing. */
size_t ZSTD_gpuMfRemote_loadDict(ZSTD_GpuMatchFinder* gpuMF,
                                 const void* dictSrc, size_t dictSize)
{
    (void)gpuMF; (void)dictSrc; (void)dictSize;
    remote_stub_unreachable("ZSTD_gpuMfRemote_loadDict");
    return 0;
}

void ZSTD_gpuMfRemote_release(ZSTD_GpuMatchFinder* gpuMF)
{
    remote_stub_unreachable("ZSTD_gpuMfRemote_release");
    free(gpuMF);   /* match the real release's ownership : the caller's MF is gone */
}

/* G62 : the shared pipeline, idem */
size_t ZSTD_gpuMfRemote_pipeSubmit(ZSTD_GpuMatchFinder* gpuMF, unsigned* seqBuf)
{
    (void)gpuMF; (void)seqBuf;
    remote_stub_unreachable("ZSTD_gpuMfRemote_pipeSubmit");
    return (size_t)-1;
}

size_t ZSTD_gpuMfRemote_pipeWait(ZSTD_GpuMatchFinder* gpuMF, unsigned slot)
{
    (void)gpuMF; (void)slot;
    remote_stub_unreachable("ZSTD_gpuMfRemote_pipeWait");
    return (size_t)-1;
}

size_t ZSTD_gpuMfRemote_pipeReset(ZSTD_GpuMatchFinder* gpuMF)
{
    (void)gpuMF;
    remote_stub_unreachable("ZSTD_gpuMfRemote_pipeReset");
    return (size_t)-1;
}

size_t ZSTD_gpuMfRemote_pipeStartFrame(ZSTD_GpuMatchFinder* gpuMF)
{
    (void)gpuMF;
    remote_stub_unreachable("ZSTD_gpuMfRemote_pipeStartFrame");
    return (size_t)-1;
}

int ZSTD_gpuMfRemote_pipeIsDone(const ZSTD_GpuMatchFinder* gpuMF, unsigned slot)
{
    (void)gpuMF; (void)slot;
    return 0;
}
