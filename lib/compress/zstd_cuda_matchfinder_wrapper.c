/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

/**
 * @file zstd_cuda_matchfinder_wrapper.c
 * @brief C wrapper for GPU-accelerated match finding in zstd.
 *
 * This file provides the C interface that bridges the CUDA implementation
 * with zstd's internal compression flow. It handles:
 * - GPU context management (creation, initialization, destruction)
 * - Integration with ZSTD_buildSeqStore for GPU-accelerated compression
 */

/* clock_gettime() (host profiling) is hidden by strict -std=c99 without a
 * feature-test macro, which must precede every system include. Guarded so an
 * externally supplied -D_GNU_SOURCE wins. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
# define _GNU_SOURCE 1
#endif

#include "zstd_compress_internal.h"
#include "zstd_cuda_matchfinder.h"

/* ======================================================================== */
/* Local definitions for types not exposed in public headers                 */
/* ======================================================================== */

/* ZSTDbss_compress/ZSTDbss_noCompress are local typedefs in zstd_compress.c */
typedef enum { ZSTDbss_compress, ZSTDbss_noCompress } ZSTD_BuildSeqStore_e;

/* Inline version of ZSTD_storeLastLiterals (static in zstd_compress.c) */
static void ZSTD_storeLastLiterals_gpu(SeqStore_t* seqStorePtr, const BYTE* anchor, size_t lastLLSize)
{
    ZSTD_memcpy(seqStorePtr->lit, anchor, lastLLSize);
    seqStorePtr->lit += lastLLSize;
}

/* Same as ZSTD_finalizeOffBase (static in zstd_compress.c) : the repcode for
 * @rawOffset when it is one of the repeat offsets, the plain offBase if not. */
static U32 ZSTD_finalizeOffBase_gpu(U32 rawOffset, const U32 rep[ZSTD_REP_NUM], U32 ll0)
{
    if (!ll0 && rawOffset == rep[0]) return REPCODE1_TO_OFFBASE;
    if (rawOffset == rep[1]) return REPCODE_TO_OFFBASE(2 - ll0);
    if (rawOffset == rep[2]) return REPCODE_TO_OFFBASE(3 - ll0);
    if (ll0 && rawOffset == rep[0] - 1) return REPCODE3_TO_OFFBASE;
    return OFFSET_TO_OFFBASE(rawOffset);
}

/* ======================================================================== */
/* G20 host-side profiling (ZSTD_GPU_HOSTPROF=1)                            */
/* ======================================================================== */
/*
 * The device profile (ZSTD_GPU_PROFILE) measures the GPU phases. This
 * measures the host-side phases of the same per-block path, to answer where
 * the host time goes : is the host simply waiting on the GPU pipeline
 * (confirming the device compute floor, G6), or is there host compute
 * (the seqstore build) worth removing ? Phases (seconds, printed per 128 KB
 * block when the match finder is freed) :
 *   0 total    : whole ZSTD_buildSeqStore_gpu (from just before the
 *                match-finding call to the end)
 *   1 gpuCall  : the match-finding call (chunk or sync) - host time spent
 *                inside it, i.e. waiting on the GPU pipeline
 *   2 seqStore : seqstore reset + sequence conversion + literal copy
 *   3 stage    : (chunk mode) look-ahead staging of blocks into the batch
 *                buffers (host memcpy)
 *   4 submit   : (chunk mode) batch submission (H2D + kernel launches)
 *   5 wait     : (chunk mode) the per-block wait on the GPU pipeline
 */
#include <stdio.h>
#include <time.h>
static double gpuHostNowW(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static double   g_hp[6];
static unsigned g_hpBlocks;
static int      g_hpOn = -1;
static int gpuHostProfOn(void)
{
    if (g_hpOn < 0) g_hpOn = (getenv("ZSTD_GPU_HOSTPROF") != NULL);
    return g_hpOn;
}
/* G20.2 : phase accumulators callable from the .cu chunk path. */
double ZSTD_gpuHostNow(void) { return gpuHostNowW(); }
void ZSTD_gpuHostProfPhase(unsigned phase, double t0, double t1)
{
    if (!gpuHostProfOn() || phase >= 6) return;
    g_hp[phase] += t1 - t0;
}
/* Accumulate the seqStore (t1 -> now) and total (t0 -> now) phases. */
static void gpuHostProfEnd(double t0, double t1)
{
    if (!gpuHostProfOn()) return;
    {
        double const t2 = gpuHostNowW();
        g_hp[2] += t2 - t1;
        g_hp[0] += t2 - t0;
        g_hpBlocks++;
    }
}
void ZSTD_gpuHostProfReport(void)
{
    if (!gpuHostProfOn() || g_hpBlocks == 0) return;
    {
        static const char* const names[6] = { "total", "gpuCall", "seqStore",
                                              "stage", "submit", "wait" };
        double const total = g_hp[0];
        fprintf(stderr, "[ZSTD_GPU_HOSTPROF] per 128KB block (avg over %u blocks)\n", g_hpBlocks);
        for (int p = 0; p < 6; p++) {
            double const avg = 1000.0 * g_hp[p] / (double)g_hpBlocks;
            double const pct = (total > 0) ? 100.0 * g_hp[p] / total : 0.0;
            fprintf(stderr, "  %-11s %9.4f ms  %5.1f%%\n", names[p], avg, pct);
        }
    }
}

/* ======================================================================== */
/* GPU Match Finder Context Management                                       */
/* ======================================================================== */

/* Configure GPU parameters from CCtx params */
void ZSTD_gpuMf_getParams(ZSTD_GpuCompressionParameters* gpuParams, const ZSTD_CCtx* zc)
{
    gpuParams->hashLog   = zc->appliedParams.cParams.hashLog;
    gpuParams->chainLog  = zc->appliedParams.cParams.chainLog;
    gpuParams->searchLog = zc->appliedParams.cParams.searchLog;
    gpuParams->minMatch  = zc->appliedParams.cParams.minMatch;
    gpuParams->strategy  = (unsigned) zc->appliedParams.cParams.strategy;
    gpuParams->windowLog = zc->appliedParams.cParams.windowLog;
}

/**
 * Initialize the GPU match finder from CCtx parameters.
 * Called when GPU mode is first requested.
 */
/* POC scope (G8) : at most one GPU match finder per process - enforced by
 * the reference count in ZSTD_createGpuMatchFinder (.cu), which fails here
 * with an allocation error when another context already owns the GPU. The
 * caller (zstd_compress.c) turns that into a one-time warning plus the CPU
 * match finder. */
size_t ZSTD_initGpuMatchFinderForCtx(ZSTD_CCtx* zc)
{
    ZSTD_GpuCompressionParameters gpuParams = {0};

    if (!zc) return ERROR(GPU_invalidParameter);
    ZSTD_gpuMf_getParams(&gpuParams, zc);

    /* Create GPU match finder - delegate to .cu implementation */
    {
        /* gpuMF is a void* handle : a properly typed local avoids
         * dereferencing a type-punned pointer (-Wstrict-aliasing). */
        ZSTD_GpuMatchFinder* mf = NULL;
        size_t const err = ZSTD_createGpuMatchFinder(&mf, &gpuParams, ZSTD_BLOCKSIZE_MAX);
        FORWARD_IF_ERROR(err, "GPU match finder creation failed");
        zc->gpuMF = mf;
    }
    return 0;
}

/**
 * Check if GPU match finding should be used for this context.
 */
int ZSTD_shouldUseGpu(ZSTD_CCtx const* zc)
{
    if (!zc) return 0;
    if (!zc->gpuMF) return 0;
    /* G43 phase 2b : a remote (daemon-hosted) match finder needs no local
     * CUDA device ; only a local one does. The remoteFd test comes first so a
     * remote context never triggers the per-process context-init floor (G39)
     * that ZSTD_cudaAvailable()'s first call pays on a GPU machine. */
    if (((ZSTD_GpuMatchFinder*)zc->gpuMF)->remoteFd >= 0) return 1;
    if (!ZSTD_cudaAvailable()) return 0;
    return 1;
}

/* ======================================================================== */
/* ZSTD_buildSeqStore GPU Integration                                        */
/* ======================================================================== */

/**
 * GPU-accelerated version of ZSTD_buildSeqStore.
 *
 * Runs the GPU match finder (a single-block batch) for the block, then
 * converts the returned (position, offset, matchLength) sequences into the
 * SeqStore format (literal runs + sequences) exactly like the CPU
 * matchfinders do.
 */
/* G35b : set (or clear, with primeSrc == NULL) the primed next input used by
 * the chunk pipeline's cross-chunk look-ahead. Pure host-side metadata ; the
 * staging code (zstd_cuda_matchfinder.cu) reads the flags with acquire
 * semantics and never reads past *primeLoaded bytes. */
void ZSTD_gpuMatchFinder_setPrime(ZSTD_GpuMatchFinder* gpuMF,
                                  const void* primeSrc, size_t primeCap,
                                  const int* primeReady, const size_t* primeLoaded)
{
    if (!gpuMF) return;
    gpuMF->primeSrc = primeSrc;
    gpuMF->primeCap = primeCap;
    gpuMF->primeReady = primeReady;
    gpuMF->primeLoaded = primeLoaded;
}

/* Fill @seqStore from one block's GPU sequences. Touches nothing but its
 * arguments, so the encoder threads (G50) can run it concurrently. */
void ZSTD_gpuConvertSequences(SeqStore_t* seqStore,
                              const U32 prevRep[ZSTD_REP_NUM], U32 nextRep[ZSTD_REP_NUM],
                              const ZSTD_GpuSequence* seqs, size_t nbSeq,
                              const void* src, size_t srcSize)
{
    const BYTE* const srcB = (const BYTE*) src;
    size_t prevEnd = 0;
    size_t i;

    /* Each sequence owns the literals before its match (litLength = position -
     * previousEnd), and the block's tail is one last literal run. */
    ZSTD_resetSeqStore(seqStore);

    /* G48 : track the repeat offsets exactly like the decoder. This must also
     * happen for a block without matches : the entropy stage swaps nextCBlock
     * in for every compressed block, so leaving nextRep unset would hand stale
     * offsets to the following block. */
    ZSTD_memcpy(nextRep, prevRep, ZSTD_REP_NUM * sizeof(U32));

    for (i = 0; i < nbSeq; i++) {
        size_t const pos = seqs[i].position;
        size_t const litLength = pos - prevEnd;
        U32 const ll0 = (litLength == 0);
        /* The GPU stores the raw offset (distance). */
        U32 const offBase = ZSTD_finalizeOffBase_gpu(seqs[i].offset, nextRep, ll0);
        ZSTD_updateRep(nextRep, offBase, ll0);
        /* G49 : the CPU match finders' own store : copies the (mostly short)
         * literal runs 16 bytes at a time, and handles the lengths that do
         * not fit in 16 bits. */
        ZSTD_storeSeq(seqStore, litLength, srcB + prevEnd, srcB + srcSize,
                      offBase, seqs[i].matchLength);
        prevEnd = pos + seqs[i].matchLength;
    }
    ZSTD_storeLastLiterals_gpu(seqStore, srcB + prevEnd, srcSize - prevEnd);
}

size_t ZSTD_buildSeqStore_gpu(ZSTD_CCtx* zc, void const* src, const size_t srcSize)
{
    ZSTD_GpuMatchFinder* gpuMF = (ZSTD_GpuMatchFinder*) zc->gpuMF;
    /* Declarations only (C90 / -Wdeclaration-after-statement) ; the
     * assignments stay where they were. */
    size_t maxNbSeq;
    ZSTD_GpuSequence* seqs;
    double ht0;
    double ht1;
    size_t nbSeq;
    unsigned rep[ZSTD_REP_NUM];

    if (!zc || !src) return ERROR(GPU_invalidParameter);

    /* Initialize GPU match finder if not already done */
    if (!gpuMF)
    {
        size_t const err = ZSTD_initGpuMatchFinderForCtx(zc);
        FORWARD_IF_ERROR(err, "GPU match finder init failed");
        gpuMF = (ZSTD_GpuMatchFinder*) zc->gpuMF;
    }

    /* Get sequence store capacity */
    maxNbSeq = zc->seqStore.maxNbSeq;

    /* Allocate sequence buffer */
    seqs = (ZSTD_GpuSequence*)malloc(maxNbSeq * sizeof(ZSTD_Sequence));
    if (!seqs) return ERROR(GPU_allocationFailed);

    /* The GPU always emits raw offsets : its rep arrays are left at zero, and
     * the conversion below maps offsets to repcodes (G48). */
    rep[0] = rep[1] = rep[2] = 0;

    /* Run GPU match finding - delegates to .cu implementation. The chunk
     * pipeline (G19) is driven by the frame chunk loop, which stages a
     * look-ahead of blocks so the GPU runs ahead of the host encoder; it
     * advances nextWait per block and must therefore be called for every
     * block (even tiny ones). Otherwise fall back to the synchronous
     * single-block path. */
    ht0 = gpuHostProfOn() ? gpuHostNowW() : 0;   /* G20 */
    if (gpuMF->chunkMode)
    {
        nbSeq = ZSTD_gpuChunk_processBlock(gpuMF, (ZSTD_GpuSequence*)seqs, maxNbSeq);
    }
    else
    {
        if (srcSize < 4)
        {
            /* Block too small for compression */
            free(seqs);
            return ZSTDbss_noCompress;
        }
        nbSeq = ZSTD_compressBlock_gpu(gpuMF, (ZSTD_Sequence*)seqs, maxNbSeq, src, srcSize, rep, rep);
    }
    if (ZSTD_isError(nbSeq))
    {
        free(seqs);
        return nbSeq;
    }
    ht1 = gpuHostProfOn() ? gpuHostNowW() : 0;   /* G20 */
    if (gpuHostProfOn()) g_hp[1] += ht1 - ht0;

    ZSTD_gpuConvertSequences(&zc->seqStore,
                             zc->blockState.prevCBlock->rep, zc->blockState.nextCBlock->rep,
                             seqs, nbSeq, src, srcSize);
    gpuHostProfEnd(ht0, ht1);

    free(seqs);
    return ZSTDbss_compress;
}
