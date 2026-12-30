/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

#ifndef ZSTD_CUDA_MATCHFINDER_H
#define ZSTD_CUDA_MATCHFINDER_H

#include "zstd.h"                             /* ZSTD_Sequence */
#include "zstd_compress_internal.h"           /* SeqDef, ZSTD_CCtx_params */
#include "../common/zstd_deps.h"              /* size_t, NULL */
#include "../common/zstd_internal.h"          /* ZSTD_compressionParameters, ZSTD_CCtx_params */

#ifdef ZSTD_CUDA
#  include <cuda_runtime.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum block size supported by the GPU match finder */
#define ZSTD_GPU_BLOCKSIZE_MAX ZSTD_BLOCKSIZE_MAX

/* Maximum number of sequences per block */
#define ZSTD_GPU_MAX_SEQUENCES 65536

/* Maximum match length supported */
#define ZSTD_GPU_MAXMATCH ((size_t)ZSTD_REPNUM * ZSTD_WINDOWMAX + MINMATCH)

/* Maximum number of 128 KB blocks processed per GPU batch */
#define ZSTD_GPU_MAX_BATCH 64u
/* G26 : pipeline depth. The chunk pipeline keeps this many batches in
 * flight, and every per-batch resource (window ring, block meta, pinned
 * staging, sequences, events, submitted-batch history) has one slot per
 * depth. G25 was depth 2 (parity); G26 went to 3 so the host can submit a
 * batch while the GPU computes one AND the next batch's staging is already
 * full - with depth 2 the staging look-ahead (2*B) only fills batch k+1
 * when the host reaches block k.0, i.e. after it has already blocked on
 * batch k's result, so the H2D always issued into an idle GPU (nsys:
 * 0% copy/kernel overlap, every memcpy classified late_issue). Depth 3
 * with a 3*B look-ahead fills batch k+1 a full batch earlier, and its H2D
 * runs during batch k's compute. */
#define ZSTD_GPU_DEPTH 3u

/* Maximum sliding window size (1 MB) */
#define ZSTD_GPU_WINDOW_MAX (1u << 20)
#define ZSTD_GPU_HOST_PAGE 4096u
/* G63 : the daemon's input buffers, for its clients. The CLI's ring has 3 of 8 MB. */
#define ZSTD_GPU_SHARED_INBUFS 3u
#define ZSTD_GPU_SHARED_INBUFSIZE ((size_t)8 << 20)
/* Host buffers for sequences : one per slot. The daemon, which fills them as soon as it
 * can, needs twice as many : see ZSTD_gpuBatch_finish(). */
#define ZSTD_GPU_MAX_SEQBUFS (2 * ZSTD_GPU_DEPTH)
#define ZSTD_GPU_MAX_INBUFS 4   /* ZSTD_CCtx_setGpuInputBuffers */

/* ======================================================================== */
/* GPU Match Finder Types                                                     */
/* ======================================================================== */

/**
 * Single sequence entry from the GPU match finder.
 * position is used to sort results in correct order on the host.
 */
typedef struct {
    unsigned position;    /**< Position in input where match starts */
    unsigned offset;      /**< Match offset (distance to match) */
    unsigned matchLength; /**< Length of the match */
} ZSTD_GpuSequence;

/**
 * GPU match finder compression parameters.
 */
typedef struct {
    unsigned hashLog;       /**< Log of hash table size (6-30) */
    unsigned chainLog;      /**< Log of chain table size (6-30) */
    unsigned searchLog;     /**< Log of number of chain entries to search (1-29) */
    unsigned minMatch;      /**< Minimum match length (3-7) */
    unsigned strategy;      /**< Compression strategy: 1-9 (ZSTD_fast to ZSTD_btultra2) */
    unsigned windowLog;     /**< Log of the CCtx compression window */
} ZSTD_GpuCompressionParameters;

/**
 * GPU match finder context (opaque).
 */
typedef struct ZSTD_GpuMatchFinder_s ZSTD_GpuMatchFinder;

/* G68 : input that will follow the current chunk (see prime below). */
#define ZSTD_GPU_MAX_PRIMES 2
typedef struct {
    const void*   src;
    size_t        cap;
    const int*    ready;
    const size_t* loaded;
    unsigned long long frameSize;   /**< G67 : it is the start of a frame of this size. 0 : more of the current one */
} ZSTD_GpuPrime;

/**
 * Per-submitted-batch bookkeeping (double-buffered: batch j uses slot j%2).
 */
typedef struct {
    unsigned buf;        /**< staging/result buffer index (0/1) */
    unsigned count;      /**< number of blocks in the batch */
    unsigned seqsCopied; /**< the batch's sequence D2H has been issued */
    unsigned seqBuf;     /**< G62 : its sequences are in h_seq[seqBuf] */
    unsigned hasLits;    /**< G65 : and its literals in h_lit[seqBuf], h_litCount[seqBuf] */
    unsigned synced;     /**< this batch's evNbSeq/evD2H have been synchronized
                          *  once; the slot cannot be re-recorded until the
                          *  whole batch is consumed (inFlight < 2), so the
                          *  remaining blocks skip the redundant
                          *  EventSynchronize calls (they would only spin on
                          *  already-complete events). */
} ZSTD_GpuBatchInfo;

/**
 * GPU match finder internal state (full definition for C file).
 */
struct ZSTD_GpuMatchFinder_s {
    ZSTD_GpuCompressionParameters params;
    /* G43 phase 2b : remote (daemon-hosted) match finder. When >= 0 this is a
     * connected AF_UNIX session to the persistent GPU server (gpu_server/);
     * every match-finder operation dispatches to zstd_gpu_mf_remote.c and no
     * local CUDA context is ever created (so the per-process context-init
     * floor of G39 is not paid by the client). Set to -1 by the local
     * ZSTD_createGpuMatchFinder ; a remote context is only ever built by
     * ZSTD_gpuMfRemote_create. */
    int remoteFd;
    /* G62 : or the daemon only runs the batches (ZSRV_TAG_MF_ATTACH), and everything else
     * here works as for a local GPU; remoteFd is -1 then. */
    struct ZSTD_GpuRemotePipe_s* remotePipe;
    unsigned windowSize;   /**< sliding window in bytes (capped at 1 MB) */
    unsigned hashLog;
    unsigned minMatch;
    unsigned mls;          /**< fingerprint length (== minMatch, clamped 4..8) */
    unsigned B;            /**< blocks per batch */
    unsigned nPasses;      /**< G30 radix : ceil(hashLog/9) LSD passes over the hash bits, <= 9 bits each (ZSTD_gpuRadixPlan) */
    unsigned passBits[8];  /**< G30 radix : bits per pass (passBits[0..nPasses-1], sum = hashLog) */
    unsigned maxBins;      /**< G30 radix : 1 << max(passBits) - scan-scratch row width (<= 512) */
    unsigned nBlocksMax;   /**< G27 radix : max CUDA blocks per batch (scan-scratch sizing) */

    /* Window / frame state (host-authoritative) */
    unsigned winBase;      /**< absolute position of d_window[0] */
    unsigned winUsed;      /**< valid bytes in d_window */
    unsigned framePos;     /**< absolute position of the next byte to append */
    /* G45 : dictionary-aware matching. The frame's dictionary content has
     * been injected into d_window + d_table (once per frame : both resets
     * clear this). Set by ZSTD_gpuMatchFinder_loadDict; remote match finders
     * ignore it until the daemon transport (G45.2) lands. */
    unsigned dictLoaded;

    /* Batch state */
    unsigned batchCount;             /**< blocks staged in the current batch */
    unsigned batchBuf;               /**< current staging buffer slot (0..ZSTD_GPU_DEPTH-1) */
    unsigned batchStagingOffset[ZSTD_GPU_MAX_BATCH + 1];  /**< per in-batch block, offset in staging (index count = total bytes) */
    unsigned batchSize[ZSTD_GPU_MAX_BATCH];
    unsigned batchSeqsCopied[2];
    unsigned batchIdx;               /**< number of batches submitted so far */
    ZSTD_GpuBatchInfo batchInfo[ZSTD_GPU_DEPTH];

    /* Host-side chunk pipeline (G19, deepened by G26): the host stages a
     * look-ahead of up to 3*B blocks per frame chunk so the GPU batch pipeline
     * runs ahead of the host encoder (the GPU processes batch k+1 while the
     * host encodes batch k, and batch k+2's staging is already under way).
     * Block indices below are global (within the frame). The next block to
     * stage is curBatchStart + batchCount (derived, not stored). */
    const void* chunkSrc;            /**< base of the current frame chunk */
    size_t      chunkSize;           /**< size of the current frame chunk */
    unsigned    chunkStartBlock;     /**< global index of the chunk's first block */
    unsigned    chunkEndBlock;       /**< global index one past the chunk's last block */
    unsigned    nextWait;            /**< global index of the next block to wait for */
    unsigned    curBatchStart;       /**< global index of the first block in the current (unsubmitted) batch */
    unsigned    histIdx;             /**< rotating index (0..ZSTD_GPU_DEPTH-1) for the submitted-batch history */
    unsigned    histBatchIdx[ZSTD_GPU_DEPTH]; /**< batchIdx of the last ZSTD_GPU_DEPTH submitted batches */
    unsigned    histStart[ZSTD_GPU_DEPTH];    /**< global index of the first block in the last ZSTD_GPU_DEPTH submitted batches */
    unsigned    histCount[ZSTD_GPU_DEPTH];    /**< number of blocks in the last ZSTD_GPU_DEPTH submitted batches */
    unsigned    seqEnd[ZSTD_GPU_DEPTH];     /**< G53 : h_seq[slot] holds sequences of blocks before this global index */
    const ZSTD_GpuSequence* blockSeqs;      /**< G53 : the last waited block's sequences, in h_seq */
    unsigned    inFlight;            /**< submitted batches not yet fully consumed (<= ZSTD_GPU_DEPTH: the G26 pipeline) */
    int         chunkMode;           /**< 1 if the frame chunk loop drives the chunk pipeline */
    /* G35b : primed next input - the buffer the producer (the CLI feed
     * prefetcher) is filling for the chunk after the current one. The chunk
     * pipeline's look-ahead may stage blocks from it across the chunk end,
     * but only while *ready is 1 (acquire load) and within *loaded
     * bytes, so the bytes it reads are always stable (the producer fills the
     * whole buffer in one go and publishes loaded then ready). All-NULL/0 :
     * disabled (default, bit-identical to the unprimed look-ahead). Set by
     * ZSTD_gpuMatchFinder_setPrime() at each ZSTD_gpuChunk_begin(); cleared
     * by the resets. */
    ZSTD_GpuPrime prime[ZSTD_GPU_MAX_PRIMES];   /**< G68 : several, if they are whole frames */
    unsigned    nbPrimes;
    ZSTD_GpuPrime started[ZSTD_GPU_MAX_PRIMES]; /**< G67 : the frames that the look-ahead has started, in order. If they are primed, these come first in prime[] */
    unsigned    nbStarted;
    const void* aheadSrc;               /**< G60 : what the look-ahead has staged of the next chunk is from there ... */
    size_t      aheadSize;              /**< ... assuming a chunk of this size */
    /* G59 : the caller's input buffers, page-locked : their blocks are uploaded from
     * where they are, instead of from a copy in h_staging. */
    const void* inBuf[ZSTD_GPU_MAX_INBUFS];
    int         inBufLocked[ZSTD_GPU_MAX_INBUFS];
    unsigned    nbInBufs;
    size_t      inBufSize;
    int litMode;                        /**< G65 : collect the literals of the next batches ? 0 : no, 1 : yes, 2 : if the GPU has the time */
    int wantLits;                       /**< the answer, for the batch being submitted */
    const unsigned char* blockLits;     /**< the last block waited for : its literals, NULL : not collected */
    const unsigned* blockLitCounts;
    size_t blockNbLits;
    const unsigned char* batchDirect;   /**< the unsubmitted batch's input in such a buffer, NULL : in h_staging */

    /* CUDA resources */
#ifdef ZSTD_CUDA
    unsigned char* d_window[ZSTD_GPU_DEPTH]; /**< ring window, one buffer per batch slot (G25/G26): a submit copies the retained tail from the previous slot's buffer and appends here, so the next batch's slide/H2D never writes bytes a live batch's kernels read */
    /* d_windowTmp removed by G25 : with distinct src/dst slot buffers the
     * slide no longer overlaps within one allocation, and the bounce buffer
     * is gone. Per-buffer capacity is unchanged by the G26 deepening (the
     * shift logic bounds usage at windowSize + 2*B*BLOCKSIZE at any depth). */
    unsigned*      d_table;           /**< persistent fingerprint -> latest pos+1 */
    unsigned*      d_tableNew;        /**< G61 : the next batch's, written by the search; they are swapped after it */
    unsigned*      d_hash;            /**< the hashes in position order (gpuFillHist), the sort's input. The passes then go
                                       *   back and forth between it and d_keyB (G61), and one of them ends up with the
                                       *   rows, grouped by hash, each in position order; the driver tracks which one in
                                       *   sortedRow. G55 : (upper hash bits << ZSTD_GPU_POSBITS) | index in the batch.
                                       *   d_hash is then the greedy's scratch space. */
    unsigned*      d_keyB;
    /* d_blockHist/d_blockStartLocal are the radix's per-CUDA-block digit scratch
     * [nBlocksMax][maxBins], d_groupTotal/d_groupPrefix the per-group scans,
     * d_digitTotal/d_digitStart the digit scans. */
    unsigned*      d_blockHist;       /**< radix per-CUDA-block digit counts [nBlocksMax][maxBins] */
    unsigned*      d_blockStartLocal; /**< radix within-group exclusive prefix [nBlocksMax][maxBins] */
    unsigned*      d_groupTotal;      /**< radix per-group digit totals [nGroups][maxBins] */
    unsigned*      d_groupPrefix;     /**< radix per-group digit exclusive prefix [nGroups][maxBins] */
    unsigned*      d_digitTotal;      /**< radix digit totals [maxBins] */
    unsigned*      d_digitStart;      /**< radix digit exclusive prefix [maxBins] */
    unsigned*      d_cand;            /**< per-position candidate offsets [B][128K] x 4 B (G37 : the cap is a compile-time constant, never stored) */
    unsigned*      d_seq[ZSTD_GPU_DEPTH];          /**< final sequences [B][MAX_SEQS] x 12 B (one slot per pipeline depth: the greedy of a later batch must not overwrite a batch whose D2H is still in flight) */
    unsigned*      d_nbSeq[ZSTD_GPU_DEPTH];        /**< per-block sequence count [B] (per slot, same reason) */
    unsigned*      d_nbCand;          /**< per-block candidate count [B] (0 => no match) */
    void*          d_seg;             /**< G54 : per-segment results of the greedy walk [B][GREEDY_WARPS] */
    unsigned*      d_blockMeta[ZSTD_GPU_DEPTH];    /**< per-block (absStart, size) [B][2], one slot per pipeline depth (G25/G26 : the next batch's meta H2D must not overwrite the one a live batch's kernels read) */

    void* h_block;                      /**< G58 : page-locked memory behind the h_ buffers */
    unsigned char* h_staging[ZSTD_GPU_DEPTH];      /**< pinned H2D staging (one slot per pipeline depth) */
    unsigned*      h_nbSeq[ZSTD_GPU_DEPTH];        /**< pinned mirror of d_nbSeq */
    ZSTD_GpuSequence* h_seq[ZSTD_GPU_MAX_SEQBUFS];  /**< pinned mirror of d_seq (per slot, or see nbSeqBufs) */
    unsigned char* h_lit[ZSTD_GPU_MAX_SEQBUFS];   /**< G65 : literals of a batch's blocks, one after the other */
    unsigned* h_litCount[ZSTD_GPU_MAX_SEQBUFS];   /**< and how often each value occurs, [B][256] */
    unsigned char* d_lit[ZSTD_GPU_DEPTH];
    unsigned* d_litCount[ZSTD_GPU_DEPTH];
    unsigned* d_litSeg;                           /**< where each segment's literals start in its block's */
    unsigned nbSeqBufs;
    int h_blockFd;                      /**< G62 : h_block is this shared memory, -1 : it is not */
    size_t h_blockSize;

    cudaStream_t stream;              /**< compute stream */
    cudaStream_t copyStream;          /**< window slide + H2D stream */
    cudaStream_t d2hStream;           /**< result D2H stream (kept off copyStream so
                                           the next batch's slide/H2D is not ordered
                                           behind the current batch's compute - FIFO
                                           would serialise the pipeline and kill the
                                           G10 overlap) */
    cudaEvent_t evH2d[ZSTD_GPU_DEPTH];
    cudaEvent_t evCompute[ZSTD_GPU_DEPTH];
    cudaEvent_t evD2H[ZSTD_GPU_DEPTH];
    cudaEvent_t evNbSeq[ZSTD_GPU_DEPTH]; /**< nbSeq D2H done (per slot) */

    /* G17 per-phase profiling (ZSTD_GPU_PROFILE=1). Eight phases :
     * 0 H2D, 1 fillHist, 2 radix, 3 slot (G28 fused recordSlot into the
     * last radix pass, so phase 3 records nothing and prints 0), 4 search,
     * 5 insert (idem, in the search since G61), 6 greedy, 7 D2H. Times accumulate in ms. The events are per
     * slot (G20.0 double-buffered, G26 per depth slot) : with the chunk
     * pipeline the next batch is submitted before the previous batch's
     * events are read, so a single set would be overwritten. At most
     * ZSTD_GPU_DEPTH batches are in flight, so one set per slot is safe.
     * profMask[buf] bit i = event i was recorded at least once : phases
     * whose kernel no longer exists (3 since G28) must NOT be fed to
     * cudaEventElapsedTime - an unrecorded event makes it return
     * cudaErrorInvalidResourceHandle, which LATCHES into the runtime's
     * last-error state and makes the next batch's post-launch
     * cudaGetLastError() check misfire as a kernel-launch failure (that
     * was ZSTD_GPU_PROFILE=1 falling back to CPU on every run since G28). */
    int         profile;
    double      phaseMs[8];
    unsigned    phaseCount;
    cudaEvent_t profEv[ZSTD_GPU_DEPTH][16];
    unsigned    profMask[ZSTD_GPU_DEPTH];
#else
    void* d_window[ZSTD_GPU_DEPTH];
    void* d_keyB;
    void* d_hash;
    void* d_blockHist;
    void* d_blockStartLocal;
    void* d_groupTotal;
    void* d_groupPrefix;
    void* d_digitTotal;
    void* d_digitStart;
    void* d_cand;
    void* d_nbCand;
    void* d_seg;
    void* h_block;
    void* h_staging[ZSTD_GPU_DEPTH];
    void* h_nbSeq[ZSTD_GPU_DEPTH];
    void* h_seq[ZSTD_GPU_MAX_SEQBUFS];
    void* h_lit[ZSTD_GPU_MAX_SEQBUFS];
    void* h_litCount[ZSTD_GPU_MAX_SEQBUFS];
    void* d_lit[ZSTD_GPU_DEPTH];
    void* d_litCount[ZSTD_GPU_DEPTH];
    void* d_litSeg;
    unsigned nbSeqBufs;
    int h_blockFd;
    size_t h_blockSize;
    void* stream;
    void* copyStream;
    void* d2hStream;
    void* evH2d[ZSTD_GPU_DEPTH];
    void* evCompute[ZSTD_GPU_DEPTH];
    void* evD2H[ZSTD_GPU_DEPTH];
    void* evNbSeq[ZSTD_GPU_DEPTH];
    void* profEv[ZSTD_GPU_DEPTH][16];
    unsigned profMask[ZSTD_GPU_DEPTH];
#endif
};

/* ======================================================================== */
/* Public API                                                                 */
/* ======================================================================== */

/**
 * Check if CUDA is available.
 * @return 1 if CUDA is available, 0 otherwise.
 */
int ZSTD_cudaAvailable(void);

/* G51 : call before creating a match finder on a background thread. */
void ZSTD_gpuMf_prepareEnv(void);

/**
 * Create a GPU match finder context.
 * @param gpuMF[out] Pointer to receive the created context
 * @param cParams Compression parameters for the match finder
 * @param srcSize Expected source size (for memory pre-allocation)
 * @return 0 on success, error code on failure
 */
size_t ZSTD_createGpuMatchFinder(
    ZSTD_GpuMatchFinder** gpuMF,
    ZSTD_GpuCompressionParameters const* cParams,
    size_t srcSize);

/**
 * Free a GPU match finder context.
 * @param gpuMF The context to free (NULL is safe)
 * @return 0 on success
 */
size_t ZSTD_freeGpuMatchFinder(ZSTD_GpuMatchFinder* gpuMF);
size_t ZSTD_resetGpuMatchFinder(ZSTD_GpuMatchFinder* gpuMF);

/**
 * G20 : print the host-side per-block phase breakdown (total / gpuCall /
 * seqStore / stage / submit / wait) accumulated while ZSTD_GPU_HOSTPROF was
 * set. No-op otherwise. Called automatically from ZSTD_freeGpuMatchFinder.
 */
void ZSTD_gpuHostProfReport(void);

/* G20.2 : host-clock + phase accumulator for the .cu chunk path. No-ops
 * unless ZSTD_GPU_HOSTPROF is set. Phases: 3 stage, 4 submit, 5 wait. */
double ZSTD_gpuHostNow(void);
void ZSTD_gpuHostProfPhase(unsigned phase, double t0, double t1);

/**
 * Initialize the GPU match finder from CCtx parameters.
 * Called when GPU mode is first requested.
 */
size_t ZSTD_initGpuMatchFinderForCtx(ZSTD_CCtx* zc);

/* The match finder parameters that compression parameters call for. */
void ZSTD_gpuMf_getParams(ZSTD_GpuCompressionParameters* gpuParams, const ZSTD_compressionParameters* cParams);

/* G58 : shut CUDA down for this process (cudaDeviceReset), which takes most of the time
 * of a process's exit. Only for a process that uses CUDA for nothing else. All blocks
 * must have been waited for. Their sequences stay readable (ZSTD_gpuChunk_mustBeDone)
 * until ZSTD_gpuMf_freeAfterShutdown(), the only other call allowed afterwards. */
void ZSTD_gpuMf_shutdownDevice(ZSTD_GpuMatchFinder* gpuMF);
void ZSTD_gpuMf_freeAfterShutdown(ZSTD_GpuMatchFinder* gpuMF);

/**
 * Reset the match finder to its full fresh state : window/table, the batch
 * bookkeeping (batchInfo[] included), the G19 chunk-pipeline state and the
 * prime fields - everything ZSTD_createGpuMatchFinder leaves zeroed, plus
 * the table clear. Unlike the light per-frame reset (ZSTD_resetGpuMatchFinder,
 * which keeps the global block index continuous across the frames of one
 * CCtx), this restarts the block index at 0. G43 phase 3 : the persistent
 * GPU server applies it when a retained match finder is reused by a new
 * session, so a reused daemon-side match finder is state-identical to a
 * freshly created one and frames stay bit-identical to the local path's.
 */
size_t ZSTD_gpuMatchFinder_reset(ZSTD_GpuMatchFinder* gpuMF);

/* G62, for the daemon.
 * shareHostBlock : match finders created from now on have their host buffers in shared
 * memory (h_blockFd), with twice the sequence buffers.
 * finish : wait for the batch submitted last in @slot, and copy its sequences to h_seq[seqBuf].
 * May run next to ZSTD_gpuBatch_submit() on another thread. */
void ZSTD_gpuMf_shareHostBlock(void);
/* G63 : that memory is kept for the next match finder. This frees it, if there is none. */
void ZSTD_gpuMf_freeKeptHostBlock(void);
/* G64 : make that memory now, on another thread, for the first match finder. */
void ZSTD_gpuMf_prepareHostBlock(void);
size_t ZSTD_gpuBatch_finish(ZSTD_GpuMatchFinder* gpuMF, unsigned slot, unsigned seqBuf);

void* ZSTD_gpuMf_mapShared(int fd, size_t size);

/* Size of the host buffers' block, and their places in it. */
size_t ZSTD_gpuMf_hostBlockSize(unsigned batchBlocks, unsigned nbSeqBufs, unsigned nbInBufs);
/* The input buffers, if any, come first, then the staging buffers. */
void ZSTD_gpuMf_setHostBlock(ZSTD_GpuMatchFinder* gpuMF, void* block, unsigned nbSeqBufs, unsigned nbInBufs);

/* G60 : is this chunk the one that the look-ahead has begun with (if it has) ? */
int ZSTD_gpuChunk_isExpected(const ZSTD_GpuMatchFinder* gpuMF, const void* src, size_t srcSize);

/* G59 : page-lock the buffers that the input will be in (ZSTD_CCtx_setGpuInputBuffers),
 * instead of those given before. Does nothing if they are the same. */
void ZSTD_gpuMf_setInputBuffers(ZSTD_GpuMatchFinder* gpuMF, const void* const* buffers, unsigned nbBuffers, size_t size);

/* G35b : set (or clear, with nbPrimes == 0) the primed next input used by
 * the chunk pipeline's cross-chunk look-ahead. Pure host-side metadata ; the
 * staging code (zstd_cuda_matchfinder.cu) reads the flags with acquire
 * semantics and never reads past *loaded bytes. Called at each
 * ZSTD_gpuChunk_begin() from ZSTD_compress_frameChunk(). */
void ZSTD_gpuMatchFinder_setPrime(ZSTD_GpuMatchFinder* gpuMF, const ZSTD_GpuPrime* primes, unsigned nbPrimes);

/* G67 : the first frame that has been started begins now. Its first chunk follows. */
void ZSTD_gpuMf_takeStarted(ZSTD_GpuMatchFinder* gpuMF);

/* G68 : would ZSTD_gpuChunk_processBlock() return without waiting for the GPU's kernels ? */
int ZSTD_gpuChunk_isReady(const ZSTD_GpuMatchFinder* gpuMF);

/* G67 : the batches from here on belong to a new frame. Unlike the resets, it does not
 * disturb those of the current one, which may still be in the pipeline. */
size_t ZSTD_gpuMf_startFrame(ZSTD_GpuMatchFinder* gpuMF);

/**
 * Estimate GPU memory usage for a given configuration.
 * @return Estimated memory in bytes
 */
size_t ZSTD_estimateGpuMatchFinderMemory(
    ZSTD_GpuCompressionParameters const* cParams,
    size_t srcSize);

/* ---- Batch pipeline ---- */

/**
 * Stage a block into the current batch. Returns the in-batch index (0-based)
 * or a negative value on error.
 */
int ZSTD_gpuBatch_addBlock(ZSTD_GpuMatchFinder* gpuMF, void const* src, size_t srcSize);

/**
 * Submit the current batch to the GPU (asynchronous).
 */
size_t ZSTD_gpuBatch_submit(ZSTD_GpuMatchFinder* gpuMF);

/*!
 * ZSTD_gpuMatchFinder_loadDict()
 * G45 : inject dictionary content into the device window + hash table so
 * the frame's matches can reference the dictionary. @dictSrc/@dictSize
 * point at the exact content bytes the CPU match finder loaded (raw dict
 * as-is, or the content section of a trained dict - never the entropy
 * header). Only the last min(dictSize, windowSize) bytes are injected :
 * the search's window-age check caps every offset at windowSize, so older
 * dict bytes could never be matched. Idempotent per frame (dictLoaded).
 * Remote match finders are a no-op until G45.2 (daemon transport).
 * @return : 0, or a ZSTD error code.
 */
size_t ZSTD_gpuMatchFinder_loadDict(ZSTD_GpuMatchFinder* gpuMF,
                                    const void* dictSrc, size_t dictSize);

/*!
 * ZSTD_gpuMf_primeDictForFrame()
 * G45 : frame-start hook (defined in zstd_cuda_matchfinder_wrapper.c) :
 * resolves the frame's dict content from the working match state (or the
 * attached CDict's via dictMatchState) and calls ZSTD_gpuMatchFinder_loadDict
 * once per frame. No-op without a dict or on a remote match finder until
 * G45.2. Called from ZSTD_compress_frameChunk's gpuChunk branch and from
 * ZSTD_buildSeqStore_gpu's entry.
 */
void ZSTD_gpuMf_primeDictForFrame(ZSTD_CCtx* zc);

/**
 * Wait for the result of block `blockInBatch` (within batch `batchIdx`) and
 * copy its final sequences into dst (up to dstCapacity). Returns the number
 * of sequences, or an error code.
 */
size_t ZSTD_gpuBatch_waitBlock(ZSTD_GpuMatchFinder* gpuMF, unsigned batchIdx,
                               unsigned blockInBatch, ZSTD_GpuSequence* dst,
                               size_t dstCapacity, void const* src, size_t srcSize);

/* ---- Chunk pipeline (G19) ---- */

/**
 * Begin a frame chunk for the chunk pipeline. Sets the chunk source so the
 * host can stage a look-ahead of blocks (up to 2*B) ahead of the block being
 * waited for. Must be called once per frame chunk, before any
 * ZSTD_gpuChunk_processBlock call. The global block index continues across
 * chunks within a frame (reset by ZSTD_gpuMatchFinder_reset).
 */
size_t ZSTD_gpuChunk_begin(ZSTD_GpuMatchFinder* gpuMF, void const* src, size_t srcSize);

/* G52 : top up the chunk pipeline without waiting for a block. */
size_t ZSTD_gpuChunk_feed(ZSTD_GpuMatchFinder* gpuMF);

/**
 * Stage the look-ahead and wait for the next block's sequences (in order).
 * Returns the number of sequences written to dst, or an error code.
 */
size_t ZSTD_gpuChunk_processBlock(ZSTD_GpuMatchFinder* gpuMF, ZSTD_GpuSequence* dst,
                                  size_t dstCapacity);

/* G53 : sequences without a copy (local match finders). With dst == NULL,
 * ZSTD_gpuChunk_processBlock() leaves them in the pinned buffer, at blockSeqs.
 * The buffers are reused : before each call, the sequences of every block below
 * the global index ZSTD_gpuChunk_mustBeDone() returns must no longer be in use.
 * All of them are gone once the match finder is freed. */
unsigned ZSTD_gpuChunk_mustBeDone(const ZSTD_GpuMatchFinder* gpuMF);

/**
 * Perform GPU-accelerated match finding for a single block (synchronous).
 * @return Number of sequences written, or error code
 */
/* The GPU path never emits repcodes : both rep arrays are passed through
 * unchanged (all zero). */
size_t ZSTD_compressBlock_gpu(
    ZSTD_GpuMatchFinder* gpuMF,
    ZSTD_Sequence* dst,
    size_t dstCapacity,
    void const* src,
    size_t srcSize,
    unsigned rep[ZSTD_REP_NUM],
    unsigned repOut[ZSTD_REP_NUM]);

/**
 * Check if GPU match finding should be used for this context.
 * @return 1 if GPU should be used, 0 otherwise.
 */
int ZSTD_shouldUseGpu(ZSTD_CCtx const* zc);

/**
 * GPU-accelerated version of ZSTD_buildSeqStore.
 */
size_t ZSTD_buildSeqStore_gpu(ZSTD_CCtx* zc, void const* src, size_t srcSize);

/**
 * Fill @seqStore from the GPU sequences of the block @src, mapping offsets to
 * repcodes : @prevRep is the history before the block, @nextRep receives the
 * one after it. Thread-safe on distinct arguments (G50).
 * @lits (G65) : the block's literals, already collected, or NULL. They are not copied then :
 * @seqStore refers to them. @return : 0 if @nbLits does not fit the sequences, nothing is
 * of any use then.
 */
int ZSTD_gpuConvertSequences(SeqStore_t* seqStore,
                              const U32 prevRep[ZSTD_REP_NUM], U32 nextRep[ZSTD_REP_NUM],
                              const ZSTD_GpuSequence* seqs, size_t nbSeq,
                              const void* src, size_t srcSize,
                              const BYTE* lits, size_t nbLits);


#ifdef __cplusplus
}
#endif

#endif /* ZSTD_CUDA_MATCHFINDER_H */
