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
 * zstd_gpu_mf_remote.h - G43 phase 2b : remote (daemon-hosted) GPU match
 * finder transport.
 *
 * When ZSTD_GPU_SERVER is set (any non-empty value other than '0'), the
 * library's GPU match finder is served by the persistent GPU server
 * (gpu_server/zstd_gpu_server) over the AF_UNIX protocol of
 * zstd_gpu_server_proto.h instead of a local CUDA context : the client
 * process never initializes CUDA, so it never pays the per-process
 * context-init floor (G39, ~0.10 s) that dominates small inputs, and a
 * machine with no CUDA toolchain stack loaded still gets GPU match
 * finding.
 *
 * A remote match finder is an ordinary ZSTD_GpuMatchFinder with
 * remoteFd >= 0 ; the library's public match-finder API
 * (zstd_cuda_matchfinder.cu) dispatches to the operations below per
 * context. The sequences the daemon produces are bit-identical to the
 * local path's (verified in G43 phase 2a), so frames are byte-identical
 * between the two backends.
 *
 * Only built when the CUDA path is enabled. The daemon and the
 * comparison tools compile zstd_cuda_matchfinder.cu without this module
 * and link no-op stubs instead (gpu_server/gpu_mf_stubs.c) : they never
 * create a remote context.
 */

#ifndef ZSTD_GPU_MF_REMOTE_H
#define ZSTD_GPU_MF_REMOTE_H

#include "zstd_cuda_matchfinder.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * ZSTD_gpuMfRemote_wanted:
 * 1 when this process should use a daemon-hosted match finder
 * (ZSTD_GPU_SERVER set to a non-empty, non-'0' value). The result is
 * cached : the environment is read once.
 */
int ZSTD_gpuMfRemote_wanted(void);

/**
 * G64 : ZSTD_GPU_SERVER=auto. A server of the user's own is used if it is up; if not, the
 * caller may start one (the library does not start processes) :
 * autoMissing : 1 : it is not up. Otherwise nothing is to be done.
 * expect : one has been started. Call it before anything else asks for the server.
 * giveUp : it does not work. @return : 1 : use a local GPU, from now on.
 * isUp : 1 if a server was there from the beginning, so that the GPU can be used at once.
 *        This never changes, unlike `wanted` : the layout of a frame depends on it.
 * sockPath : @return : 0 if it does not fit.
 */
int ZSTD_gpuMfRemote_autoMissing(void);
void ZSTD_gpuMfRemote_expect(void);
int ZSTD_gpuMfRemote_giveUp(void);
int ZSTD_gpuMfRemote_isUp(void);
int ZSTD_gpuMfRemote_sockPath(char* path, size_t size);

/**
 * ZSTD_gpuMfRemote_create:
 * Connect to the daemon, MF_CREATE with the given parameters, and return
 * a ZSTD_GpuMatchFinder with remoteFd >= 0 in *outMF. On failure *outMF
 * is NULL and a zstd error is returned ; no local CUDA resource is
 * touched, so no G8 device claim is taken (the daemon enforces its own
 * one-session cap, refusing a second MF_CREATE with ZSRV_EBUSY).
 */
size_t ZSTD_gpuMfRemote_create(ZSTD_GpuMatchFinder** outMF,
                               ZSTD_GpuCompressionParameters const* cParams,
                               size_t srcSizeHint);

/**
 * ZSTD_gpuMfRemote_chunkBegin:
 * MF_CHUNK_BEGIN - hand the frame chunk's bytes to the daemon's chunk
 * pipeline. Mirrors ZSTD_gpuChunk_begin (same NULL-src rejection).
 */
size_t ZSTD_gpuMfRemote_chunkBegin(ZSTD_GpuMatchFinder* gpuMF,
                                   void const* src, size_t srcSize);

/**
 * ZSTD_gpuMfRemote_loadDict:
 * MF_DICT / MF_DICT_REUSE - dictionary-aware matching over the daemon (G45).
 * Injects the dict's tail (min(dictSize, the MF's windowSize)) into the
 * hosted match finder, mirroring the local ZSTD_gpuMatchFinder_loadDict.
 * A process-static cache of the last sent tail plus an exact memcmp lets
 * the reuse tag skip the transfer when the same dict comes back (the CLI's
 * many-files-one-dict case creates a fresh session per file). A daemon
 * without ZSRV_CAP_DICT leaves the MF dict-unaware and warns once.
 */
size_t ZSTD_gpuMfRemote_loadDict(ZSTD_GpuMatchFinder* gpuMF,
                                 void const* dictSrc, size_t dictSize);

/**
 * ZSTD_gpuMfRemote_nextBlock:
 * MF_NEXT_BLOCK - the current block's sequences from the daemon's chunk
 * pipeline. Mirrors ZSTD_gpuChunk_processBlock (dstCapacity overrun ->
 * GPU_allocationFailed, as the local waitBlock does).
 */
size_t ZSTD_gpuMfRemote_nextBlock(ZSTD_GpuMatchFinder* gpuMF,
                                  ZSTD_GpuSequence* dst, size_t dstCapacity);

/**
 * ZSTD_gpuMfRemote_block:
 * MF_BLOCK - one block's sequences, synchronous path. Mirrors
 * ZSTD_compressBlock_gpu (srcSize < 4 -> 0 ; the GPU path never emits
 * repcodes, so no repcodes are transferred).
 */
size_t ZSTD_gpuMfRemote_block(ZSTD_GpuMatchFinder* gpuMF,
                              ZSTD_GpuSequence* dst, size_t dstCapacity,
                              void const* src, size_t srcSize);

/**
 * ZSTD_gpuMfRemote_reset:
 * MF_RESET - reset the daemon's match finder for a new frame. The daemon
 * applies ZSTD_resetGpuMatchFinder, the same function the in-process
 * path calls, so both sides' state evolves identically across frames.
 */
size_t ZSTD_gpuMfRemote_reset(ZSTD_GpuMatchFinder* gpuMF);

/**
 * G62 : the shared pipeline (gpuMF->remotePipe, see ZSRV_TAG_MF_ATTACH).
 * pipeSubmit : hand the staged batch to the daemon. Its sequences will be in h_seq[*seqBuf].
 * pipeWait : until the batch submitted last in @slot, if any, is finished.
 * pipeReset : ZSTD_resetGpuMatchFinder() on the daemon's side.
 * pipeStartFrame : ZSTD_gpuMf_startFrame(), idem (G67).
 */
size_t ZSTD_gpuMfRemote_pipeSubmit(ZSTD_GpuMatchFinder* gpuMF, unsigned* seqBuf);
size_t ZSTD_gpuMfRemote_pipeWait(ZSTD_GpuMatchFinder* gpuMF, unsigned slot);
int ZSTD_gpuMfRemote_pipeIsDone(const ZSTD_GpuMatchFinder* gpuMF, unsigned slot);   /* without waiting */
size_t ZSTD_gpuMfRemote_pipeReset(ZSTD_GpuMatchFinder* gpuMF);
size_t ZSTD_gpuMfRemote_pipeStartFrame(ZSTD_GpuMatchFinder* gpuMF);

/**
 * G63 : lend the daemon's input buffers to the caller. @return : their number, 0 : none.
 * They are the first bytes of the shared memory. It stays, and the daemon ours, until
 * they are returned, even if gpuMF is freed before (e.g. after a failure, when the rest of
 * the input is compressed on the CPU from there). No other match finder can be created
 * in between.
 */
unsigned ZSTD_gpuMfRemote_lendInput(ZSTD_GpuMatchFinder* gpuMF, void** bufs, unsigned maxNb, size_t size);
void ZSTD_gpuMfRemote_forgetInput(ZSTD_GpuMatchFinder* gpuMF);   /* before that, if gpuMF still exists */
void ZSTD_gpuMfRemote_returnInput(void);

/**
 * ZSTD_gpuMfRemote_release:
 * MF_FREE (best effort) + close + free the remote match finder. The
 * daemon also releases the match finder on disconnect, so a daemon that
 * died mid-session cannot leak it.
 */
void ZSTD_gpuMfRemote_release(ZSTD_GpuMatchFinder* gpuMF);

#ifdef __cplusplus
}
#endif

#endif /* ZSTD_GPU_MF_REMOTE_H */
