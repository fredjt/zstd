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
 * gpu_mf_local - G43 Phase 2a comparison tool (the in-process reference).
 *
 * Drives the REAL GPU match finder in this process over an input file and
 * dumps the sequences, for comparison against the daemon-served sequences
 * (gpu_mf_probe). This is the "cold" side of the comparison : it pays the
 * per-process context-init floor (G39) that the persistent daemon removes,
 * and it prints that floor so the saving is visible in one run.
 *
 * The driving mirrors the library's GPU path exactly :
 *   chunk mode : create -> reset -> chunk_begin(whole input) ->
 *                processBlock per 128 KB block   (the chunk pipeline)
 *   sync  mode : create -> reset -> compressBlock_gpu per 128 KB block
 *                (the synchronous single-block path, ZSTD_GPU_SYNC=1)
 * Both modes use the protocol-default parameters (gpu_server_proto.h), so
 * a gpu_mf_local run and a gpu_mf_probe run over the same input must
 * produce byte-identical sequence dumps.
 *
 * usage : gpu_mf_local <input> <dump> <chunk|sync>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#include "gpu_server_proto.h"
#include "zstd_cuda_matchfinder.h"

#define ZSRV_LOCAL_ASSERTS 1
#if ZSRV_LOCAL_ASSERTS
/* The hint the daemon-side create must receive has to equal the one the
 * in-process library path passes (ZSTD_BLOCKSIZE_MAX). */
_Static_assert(ZSRV_MF_SRC_SIZE_HINT == ZSTD_BLOCKSIZE_MAX,
               "ZSRV_MF_SRC_SIZE_HINT must equal ZSTD_BLOCKSIZE_MAX");
#endif

static double gpu_mf_local_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static unsigned char* gpu_mf_local_read_file(const char* path, size_t* sizeOut)
{
    FILE* const f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long const len = ftell(f);
    if (len < 0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char* const buf = (unsigned char*)malloc((size_t)len ? (size_t)len : 1);
    if (!buf) { fclose(f); return NULL; }
    size_t const rd = fread(buf, 1, (size_t)len, f);
    fclose(f);
    if (rd != (size_t)len) { free(buf); return NULL; }
    *sizeOut = (size_t)len;
    return buf;
}

static ZSTD_GpuCompressionParameters gpu_mf_local_params(void)
{
    ZSTD_GpuCompressionParameters p;
    p.hashLog   = ZSRV_DEF_HASHLOG;
    p.chainLog  = ZSRV_DEF_CHAINLOG;
    p.searchLog = ZSRV_DEF_SEARCHLOG;
    p.minMatch  = ZSRV_DEF_MINMATCH;
    p.strategy  = ZSRV_DEF_STRATEGY;
    p.windowLog = ZSRV_DEF_WINDOWLOG;
    return p;
}

/* Append one block's sequences to the dump stream. */
static int gpu_mf_local_write_block(FILE* dump, uint64_t nbSeq,
                                    const ZSTD_GpuSequence* seqs)
{
    if (fwrite(&nbSeq, sizeof(nbSeq), 1, dump) != 1) return -1;
    if (nbSeq > 0 && fwrite(seqs, sizeof(ZSTD_GpuSequence), (size_t)nbSeq, dump) != nbSeq)
        return -1;
    return 0;
}

int main(int argc, char** argv)
{
    if (argc != 4 ||
        (strcmp(argv[3], "chunk") != 0 && strcmp(argv[3], "sync") != 0)) {
        fprintf(stderr,
                "usage: %s <input> <dump> <chunk|sync>\n"
                "  drives the in-process GPU match finder and dumps its sequences\n"
                "  (the reference gpu_mf_probe compares against).\n", argv[0]);
        return 2;
    }
    const char* const inputPath = argv[1];
    const char* const dumpPath  = argv[2];
    int const sync = (strcmp(argv[3], "sync") == 0);

    size_t N = 0;
    unsigned char* const buf = gpu_mf_local_read_file(inputPath, &N);
    if (!buf) {
        fprintf(stderr, "gpu_mf_local: cannot read %s\n", inputPath);
        return 1;
    }

    /* The floor a daemon-less client pays : this process's first CUDA call. */
    double const t0 = gpu_mf_local_now_ms();
    cudaError_t const e = cudaFree(0);
    double const initMs = gpu_mf_local_now_ms() - t0;
    if (e != cudaSuccess) {
        fprintf(stderr, "gpu_mf_local: cudaFree(0) failed: %s\n",
                cudaGetErrorString(e));
        return 1;
    }

    ZSTD_GpuMatchFinder* mf = NULL;
    ZSTD_GpuCompressionParameters const gp = gpu_mf_local_params();
    size_t err = ZSTD_createGpuMatchFinder(&mf, &gp,
                                           (size_t)ZSRV_MF_SRC_SIZE_HINT);
    if (err) {
        fprintf(stderr, "gpu_mf_local: match finder creation failed (%zzu)\n", err);
        return 1;
    }
    err = ZSTD_gpuMatchFinder_reset(mf);   /* mirror the probe's MF_RESET */
    if (err) {
        fprintf(stderr, "gpu_mf_local: reset failed (%zzu)\n", err);
        ZSTD_freeGpuMatchFinder(mf);
        return 1;
    }

    FILE* const dump = fopen(dumpPath, "wb");
    if (!dump) {
        perror("gpu_mf_local: dump");
        ZSTD_freeGpuMatchFinder(mf);
        return 1;
    }
    {
        uint64_t const dm = ZSRV_DUMP_MAGIC;
        uint64_t const dv = ZSRV_DUMP_VERSION;
        if (fwrite(&dm, sizeof(dm), 1, dump) != 1 ||
            fwrite(&dv, sizeof(dv), 1, dump) != 1) {
            fprintf(stderr, "gpu_mf_local: dump write failed\n");
            fclose(dump);
            ZSTD_freeGpuMatchFinder(mf);
            return 1;
        }
    }

    ZSTD_GpuSequence* const seqs = (ZSTD_GpuSequence*)malloc(
        ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
    if (!seqs) {
        fprintf(stderr, "gpu_mf_local: out of memory\n");
        fclose(dump);
        ZSTD_freeGpuMatchFinder(mf);
        return 1;
    }

    uint64_t totalSeqs = 0;
    uint64_t nBlocks = 0;
    int failed = 0;
    double const t1 = gpu_mf_local_now_ms();

    if (sync) {
        for (size_t off = 0; off < N;
             off += (size_t)ZSTD_BLOCKSIZE_MAX) {
            size_t const sz = (N - off < (size_t)ZSTD_BLOCKSIZE_MAX)
                            ? (N - off) : (size_t)ZSTD_BLOCKSIZE_MAX;
            unsigned rep[ZSTD_REP_NUM] = {0, 0, 0};
            size_t const nb = ZSTD_compressBlock_gpu(
                mf, (ZSTD_Sequence*)seqs, ZSTD_GPU_MAX_SEQUENCES,
                buf + off, sz, rep, rep);
            if (ZSTD_isError(nb)) {
                fprintf(stderr, "gpu_mf_local: compressBlock_gpu block %llu failed (%zzu)\n",
                        (unsigned long long)nBlocks, nb);
                failed = 1;
                break;
            }
            if (gpu_mf_local_write_block(dump, (uint64_t)nb, seqs)) { failed = 1; break; }
            totalSeqs += (uint64_t)nb;
            nBlocks++;
        }
    } else {
        err = ZSTD_gpuChunk_begin(mf, buf, N);
        if (err) {
            fprintf(stderr, "gpu_mf_local: chunk_begin failed (%zzu)\n", err);
            failed = 1;
        } else {
            uint64_t const nB =
                (uint64_t)((N + (size_t)ZSTD_BLOCKSIZE_MAX - 1) / (size_t)ZSTD_BLOCKSIZE_MAX);
            for (uint64_t b = 0; b < nB && !failed; b++) {
                size_t const nb = ZSTD_gpuChunk_processBlock(mf, seqs,
                                                             ZSTD_GPU_MAX_SEQUENCES);
                if (ZSTD_isError(nb)) {
                    fprintf(stderr, "gpu_mf_local: processBlock %llu failed (%zzu)\n",
                            (unsigned long long)b, nb);
                    failed = 1;
                    break;
                }
                if (gpu_mf_local_write_block(dump, (uint64_t)nb, seqs)) { failed = 1; break; }
                totalSeqs += (uint64_t)nb;
                nBlocks++;
            }
        }
    }

    double const driveMs = gpu_mf_local_now_ms() - t1;
    fclose(dump);
    free(seqs);
    ZSTD_freeGpuMatchFinder(mf);
    free(buf);

    if (failed) return 1;
    printf("gpu_mf_local: %s -> %s : %llu blocks, %llu sequences, "
           "context-init %.1f ms, drive %.1f ms (%s mode)\n",
           inputPath, dumpPath,
           (unsigned long long)nBlocks, (unsigned long long)totalSeqs,
           initMs, driveMs, sync ? "sync" : "chunk");
    return 0;
}
