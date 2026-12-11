/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

/* gpu_sb_probe.c : small-buffer streaming probe (G44).
 *
 * Compresses <src> through the streaming API (ZSTD_compressStream2) with an
 * output buffer of <dstCap> bytes, draining to <dst.zst> as it fills - the
 * canonical small-buffer caller pattern. Used by tests/gpu_tests.sh to pin
 * the streaming GPU behavior (G44) : with a buffer below compressBound the
 * bulk shortcut cannot fire, so this exercises the per-block GPU path
 * (ZSTD_buildSeqStore's gate), which is valid but pays the per-batch costs.
 *
 * The context setup mirrors the CLI's (programs/fileio.c) : a plain CCtx,
 * parameters set before the first compress call, dictionary loaded after.
 *
 * usage : gpu_sb_probe <src> <dst.zst> <gpu 0|1> <level> <dstCap|0=bound>
 *                      [dictFile] [ldm 0|1]
 *
 *   gpu     : 1 sets ZSTD_c_gpuMatchFinder before the frame starts
 *   level   : compression level
 *   dstCap  : output buffer size ; 0 = ZSTD_compressBound(srcSize) (the
 *             bulk-shortcut mode)
 *   dictFile: optional raw dictionary (ZSTD_CCtx_loadDictionary)
 *   ldm     : optional 1 enables ZSTD_c_enableLongDistanceMatching (--long)
 *
 * stdout : "<frame bytes> <seconds>" ; library warnings pass through stderr.
 * exit   : 0 on success, 2 on usage/parameter errors, 3 on a stuck stream.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "zstd.h"

static double gpu_sb_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void* gpu_sb_readFile(const char* path, long* outSize)
{
    FILE* const f = fopen(path, "rb");
    long size;
    void* buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    size = ftell(f);
    if (size < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = malloc((size_t)size + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *outSize = size;
    return buf;
}

int main(int argc, char** argv)
{
    const char* srcPath;
    const char* dstPath;
    int gpu, level;
    long dstCapArg;
    const char* dictPath = NULL;
    int ldm = 0;
    long srcSize = 0, dictSize = 0;
    char *src, *dict = NULL;
    size_t bound, dstCap;
    ZSTD_CCtx* cctx;
    FILE* fdst;
    char* dst;
    ZSTD_outBuffer out;
    ZSTD_inBuffer in;
    double t0, t1;
    size_t r;
    int tries;

    if (argc < 6 || argc > 8) {
        fprintf(stderr, "usage: %s <src> <dst.zst> <gpu 0|1> <level> <dstCap|0=bound> [dictFile] [ldm 0|1]\n", argv[0]);
        return 2;
    }
    srcPath = argv[1];
    dstPath = argv[2];
    gpu = atoi(argv[3]);
    level = atoi(argv[4]);
    dstCapArg = atol(argv[5]);
    if (argc >= 7) dictPath = argv[6];
    if (argc >= 8) ldm = atoi(argv[7]);
    /* "-" in the dictFile slot means "no dictionary" : callers can always
     * pass both trailing arguments without shell word-splitting games. */
    if (dictPath && strcmp(dictPath, "-") == 0) dictPath = NULL;

    src = (char*)gpu_sb_readFile(srcPath, &srcSize);
    if (!src) { fprintf(stderr, "cannot read %s\n", srcPath); return 2; }
    if (dictPath) {
        dict = (char*)gpu_sb_readFile(dictPath, &dictSize);
        if (!dict) { fprintf(stderr, "cannot read dict %s\n", dictPath); return 2; }
    }

    bound = ZSTD_compressBound((size_t)srcSize);
    dstCap = dstCapArg > 0 ? (size_t)dstCapArg : bound;

    cctx = ZSTD_createCCtx();
    if (!cctx) { fprintf(stderr, "createCCtx failed\n"); return 2; }
    r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    if (ZSTD_isError(r)) { fprintf(stderr, "level: %s\n", ZSTD_getErrorName(r)); return 2; }
    if (gpu) {
        r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, 1);
        if (ZSTD_isError(r)) { fprintf(stderr, "gpu param rejected: %s\n", ZSTD_getErrorName(r)); return 2; }
    }
    if (ldm) {
        r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_enableLongDistanceMatching, 1);
        if (ZSTD_isError(r)) { fprintf(stderr, "ldm param rejected: %s\n", ZSTD_getErrorName(r)); return 2; }
    }
    if (dict) {
        r = ZSTD_CCtx_loadDictionary(cctx, dict, (size_t)dictSize);
        if (ZSTD_isError(r)) { fprintf(stderr, "dict: %s\n", ZSTD_getErrorName(r)); return 2; }
    }

    fdst = fopen(dstPath, "wb");
    if (!fdst) { fprintf(stderr, "cannot open %s\n", dstPath); return 2; }
    dst = (char*)malloc(dstCap);
    if (!dst) { fprintf(stderr, "oom\n"); return 2; }
    out.dst = dst; out.size = dstCap; out.pos = 0;
    in.src = src;  in.size = (size_t)srcSize; in.pos = 0;

    t0 = gpu_sb_now();
    /* feed + continue until the input is consumed, draining as we go */
    while (in.pos < in.size) {
        r = ZSTD_compressStream2(cctx, &out, &in, ZSTD_e_continue);
        if (ZSTD_isError(r)) { fprintf(stderr, "continue: %s\n", ZSTD_getErrorName(r)); return 2; }
        if (out.pos == out.size) {
            if (fwrite(dst, 1, out.pos, fdst) != out.pos) { fprintf(stderr, "write failed\n"); return 2; }
            out.pos = 0;
        }
        if (r == 0 && out.pos == 0 && in.pos < in.size) {
            fprintf(stderr, "stalled : no progress with a drained buffer\n");
            return 3;
        }
    }
    /* end the frame, draining as needed */
    tries = 0;
    while (1) {
        r = ZSTD_compressStream2(cctx, &out, &in, ZSTD_e_end);
        if (ZSTD_isError(r)) { fprintf(stderr, "end: %s\n", ZSTD_getErrorName(r)); return 2; }
        if (out.pos == out.size) {
            if (fwrite(dst, 1, out.pos, fdst) != out.pos) { fprintf(stderr, "write failed\n"); return 2; }
            out.pos = 0;
        }
        if (r == 0) break;   /* frame complete */
        if (++tries > 10000000) { fprintf(stderr, "end loop did not converge\n"); return 3; }
    }
    t1 = gpu_sb_now();
    if (out.pos && fwrite(dst, 1, out.pos, fdst) != out.pos) { fprintf(stderr, "write failed\n"); return 2; }
    fclose(fdst);

    {   long written = 0;
        FILE* const chk = fopen(dstPath, "rb");
        if (chk) { fseek(chk, 0, SEEK_END); written = ftell(chk); fclose(chk); }
        printf("%ld %.3f\n", written, t1 - t0);
    }
    ZSTD_freeCCtx(cctx);
    free(dst); free(src); if (dict) free(dict);
    return 0;
}
