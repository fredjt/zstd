/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

/* One compression context, reused with --gpu parameters across frames (G51).
 *
 * - The level changes from frame to frame, and with it the window : a match
 *   finder kept from a larger window must not emit offsets the new frame does
 *   not allow. The data repeats at a distance between the windows of levels 1
 *   and 3, and is decoded by the streaming decoder, which enforces the window.
 * - Some frames are abandoned right after they started the match finder in the
 *   background; the next frame has to cope, with or without a dictionary.
 *
 * - Input streamed in pieces of random sizes makes GPU batches of all sizes :
 *   the encoder threads read the sequences straight from the GPU's transfer
 *   buffers, which are reused a few batches later (G53).
 *
 * - Data made of short copies, often at the same distance as the one before :
 *   the choice between a repeat offset and a candidate (G54), in all the
 *   positions relative to the greedy's rows, windows and segments.
 *
 * Exit status : the number of bad frames. */

#define ZSTD_STATIC_LINKING_ONLY
#include "zstd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SRC_SIZE ((size_t)20 << 20)
#define PERIOD   900000

static int decodes(const void* c, size_t cSize, const char* src, size_t srcSize,
                   const void* dict, size_t dictSize)
{
    char* const out = (char*)malloc(srcSize + 1);
    ZSTD_DCtx* const dctx = ZSTD_createDCtx();
    ZSTD_inBuffer in;
    size_t pos = 0, r = 1;
    int ok;
    if (!out || !dctx) exit(100);
    in.src = c; in.size = cSize; in.pos = 0;
    if (dict) ZSTD_DCtx_loadDictionary(dctx, dict, dictSize);
    while (r) {
        size_t const room = srcSize + 1 - pos < 300000 ? srcSize + 1 - pos : 300000;
        size_t const inPos = in.pos;
        ZSTD_outBuffer o;
        o.dst = out + pos; o.size = room; o.pos = 0;
        r = ZSTD_decompressStream(dctx, &o, &in);
        if (ZSTD_isError(r)) { fprintf(stderr, "decoding : %s\n", ZSTD_getErrorName(r)); break; }
        pos += o.pos;
        if (r && o.pos == 0 && in.pos == inPos) break;   /* truncated */
    }
    ok = (r == 0) && in.pos == cSize && pos == srcSize && !memcmp(out, src, srcSize);
    ZSTD_freeDCtx(dctx);
    free(out);
    return ok;
}

/* Compress @src in pieces of up to @maxPiece bytes. */
static size_t compressPieces(ZSTD_CCtx* cctx, char* dst, size_t cap,
                             const char* src, size_t srcSize, size_t maxPiece)
{
    size_t pos = 0, out = 0;
    for (;;) {
        size_t const left = srcSize - pos;
        size_t const want = 1 + (((size_t)rand() << 12) ^ (size_t)rand()) % maxPiece;
        int const last = want >= left;
        ZSTD_inBuffer in;
        ZSTD_outBuffer o;
        size_t r;
        in.src = src + pos; in.size = last ? left : want; in.pos = 0;
        o.dst = dst + out; o.size = cap - out; o.pos = 0;
        r = ZSTD_compressStream2(cctx, &o, &in, last ? ZSTD_e_end : ZSTD_e_continue);
        if (ZSTD_isError(r)) return r;
        pos += in.pos;
        out += o.pos;
        if (last && r == 0) return out;
    }
}

static size_t rnd(size_t n) { return (((size_t)rand() << 12) ^ (size_t)rand()) % n; }

static void genRepeats(char* buf, size_t size)
{
    static const size_t lengths[] = { 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 64, 200, 300, 4096 };
    static const size_t literals[] = { 0, 0, 1, 1, 2, 3, 5, 12, 40 };
    size_t pos = 0, dist = 77, n;
    while (pos < 4096) buf[pos++] = (char)rand();
    while (pos < size) {
        if (rnd(10) >= 6) dist = 1 + (rnd(3) ? rnd(pos < 1000000 ? pos : 1000000) : rnd(8));
        for (n = lengths[rnd(20)]; n && pos < size; n--, pos++) buf[pos] = buf[pos - dist];
        for (n = literals[rnd(9)]; n && pos < size; n--) buf[pos++] = (char)rand();
    }
}

int main(void)
{
    static const int levels[] = { 3, 1, 5, 1, 3, 9, 1 };
    size_t const cap = ZSTD_compressBound(SRC_SIZE);
    char* const src = (char*)malloc(SRC_SIZE);
    char* const dst = (char*)malloc(cap);
    int threads, abandon, bad = 0;
    size_t i;
    if (!src || !dst) return 100;
    srand(7);
    for (i = 0; i < PERIOD; i++) src[i] = (char)rand();
    for (; i < SRC_SIZE; i++) src[i] = src[i - PERIOD];
    for (i = 0; i < SRC_SIZE; i += 4096) src[i] = (char)rand();

    for (threads = 1; threads <= 4; threads += 3)
    for (abandon = 0; abandon <= 1; abandon++) {
        ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        if (!cctx) return 100;
        for (i = 0; i < sizeof(levels) / sizeof(levels[0]); i++) {
            int const useDict = abandon && (i & 1);
            size_t const srcSize = (i % 3 == 2) ? SRC_SIZE / 7 : SRC_SIZE;
            size_t cSize;
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, threads);
            if (abandon) {
                ZSTD_inBuffer in;
                ZSTD_outBuffer o;
                in.src = src; in.size = (size_t)9 << 20; in.pos = 0;
                o.dst = dst; o.size = cap; o.pos = 0;
                ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, levels[(i + 1) % 5]);
                cSize = ZSTD_compressStream2(cctx, &o, &in, ZSTD_e_continue);
                if (ZSTD_isError(cSize)) { fprintf(stderr, "abandoned frame : %s\n", ZSTD_getErrorName(cSize)); bad++; }
                ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
            }
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, levels[i]);
            if (useDict) ZSTD_CCtx_loadDictionary(cctx, src + 5000, 300000);
            cSize = ZSTD_compress2(cctx, dst, cap, src, srcSize);
            if (ZSTD_isError(cSize)
                || !decodes(dst, cSize, src, srcSize, useDict ? src + 5000 : NULL, 300000)) {
                fprintf(stderr, "bad frame : threads %d, level %d, frame %u%s\n",
                        threads, levels[i], (unsigned)i, useDict ? ", dictionary" : "");
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
    }

    for (threads = 1; threads <= 16; threads *= 4) {
        static const size_t maxPiece[] = { 300000, 1500000, 5000000 };
        ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        if (!cctx) return 100;
        for (i = 0; i < 6; i++) {
            size_t cSize;
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, threads);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1 + (int)(i & 3));
            cSize = compressPieces(cctx, dst, cap, src, SRC_SIZE, maxPiece[i % 3]);
            if (ZSTD_isError(cSize) || !decodes(dst, cSize, src, SRC_SIZE, NULL, 0)) {
                fprintf(stderr, "bad frame : threads %d, pieces up to %u\n", threads, (unsigned)maxPiece[i % 3]);
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
    }

    for (i = 0; i < 12; i++) {
        static const int lv[] = { 1, 3, 5 };
        size_t const srcSize = SRC_SIZE / 4 - i * 4099;
        ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        size_t cSize;
        if (!cctx) return 100;
        genRepeats(src, srcSize);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, (i & 1) ? 4 : 1);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, lv[i % 3]);
        cSize = ZSTD_compress2(cctx, dst, cap, src, srcSize);
        if (ZSTD_isError(cSize) || !decodes(dst, cSize, src, srcSize, NULL, 0)) {
            fprintf(stderr, "bad frame : repeats, level %d\n", lv[i % 3]);
            bad++;
        }
        ZSTD_freeCCtx(cctx);
    }
    free(src);
    free(dst);
    return bad;
}
