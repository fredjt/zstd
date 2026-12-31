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
 * - Long-distance matching (G57) with windows of 1 to 8 MB, so that its round
 *   buffer wraps all the time; in one piece, in pieces of random sizes, announced
 *   ahead (ZSTD_CCtx_setGpuNextInput) or not, after abandoned frames.
 *
 * - Announced frames (ZSTD_CCtx_announceGpuFrame, G58) : with the right size or a
 *   wrong one, and as the last on the GPU when they are not, so that CUDA is shut
 *   down and started again.
 *
 * - Input buffers given to the GPU (ZSTD_CCtx_setGpuInputBuffers, G59) : all of
 *   them, some, replaced within a frame, and freed after an abandoned one. The
 *   frames must be the same as without.
 *
 * - Announced input that does not come (G60) : other data, in pieces, more or less
 *   than announced, or with too little room for the output, when the GPU and the
 *   encoder threads have started with it; contexts reset, or freed, at that point.
 *
 * - Input buffers borrowed from a GPU server (ZSTD_CCtx_borrowGpuInputBuffers, G63),
 *   only with ZSTD_GPU_SERVER set : frames completed, abandoned half-way, never
 *   started, and of another size than announced; the context freed or used again.
 *
 * - Series (ZSTD_CCtx_announceGpuSeries, G66) : frames of many sizes, some of them
 *   abandoned, not announced, or not of the announced size; twice the same series
 *   must give the same frames.
 * - Next frame (ZSTD_CCtx_setGpuNextFrame, G67) : the GPU starts a frame while the one
 *   before is finished. It then comes as announced, or from elsewhere, or with another size
 *   or level, or after a reset, or its input is ready late; the frame after it too (G68). Always the same frames as without.
 * - Next input that never comes (G71) : the frame ends with an empty call instead, and the
 *   buffer is freed right after it, as zstd.h allows. For the sanitizers.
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

static size_t rnd(size_t n);

/* Noise that repeats at distances of 1 to 7 MB, with changes : only LDM finds it. */
static void genFar(char* buf, size_t size)
{
    size_t pos, n;
    for (pos = 0; pos < size && pos < ((size_t)1 << 20); pos++) buf[pos] = (char)rand();
    while (pos < size) {
        size_t const dist = pos < ((size_t)8 << 20) ? 1 + rnd(pos) : ((size_t)1 << 20) + rnd((size_t)6 << 20);
        for (n = 100 + rnd(60000); n && pos < size; n--, pos++) buf[pos] = buf[pos - dist];
        for (n = rnd(300); n && pos < size; n--) buf[pos++] = (char)rand();
    }
}

/* Like the CLI : two buffers in turn, the second announced (and filled) while the
 * first is compressed, then overwritten.
 * @lock : bit 0, 1 : give that buffer to the GPU; 4 : change that after each piece;
 * 8 : abandon the frame half-way. */
static size_t compressAnnounced(ZSTD_CCtx* cctx, char* dst, size_t cap,
                                const char* src, size_t srcSize, size_t chunk, int lock)
{
    char* const buf[2] = { (char*)malloc(chunk), (char*)malloc(chunk) };
    int ready[2] = { 0, 0 };
    size_t loaded[2] = { 0, 0 };
    size_t pos = 0, out = 0, r = 0;
    int k = 0;
    if (!buf[0] || !buf[1]) exit(100);
    loaded[0] = srcSize < chunk ? srcSize : chunk;
    memcpy(buf[0], src, loaded[0]);
    for (;;) {
        int const next = !k;
        if (lock && (pos == 0 || (lock & 4))) {
            int const which = pos == 0 ? lock & 3 : (int)rnd(4);
            const void* b[2] = { NULL, NULL };
            if (which & 1) b[0] = buf[0];
            if (which & 2) b[1] = buf[1];
            ZSTD_CCtx_setGpuInputBuffers(cctx, b, which ? 2 : 0, chunk);
        }
        if ((lock & 8) && pos > srcSize / 2) break;
        size_t const nextPos = pos + loaded[k];
        int const last = nextPos == srcSize;
        ZSTD_inBuffer in;
        ZSTD_outBuffer o;
        if (last) {
            ZSTD_CCtx_setGpuNextInput(cctx, NULL, 0, NULL, NULL);
        } else {
            loaded[next] = srcSize - nextPos < chunk ? srcSize - nextPos : chunk;
            memcpy(buf[next], src + nextPos, loaded[next]);
            ready[next] = 1;
            ZSTD_CCtx_setGpuNextInput(cctx, buf[next], chunk, &ready[next], &loaded[next]);
        }
        in.src = buf[k]; in.size = loaded[k]; in.pos = 0;
        o.dst = dst + out; o.size = cap - out; o.pos = 0;
        r = ZSTD_compressStream2(cctx, &o, &in, last ? ZSTD_e_end : ZSTD_e_continue);
        if (ZSTD_isError(r) || in.pos != in.size) break;
        out += o.pos;
        memset(buf[k], 0x55, chunk);   /* it is ours again */
        if (last) break;
        pos = nextPos;
        k = next;
    }
    if (lock & 8) {
        ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
        memset(buf[0], 0x33, chunk);
    }
    if (lock) ZSTD_CCtx_setGpuInputBuffers(cctx, NULL, 0, 0);
    free(buf[0]);
    free(buf[1]);
    return ZSTD_isError(r) ? r : out;
}

/* Announce something, then compress something else. @how : see below. */
static size_t compressMisannounced(ZSTD_CCtx* cctx, char* dst, size_t cap,
                                   const char* src, size_t srcSize, size_t chunk, int how)
{
    char* const buf = (char*)malloc(chunk);
    int const ready = 1;
    size_t loaded = 0, pos = 0, out = 0, r;
    if (!buf) exit(100);
    for (;;) {
        size_t const size = srcSize - pos < chunk ? srcSize - pos : chunk;
        size_t const nextSize = srcSize - pos - size < chunk ? srcSize - pos - size : chunk;
        const char* next = src + pos + size;
        size_t done = 0;
        loaded = nextSize;
        if (how == 0) { memset(buf, 0, chunk); next = buf; }                  /* garbage, elsewhere */
        if (how == 1) { memcpy(buf, next, nextSize); next = buf; }            /* the right data, elsewhere */
        if (how == 2) loaded = nextSize / 2;                                  /* only a part */
        if (how == 3 && srcSize - pos - size > chunk + 100000) loaded = chunk + 100000;   /* more */
        if (nextSize) ZSTD_CCtx_setGpuNextInput(cctx, next, loaded, &ready, &loaded);
        else ZSTD_CCtx_setGpuNextInput(cctx, NULL, 0, NULL, NULL);
        do {
            size_t const piece = how == 4 && pos ? 1 + rnd(1500000) : size;   /* the right data, in pieces */
            ZSTD_inBuffer in;
            ZSTD_outBuffer o;
            in.src = src + pos + done; in.size = piece < size - done ? piece : size - done; in.pos = 0;
            o.dst = dst + out; o.pos = 0;
            o.size = how == 5 && pos ? 70000 : cap - out;                     /* little room */
            if (o.size > cap - out) o.size = cap - out;
            r = ZSTD_compressStream2(cctx, &o, &in, pos + done + in.size == srcSize ? ZSTD_e_end : ZSTD_e_continue);
            if (ZSTD_isError(r)) { free(buf); return r; }
            done += in.pos;
            out += o.pos;
        } while (done < size || (pos + size == srcSize && r));
        pos += size;
        if (pos == srcSize) break;
        if (how >= 6 && pos > srcSize / 2) break;                             /* abandoned */
    }
    if (how == 6) ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
    if (how == 7) ZSTD_freeCCtx(cctx);
    free(buf);
    return out;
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
    int const mt = ZSTD_cParam_getBounds(ZSTD_c_nbWorkers).upperBound > 0;
    if (!src || !dst) return 100;
    if (!mt) printf("library without threads\n");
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

    {   size_t plain = 0, withLdm = 0;
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        genFar(src, SRC_SIZE);
        for (i = 0; cctx && i < 24; i++) {
            int const nbThreads = (i & 1) ? 4 : 2;
            size_t const srcSize = SRC_SIZE - (i % 5) * 700001;
            size_t cSize;
            if (i % 6 == 5) { ZSTD_freeCCtx(cctx); cctx = ZSTD_createCCtx(); if (!cctx) return 100; }
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, nbThreads);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1 + (int)(i % 5));
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_enableLongDistanceMatching, i > 0);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, i < 2 ? 24 : 20 + (int)(i % 4));
            if (i % 7 == 6) {   /* abandon a frame in the middle */
                ZSTD_inBuffer in;
                ZSTD_outBuffer o;
                in.src = src; in.size = (size_t)9 << 20; in.pos = 0;
                o.dst = dst; o.size = cap; o.pos = 0;
                ZSTD_compressStream2(cctx, &o, &in, ZSTD_e_continue);
                ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
            }
            if (i < 2 || i % 3 == 0) cSize = ZSTD_compress2(cctx, dst, cap, src, srcSize);
            else if (i % 3 == 1) cSize = compressPieces(cctx, dst, cap, src, srcSize, 3000000);
            else cSize = compressAnnounced(cctx, dst, cap, src, srcSize, i & 1 ? (size_t)4 << 20 : 3333333, (int)(i % 4));
            if (ZSTD_isError(cSize) || !decodes(dst, cSize, src, srcSize, NULL, 0)) {
                fprintf(stderr, "bad frame : long distance, case %u\n", (unsigned)i);
                bad++;
                continue;
            }
            if (i == 0) plain = cSize;
            if (i == 1) withLdm = cSize;
        }
        ZSTD_freeCCtx(cctx);
        if (mt && withLdm * 2 > plain) {
            fprintf(stderr, "long distance matching found too little : %u bytes, %u without\n", (unsigned)withLdm, (unsigned)plain);
            bad++;
        }
    }

    {   ZSTD_CCtx* cctx = ZSTD_createCCtx();
        size_t plain[2] = { 0, 0 };
        for (i = 0; cctx && i < 12; i++) {
            int const level = (i & 1) ? 3 : 1;
            size_t cSize;
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, 4);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
            if (i >= 2) ZSTD_CCtx_announceGpuFrame(cctx, i % 5 == 4 ? 100000 + SRC_SIZE * (i % 2) * 9 : SRC_SIZE, i % 3 != 0);
            if (i == 9) { ZSTD_freeCCtx(cctx); cctx = ZSTD_createCCtx(); continue; }   /* announced, never compressed */
            cSize = ZSTD_compress2(cctx, dst, cap, src, SRC_SIZE);
            if (ZSTD_isError(cSize) || !decodes(dst, cSize, src, SRC_SIZE, NULL, 0)) {
                fprintf(stderr, "bad frame : announced, case %u\n", (unsigned)i);
                bad++;
            } else if (i < 2) {
                plain[i] = cSize;
            } else if (cSize != plain[i & 1]) {
                fprintf(stderr, "announced frame differs, case %u : %u bytes, not %u\n", (unsigned)i, (unsigned)cSize, (unsigned)plain[i & 1]);
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
    }

    {   static const int locks[] = { 0, 3, 1, 2, 11, 3, 7, 4, 15, 7, 3 };
        static const size_t chunks[] = { (size_t)4 << 20, 3333333, (size_t)2 << 20 };
        ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        char* const ref = (char*)malloc(cap);
        size_t refSize = 0, c;
        if (!cctx || !ref) exit(100);
        for (c = 0; c < 3; c++) for (i = 0; i < sizeof(locks) / sizeof(locks[0]); i++) {
            size_t cSize;
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, 4);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, c == 1 ? 1 : 3);
            ZSTD_CCtx_setPledgedSrcSize(cctx, SRC_SIZE);
            cSize = compressAnnounced(cctx, i ? dst : ref, cap, src, SRC_SIZE, chunks[c], locks[i]);
            if (locks[i] & 8) continue;
            if (i == 0) refSize = cSize;
            if (ZSTD_isError(cSize) || !decodes(i ? dst : ref, cSize, src, SRC_SIZE, NULL, 0)) {
                fprintf(stderr, "bad frame : input buffers, case %u.%u\n", (unsigned)c, (unsigned)i);
                bad++;
            } else if (i && (cSize != refSize || memcmp(dst, ref, cSize))) {
                fprintf(stderr, "bad frame : input buffers, case %u.%u differs\n", (unsigned)c, (unsigned)i);
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
        free(ref);
    }

    {   static const int hows[] = { 0, 1, 2, 3, 4, 5, 6, 1, 7, 0, 6, 5, 4 };
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        size_t const dictSize = 300000;
        size_t c;
        for (c = 0; c < 4; c++) for (i = 0; i < sizeof(hows) / sizeof(hows[0]); i++) {
            const char* const dict = (c & 1) ? src : NULL;
            char* const copy = (char*)malloc(SRC_SIZE);   /* to notice reads after it is gone */
            size_t cSize;
            if (!cctx || !copy) exit(100);
            memcpy(copy, src, SRC_SIZE);
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, (c & 2) ? 1 : 4);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, (i & 1) ? 1 : 3);
            if (dict) ZSTD_CCtx_loadDictionary(cctx, dict, dictSize);
            cSize = compressMisannounced(cctx, dst, cap, copy, SRC_SIZE, i % 3 ? (size_t)4 << 20 : 3333333, hows[i]);
            memset(copy, 0x77, SRC_SIZE);
            free(copy);
            if (hows[i] == 7) cctx = ZSTD_createCCtx();
            if (hows[i] >= 6) continue;
            if (ZSTD_isError(cSize) || !decodes(dst, cSize, src, SRC_SIZE, dict, dict ? dictSize : 0)) {
                fprintf(stderr, "bad frame : misannounced, case %u.%u\n", (unsigned)c, (unsigned)i);
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
    }
    {   static const size_t sizes[] = { 3000000, 100, 0, 262144, 262145, 9000000, 1, 20000000, 1048576, 700000, 5000000, 20000000 };
        size_t const nbSizes = sizeof(sizes) / sizeof(sizes[0]);
        ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        size_t first[4][12];
        int round;
        if (!cctx) exit(100);
        for (round = 0; round < 12; round++) {
            int const variant = round % 4;   /* 0, 1 : level; 2 : with irregularities; 3 : one thread */
            unsigned long long total = 0;
            for (i = 0; i < nbSizes; i++) total += sizes[i];
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, variant == 3 ? 1 : 2 + round);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, variant == 1 ? 1 : 3);
            ZSTD_CCtx_announceGpuSeries(cctx, total, 20000000);
            for (i = 0; i < nbSizes; i++) {
                size_t cSize;
                size_t const announced = (variant == 2 && i % 4 == 3) ? sizes[i] / 2 + 10 : sizes[i];
                if (!(variant == 2 && i % 5 == 4)) ZSTD_CCtx_announceGpuFrame(cctx, announced, variant != 2 && i + 1 == nbSizes);
                if (variant == 2 && i % 6 == 5) {   /* abandon it first */
                    ZSTD_inBuffer in;
                    ZSTD_outBuffer o;
                    in.src = src; in.size = sizes[i] / 2; in.pos = 0;
                    o.dst = dst; o.size = cap; o.pos = 0;
                    ZSTD_compressStream2(cctx, &o, &in, ZSTD_e_continue);
                    ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
                }
                cSize = ZSTD_compress2(cctx, dst, cap, src + (SRC_SIZE - sizes[i]) / 2, sizes[i]);
                if (ZSTD_isError(cSize) || !decodes(dst, cSize, src + (SRC_SIZE - sizes[i]) / 2, sizes[i], NULL, 0)) {
                    fprintf(stderr, "bad frame : series, round %d.%u\n", round, (unsigned)i);
                    bad++;
                } else if (round < 4) {
                    first[variant][i] = cSize;
                } else if (variant != 2 && cSize != first[variant][i]) {
                    fprintf(stderr, "bad frame : series, round %d.%u differs : %u bytes, not %u\n", round, (unsigned)i, (unsigned)cSize, (unsigned)first[variant][i]);
                    bad++;
                }
            }
        }
        ZSTD_CCtx_announceGpuSeries(cctx, 0, 0);
        ZSTD_freeCCtx(cctx);
    }

    {   static const size_t sizes[] = { 1000000, 3000000, 262145, 9000000, 300000, 700000, 8388608, 1048576, 100, 2000000, 5000000, 400000 };
        size_t const nbSizes = sizeof(sizes) / sizeof(sizes[0]);
        static size_t ref[3][12];
        static unsigned long long refHash[3][12];
        size_t const chunk = (size_t)8 << 20;
        size_t const textSize = (size_t)37 << 20;   /* all of them, and the first two again */
        char* const text = (char*)malloc(textSize);
        char* const copy = (char*)malloc(cap);
        ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        int round;
        if (!cctx || !text || !copy) exit(100);
        for (i = 0; i < textSize; i++) text[i] = src[(i + (i >> 21) * 4111) % SRC_SIZE];
        for (round = 0; round < 3 + 9 * 3; round++) {
            int const how = round < 3 ? 0 : 1 + (round - 3) / 3;   /* 0 : not announced */
            int const variant = round % 3;                         /* level 3, 1, 3 without checksum */
            unsigned long long total = (unsigned long long)200 << 20;
            size_t start = 0;
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, 2 + round % 5);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, variant == 1 ? 1 : 3);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, variant != 2);
            ZSTD_CCtx_announceGpuSeries(cctx, total, 9000000);
            ZSTD_CCtx_announceGpuFrame(cctx, (unsigned long long)150 << 20, 0);   /* so that the CPU start is over */
            for (i = 0; i < nbSizes; i++) {
                size_t const size = sizes[i];
                size_t const next = sizes[(i + 1) % nbSizes];
                size_t const nextStart = start + size;
                const char* in = text + start;
                static int ready;
                static size_t loaded;
                size_t pos = 0, cSize = 0;
                unsigned long long h = 0;
                if (how == 2 && i % 2) in = (const char*)memcpy(copy, in, size);   /* the next frame's input is elsewhere */
                ZSTD_CCtx_announceGpuFrame(cctx, size, 0);
                ZSTD_CCtx_setPledgedSrcSize(cctx, size);
                for (;;) {
                    size_t const n = size - pos < chunk ? size - pos : chunk;
                    int const last = pos + n == size;
                    ZSTD_inBuffer ib;
                    ZSTD_outBuffer o;
                    size_t r;
                    ib.src = in + pos; ib.size = n; ib.pos = 0;
                    o.dst = (char*)dst + cSize; o.size = cap - cSize; o.pos = 0;
                    if (last && how) {
                        ready = how != 5;      /* 5 : not in time */
                        loaded = next < chunk ? next : chunk;
                        ZSTD_CCtx_setGpuNextFrame(cctx, text + nextStart, chunk, &ready, &loaded, how == 3 && i % 2 ? next + 1 : next);
                        /* G68 : and the frame after it; 1 : without; 8 : a wrong one; 9 : its input is late */
                        if (how != 1) {
                            static int ready2;
                            static size_t loaded2;
                            size_t const next2 = sizes[(i + 2) % nbSizes] + (how == 8 && i % 2);
                            ready2 = how != 9;
                            loaded2 = next2 < chunk ? next2 : chunk;
                            ZSTD_CCtx_setGpuNextFrame(cctx, text + nextStart + next, chunk, &ready2, &loaded2, next2);
                        }
                    }
                    r = ZSTD_compressStream2(cctx, &o, &ib, last ? ZSTD_e_end : ZSTD_e_continue);
                    if (ZSTD_isError(r)) { fprintf(stderr, "next frame, how %d : %s\n", how, ZSTD_getErrorName(r)); cSize = r; break; }
                    cSize += o.pos;
                    pos += n;
                    if (last) break;
                }
                if (how == 4 && i % 3 == 1) ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
                if (how == 6 && i % 3 == 1) {   /* a frame of another kind in between */
                    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, i % 2 ? 2 : 7);
                    if (!decodes(copy, ZSTD_compress2(cctx, copy, cap, text + 77, 1500000), text + 77, 1500000, NULL, 0)) {
                        fprintf(stderr, "bad frame : next frame, one in between\n");
                        bad++;
                    }
                    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, variant == 1 ? 1 : 3);
                }
                if (how == 7 && i % 3 == 1) {   /* the next frame is abandoned, then compressed after all */
                    ZSTD_inBuffer ib;
                    ZSTD_outBuffer o;
                    size_t const n = next < chunk ? next : chunk;
                    ib.src = text + nextStart; ib.size = n / 2; ib.pos = 0;
                    o.dst = copy; o.size = cap; o.pos = 0;
                    ZSTD_CCtx_setPledgedSrcSize(cctx, next);
                    ZSTD_compressStream2(cctx, &o, &ib, ZSTD_e_continue);
                    ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
                }
                if (ZSTD_isError(cSize) || !decodes(dst, cSize, text + start, size, NULL, 0)) {
                    fprintf(stderr, "bad frame : next frame, how %d, variant %d, frame %u\n", how, variant, (unsigned)i);
                    bad++;
                } else {
                    size_t u;
                    for (u = 0; u < cSize; u++) h = (h ^ ((const unsigned char*)dst)[u]) * 1099511628211ULL;
                    if (how == 0) {
                        ref[variant][i] = cSize;
                        refHash[variant][i] = h;
                    } else if (cSize != ref[variant][i] || h != refHash[variant][i]) {
                        fprintf(stderr, "bad frame : next frame, how %d, variant %d, frame %u differs : %u bytes, not %u\n",
                                how, variant, (unsigned)i, (unsigned)cSize, (unsigned)ref[variant][i]);
                        bad++;
                    }
                }
                start = nextStart;
            }
        }
        ZSTD_CCtx_announceGpuSeries(cctx, 0, 0);
        ZSTD_freeCCtx(cctx);
        free(text);
        free(copy);
    }

    {   ZSTD_CCtx* const cctx = ZSTD_createCCtx();
        size_t const size = (size_t)3 << 20;
        int round;
        if (!cctx) exit(100);
        for (round = 0; round < 24; round++) {
            char* const next = (char*)malloc(size);
            static int ready;
            static size_t loaded;
            ZSTD_inBuffer ib;
            ZSTD_outBuffer o;
            size_t r;
            if (!next) exit(100);
            memcpy(next, src + 12345, size);
            ready = 1;
            loaded = size;
            ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, 2 + round % 3);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1 + round % 5);
            ZSTD_CCtx_setGpuNextInput(cctx, next, size, &ready, &loaded);
            ib.src = src; ib.size = size; ib.pos = 0;
            o.dst = dst; o.size = cap; o.pos = 0;
            r = ZSTD_compressStream2(cctx, &o, &ib, ZSTD_e_continue);
            if (!ZSTD_isError(r)) {
                ib.size = ib.pos = 0;
                r = ZSTD_compressStream2(cctx, &o, &ib, ZSTD_e_end);
            }
            memset(next, 0, size);
            free(next);
            if (ZSTD_isError(r) || !decodes(dst, o.pos, src, size, NULL, 0)) {
                fprintf(stderr, "bad frame : next input that never comes, round %d\n", round);
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
    }

    /* how : 0, 1 : complete frame; 2 : abandoned half-way; 3 : never started;
     * 4 : not the announced size; 5 : abandoned, and the context freed */
    {   static const int hows[] = { 0, 2, 1, 3, 0, 4, 1, 5, 0, 2, 4, 0 };
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        size_t const chunk = (size_t)4 << 20;
        unsigned borrowed = 0;
        const char* const server = getenv("ZSTD_GPU_SERVER");
        for (i = 0; server && i < sizeof(hows) / sizeof(hows[0]); i++) {
            void* bufs[2] = { NULL, NULL };
            int const how = hows[i];
            size_t const srcSize = how == 4 ? 9000001 : SRC_SIZE;
            size_t pos = 0, out = 0, r = 0;
            unsigned nb, k = 0;
            if (!cctx) exit(100);
            /* a match finder of an earlier frame would be used again : start without */
            ZSTD_freeCCtx(cctx);
            cctx = ZSTD_createCCtx();
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_gpuMatchFinder, 4);
            ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, (i & 1) ? 1 : 3);
            ZSTD_CCtx_announceGpuFrame(cctx, how == 4 ? 200000000 : srcSize, i & 1);
            nb = ZSTD_CCtx_borrowGpuInputBuffers(cctx, bufs, 2, chunk);
            borrowed += nb != 0;
            if (!nb) { bufs[0] = malloc(chunk); bufs[1] = malloc(chunk); }
            if (!bufs[0] || !bufs[1]) exit(100);
            while (how != 3) {
                size_t const size = srcSize - pos < chunk ? srcSize - pos : chunk;
                ZSTD_inBuffer in;
                ZSTD_outBuffer o;
                memcpy(bufs[k], src + pos, size);
                in.src = bufs[k]; in.size = size; in.pos = 0;
                o.dst = dst + out; o.size = cap - out; o.pos = 0;
                pos += size;
                r = ZSTD_compressStream2(cctx, &o, &in, pos == srcSize ? ZSTD_e_end : ZSTD_e_continue);
                out += o.pos;
                memset(bufs[k], 0x11, chunk);
                k = !k;
                if (ZSTD_isError(r) || pos == srcSize || ((how == 2 || how == 5) && pos > srcSize / 2)) break;
            }
            if (how == 2 || how == 5) ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
            ZSTD_CCtx_returnGpuInputBuffers(cctx);
            if (!nb) { free(bufs[0]); free(bufs[1]); }
            if (how == 2) {   /* and on with the same context, from elsewhere */
                out = ZSTD_compress2(cctx, dst, cap, src, SRC_SIZE);
                r = ZSTD_isError(out) ? out : 0;
            }
            if (how == 5) { ZSTD_freeCCtx(cctx); cctx = ZSTD_createCCtx(); }
            if (how == 3 || how == 5) continue;
            if (ZSTD_isError(r) || !decodes(dst, out, src, srcSize, NULL, 0)) {
                fprintf(stderr, "bad frame : borrowed input buffers, case %u\n", (unsigned)i);
                bad++;
            }
        }
        ZSTD_freeCCtx(cctx);
        if (server && mt) fprintf(stderr, "input buffers borrowed %u times\n", borrowed);
    }
    free(src);
    free(dst);
    return bad;
}
