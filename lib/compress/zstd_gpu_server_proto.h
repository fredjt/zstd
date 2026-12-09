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
 * zstd_gpu_server_proto.h - wire protocol of the G43 persistent GPU server.
 *
 * Shared by the daemon (zstd_gpu_server.cu) and its clients
 * (gpu_server_probe.cu, gpu_mf_probe.c, and - since Phase 2b - the zstd
 * library itself via lib/compress/zstd_gpu_mf_remote.c, which routes the
 * GPU match finder through the daemon when ZSTD_GPU_SERVER is set). The
 * header lives with the library because the library is a client too ;
 * gpu_server/gpu_server_proto.h forwards to it so the daemon and the
 * tools keep their original include. The socket is host-local, so all
 * integers are native-endian. Every message is the fixed-size header
 * followed by `length` payload bytes:
 *
 *   zsrv_msg_t { u32 magic; u32 version; u32 tag; u32 reserved; u64 length; }
 *
 * The daemon serves one session per connection : it reads messages until
 * the client disconnects, a session-ending error, or SHUTDOWN (which stops
 * the daemon). Match-finder state lives in the daemon (G8 : one match
 * finder per process); a session owns it from MF_CREATE until MF_FREE or
 * disconnect. The daemon is single-threaded in this phase : a PING sent
 * while another client holds a long session waits for it (multi-client
 * concurrency is Phase 3).
 *
 * Sequence records are ZSTD_GpuSequence { u32 position; u32 offset;
 * u32 matchLength; } - 12 bytes, POD, byte-identical on both sides.
 */

#ifndef ZSTD_GPU_SERVER_PROTO_H
#define ZSTD_GPU_SERVER_PROTO_H

#include <stdint.h>

#define ZSRV_SOCK_DEFAULT   "/tmp/zstd_gpu_server.sock"
#define ZSRV_MAGIC          0x55525653u   /* "SVRU" */
#define ZSRV_PROTO_VERSION  2u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t tag;
    uint32_t reserved;
    uint64_t length;
} zsrv_msg_t;

/* ---- control ---- */
#define ZSRV_TAG_PING        1u  /* c->d : len 0                 -> PONG(i64 kernel result) */
#define ZSRV_TAG_SHUTDOWN    2u  /* c->d : len 0                 -> BYE, then the daemon exits */
#define ZSRV_TAG_PONG        3u  /* d->c : len 8 : i64 result        */
#define ZSRV_TAG_BYE         4u  /* d->c : len 0                       */

/* ---- match-finder session (Phase 2a) ----
 * The daemon hosts the real ZSTD_GpuMatchFinder and executes the same
 * calls the in-process library path would, so the sequences it returns
 * are bit-identical to the local GPU path's. */
#define ZSRV_TAG_MF_CREATE     10u /* c->d : 6*u32 params + u64 srcSizeHint -> OK | ERR */
#define ZSRV_TAG_MF_CHUNK_BEGIN 11u /* c->d : u64 srcSize + srcSize bytes   -> OK | ERR */
#define ZSRV_TAG_MF_BLOCK      12u /* c->d : u64 srcSize + srcSize bytes    -> SEQS | ERR
                                     * (the synchronous single-block path,
                                     *  ZSTD_compressBlock_gpu) */
#define ZSRV_TAG_MF_NEXT_BLOCK 13u /* c->d : len 0 (chunk pipeline)         -> SEQS | ERR */
#define ZSRV_TAG_MF_RESET      14u /* c->d : len 0                          -> OK | ERR */
#define ZSRV_TAG_MF_FREE       15u /* c->d : len 0                          -> OK | ERR */

/* ---- results ---- */
#define ZSRV_TAG_OK           20u /* d->c : len 0                          */
#define ZSRV_TAG_ERR          21u /* d->c : i64 code (zstd error bit pattern, or a ZSRV_E* below) */
#define ZSRV_TAG_SEQS         22u /* d->c : u64 nbSeq + nbSeq * 12 B records */

/* Daemon-local error codes. zstd error codes are size_t values carrying
 * the error prefix (huge, negative as i64); daemon codes are small
 * negatives, so the two ranges cannot collide. */
#define ZSRV_EBUSY        (-1)  /* another session already owns the match finder */
#define ZSRV_EPROTOCOL    (-2)  /* bad magic / version / unknown tag */
#define ZSRV_ENOSESSION   (-3)  /* match-finder operation before MF_CREATE */
#define ZSRV_EINTERNAL    (-4)  /* allocation or transfer failure in the daemon */

/* Hard cap on one CHUNK_BEGIN / BLOCK payload (the CLI feeds 8 MB; the cap
 * only guards the daemon against a bogus length). */
#define ZSRV_MAX_PAYLOAD ((uint64_t)1 << 30)

/* srcSize hint passed to ZSTD_createGpuMatchFinder. The in-process library
 * path passes ZSTD_BLOCKSIZE_MAX (zstd_cuda_matchfinder_wrapper.c); both
 * sides of a comparison run must pass the same value. */
#define ZSRV_MF_SRC_SIZE_HINT ((uint64_t)131072)

/* Default match-finder parameters shared by gpu_mf_local and gpu_mf_probe
 * (a ZSTD_fast-style configuration the GPU chunk pipeline accepts). The
 * library derives its own from the CCtx; these only need to be identical
 * on both sides of a comparison run. */
#define ZSRV_DEF_HASHLOG   17u
#define ZSRV_DEF_CHAINLOG   0u
#define ZSRV_DEF_SEARCHLOG  0u
#define ZSRV_DEF_MINMATCH   3u
#define ZSRV_DEF_STRATEGY   1u   /* ZSTD_fast */
#define ZSRV_DEF_WINDOWLOG  20u  /* 1 MB == the ZSTD_GPU_WINDOW_MAX cap */

/* ---- sequence dump format (gpu_mf_local writes, gpu_mf_probe compares).
 * Streamed per processed block, so memory stays O(one block) :
 *   u64 magic (ZSRV_DUMP_MAGIC), u64 version (ZSRV_DUMP_VERSION), then per
 *   block : u64 nbSeq followed by nbSeq * 12-byte sequence records. */
#define ZSRV_DUMP_MAGIC   0x504D5544u   /* "DUMP" */
#define ZSRV_DUMP_VERSION 1u

#endif /* ZSTD_GPU_SERVER_PROTO_H */
