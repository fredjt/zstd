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
 * disconnect.
 *
 * G43 phase 3c : the daemon is threaded - one session thread per
 * connection (up to ZSRV_MAX_SESSIONS = 64) - so PING and SHUTDOWN no
 * longer wait behind an active match-finder session. G8 still allows ONE
 * match finder, so an MF_CREATE that arrives while another session owns it
 * QUEUES : the daemon holds the request until the owner releases (MF_FREE,
 * disconnect/orphan) and then answers it, exactly like the single-threaded
 * daemon served the requests back-to-back. The wait is bounded by
 * ZSRV_MF_WAITSEC (daemon-side, seconds, default 0 = wait as long as the
 * owner holds it); on timeout the client gets ZSRV_EBUSY, which the
 * library maps to its CPU fallback. SHUTDOWN sweeps every live connection
 * and exits; active sessions are cut and their clients fall back.
 *
 * Sequence records are ZSTD_GpuSequence { u32 position; u32 offset;
 * u32 matchLength; } - 12 bytes, POD, byte-identical on both sides.
 */

#ifndef ZSTD_GPU_SERVER_PROTO_H
#define ZSTD_GPU_SERVER_PROTO_H

#include <stdint.h>

#define ZSRV_SOCK_DEFAULT   "/tmp/zstd_gpu_server.sock"
#define ZSRV_READY          'R'           /* G64 : first byte of <socket>.lock, once the server is ready */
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
#define ZSRV_TAG_MF_CREATE     10u /* c->d : 6*u32 params + u64 srcSizeHint -> OK | ERR
                                     * (may queue while another session owns the
                                     *  match finder - G43 phase 3c; ERR/EBUSY only
                                     *  after ZSRV_MF_WAITSEC elapses) */
#define ZSRV_TAG_MF_CHUNK_BEGIN 11u /* c->d : u64 srcSize + srcSize bytes   -> OK | ERR */
#define ZSRV_TAG_MF_BLOCK      12u /* c->d : u64 srcSize + srcSize bytes    -> SEQS | ERR
                                     * (the synchronous single-block path,
                                     *  ZSTD_compressBlock_gpu) */
#define ZSRV_TAG_MF_NEXT_BLOCK 13u /* c->d : len 0 (chunk pipeline)         -> SEQS | ERR */
#define ZSRV_TAG_MF_RESET      14u /* c->d : len 0                          -> OK | ERR */
#define ZSRV_TAG_MF_FREE       15u /* c->d : len 0                          -> OK | ERR */

/* ---- shared-memory chunk payload (G43 phase 3b) ----
 * Same shape as the inline tags above, but the chunk / block bytes are NOT
 * in the message payload : the client puts them in a memfd and passes the fd
 * over SCM_RIGHTS in the same sendmsg that carries the 8-byte u64 srcSize
 * payload. The daemon maps the memfd read-only and uses that pointer as the
 * match finder's src, so an 8 MB chunk crosses the socket as 32 bytes instead
 * of 8 MB (the 20.8 ms CHUNK_BEGIN of the phase-3a measurement was almost all
 * socket transfer + the daemon-side copy). The fd travels with the first
 * recvmsg that consumes the sendmsg's bytes ; the daemon therefore reads the
 * message header with recvmsg (control buffer) and the 8-byte payload with a
 * plain read. Lifetime : the daemon keeps the mapping until the next
 * CHUNK_BEGIN (either kind), MF_FREE, or session end - the match finder reads
 * the chunk during per-block staging (ZSTD_gpuBatch_addBlock), so it must
 * outlive the CHUNK_BEGIN call, exactly like the inline g_chunkBuf. */
#define ZSRV_TAG_MF_CHUNK_BEGIN_SHM 16u /* c->d : u64 srcSize + SCM_RIGHTS memfd -> OK | ERR */
#define ZSRV_TAG_MF_BLOCK_SHM       17u /* c->d : u64 srcSize + SCM_RIGHTS memfd -> SEQS | ERR
                                     * G43 phase 3d : the payload may also be
                                     * u64 srcSize + u64 offset (16 bytes) when
                                     * the daemon advertised ZSRV_CAP_SHM_OFF -
                                     * the bytes then sit at [offset,
                                     * offset+srcSize) of the memfd. An 8-byte
                                     * payload means offset 0. */

/* ---- capabilities (G43 phase 3b) ----
 * The daemon advertises what it supports in the MF_CREATE OK reply : a u64
 * bitmask when the OK payload length is 8, or an empty OK (caps = 0) for an
 * older daemon that does not know the concept. A client only uses a feature
 * the daemon advertised, so a new client against an old daemon degrades to the
 * inline path instead of failing, and an old client ignores the extra OK bytes
 * (it reads exactly h.length of them). */
#define ZSRV_CAP_DICT (1ull << 2) /* G45 : daemon supports ZSRV_TAG_MF_DICT /
                                   * ZSRV_TAG_MF_DICT_REUSE (on-device dict
                                   * residency). A client with a dict against a
                                   * daemon without it leaves the remote frames
                                   * dict-unaware (today's behaviour) and warns
                                   * once. */
#define ZSRV_CAP_SHM (1ull << 0)  /* daemon accepts ZSRV_TAG_MF_*_SHM (memfd over SCM_RIGHTS) */
#define ZSRV_CAP_SHM_OFF (1ull << 1) /* G43 phase 3d : the *_SHM payload may carry a
                                      * u64 offset (16-byte payload) ; the daemon maps
                                      * the memfd and uses map+offset as src. Without
                                      * this cap a client must only send offset-0
                                      * payloads (8 bytes) or copy into a fresh memfd. */

/* Client-side default : the SHM path carries payloads at or above this size ;
 * below it the inline socket path is cheaper (the memfd syscalls and first-touch
 * page faults do not pay for themselves on a few KB). Overridable with the
 * ZSRV_SHM_MIN environment variable ; ZSRV_SHM=0 disables the SHM path entirely
 * (an A/B control against the inline path). */
#define ZSRV_SHM_MIN_DEFAULT ((uint64_t)256 << 10)

/* ---- borrowed fds (G43 phase 3d) ----
 * Phase 3b's client copied every chunk into a FRESH memfd (one 8 MB memcpy
 * per chunk). When the source buffer is a registered feed-ring buffer
 * (ZSTD_gpuRing_alloc in the library ; the CLI's G42 prefetch ring allocates
 * its slots memfd-backed), the transport can instead pass the ring's OWN fd
 * over SCM_RIGHTS : the chunk crosses to the daemon with no copy at all.
 * Wire-identical to phase 3b - the daemon cannot tell a borrowed fd from a
 * fresh one ; only the client's close() discipline differs (a borrowed fd
 * stays open : the ring owns it until the ring stops, and the daemon's
 * SCM_RIGHTS reference is independent). Safety : the daemon may still hold
 * the mapping of an already-consumed chunk while the reader refills that
 * ring slot, but it never READS consumed bytes again - the ring protocol
 * authorizes a slot's refill only after the chunk that last used it has
 * been fully served (all its blocks staged), one _next() before the slot
 * can be picked up again. ZSRV_BORROW=0 on the client forces the phase-3b
 * copy path (A/B control). */

/* ---- results ---- */
#define ZSRV_TAG_MF_DICT       23u /* c->d : u64 dictSize + dictSize bytes -> OK | ERR
                                    * G45 : load dict content into the hosted MF and
                                    * cache it (process lifetime) for the
                                    * sessions that follow */
#define ZSRV_TAG_MF_DICT_REUSE 24u /* c->d : u64 dictSize + u64 fpLo + u64 fpHi -> OK | ERR
                                    * G45 : re-inject the cached dict without a
                                    * transfer ; ZSRV_ENODICT on any mismatch
                                    * (expected flow - the client then falls
                                    * back to a full MF_DICT send) */
/* ---- shared pipeline (G62; G63 : input buffers) ----
 * The client runs the batch pipeline itself, with the library's code for a local GPU,
 * in the match finder's own page-locked buffers, which the daemon shares with it. Only
 * two things cross : "submit this batch" on the socket, without a reply, and the number
 * of finished batches in shared memory (a futex).
 * G63 : the memory also has input buffers, for the client to read files into. The GPU
 * gets its batches straight from there. */
#define ZSRV_TAG_MF_ATTACH     25u /* c->d : len 0 -> OK (zsrv_attach_t + SCM_RIGHTS memfd) | ERR */
#define ZSRV_TAG_MF_SUBMIT     26u /* c->d : u32 slot + u32 offset + n * u32 block size ; the bytes are at
                                    * this offset of the memory. No reply : see zsrv_shared_t */
#define ZSRV_TAG_MF_RESET_PIPE 27u /* c->d : len 0. MF_RESET without a reply.
                                    * u32 1 : the next batches start a frame, those before go on */
#define ZSRV_CAP_PIPE (1ull << 6)   /* 1 << 3 : G62's, without input buffers; 1 << 4 : G63's, without literals;
                                     * 1 << 5 : G65's, which must finish a frame before the next */
#define ZSRV_SUBMIT_LITERALS 0x100u /* G65 : with the slot : collect the literals too */

typedef struct {
    uint64_t size;           /* of the memory */
    uint32_t batchBlocks;    /* the geometry : must be the client's own */
    uint32_t depth;
    uint32_t nbSeqBufs;
    uint32_t maxSeqs;
    uint32_t nbInputBufs;
    uint32_t inputBufSize;
} zsrv_attach_t;

/* The last page of the shared memory. */
typedef struct {
    uint32_t finished;       /* number of batches of this session whose results are there; futex */
    uint32_t failed;         /* and one of them has failed */
} zsrv_shared_t;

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
#define ZSRV_ENODICT      (-5)  /* G45 : MF_DICT_REUSE miss (no cache, size or
                                 * fingerprint mismatch) - the client falls
                                 * back to a full MF_DICT send */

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
