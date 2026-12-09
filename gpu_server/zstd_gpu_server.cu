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
 * zstd_gpu_server - persistent GPU server daemon (G43).
 *
 * Brings the CUDA context up once and keeps it warm, serving requests over a
 * Unix domain socket, so CUDA-free clients can get GPU service without paying
 * the ~95 ms per-process context-init floor (G39).
 *
 * Phase 2a : the daemon hosts the REAL GPU match finder. It compiles
 * lib/compress/zstd_cuda_matchfinder.cu into the binary (the .cu is
 * self-contained : only the three host-profiling helpers are external, see
 * gpu_mf_stubs.c) and executes the same MF calls the in-process library
 * path would - ZSTD_createGpuMatchFinder / ZSTD_gpuChunk_begin /
 * ZSTD_gpuChunk_processBlock / ZSTD_compressBlock_gpu / resets / free - so
 * the sequences it returns are bit-identical to the local GPU path's. The
 * client streams input and receives sequences; it never touches CUDA.
 *
 * Protocol : gpu_server_proto.h (binary, framed; v2 replaces the Phase 1
 * line-based PING). Lifecycle : the daemon keeps the match finder for the
 * owning session ; MF_FREE or disconnect releases ownership, and (G43
 * phase 3, keep-alive - on by default, ZSRV_KEEPALIVE=0 to disable) the
 * match finder itself is retained, so the next session with identical
 * parameters reuses it after a full fresh-state reset instead of paying
 * the create/free device-allocation storms. The daemon exits on an
 * explicit SHUTDOWN. Single-threaded in this phase : one session at a time,
 * PING waits behind an active session (multi-client is Phase 3).
 *
 * Design and phasing : doc/gpu_poc_notes.md, section G43.
 * The socket path defaults to /tmp/zstd_gpu_server.sock and can be
 * overridden with the ZSTD_GPU_SERVER_SOCK environment variable.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>   /* G43 phase 3b : mmap the client's memfd chunk */
#include <sys/stat.h>   /* G43 phase 3b : fstat the received fd */
#include <cuda_runtime.h>

#include "gpu_server_proto.h"
#include "zstd_cuda_matchfinder.h"

/* Trivial kernel : proves the warm context can execute GPU work (Phase 1
 * self-test; kept - the daemon logs its result at startup). */
__global__ void zstd_gpu_server_warm_kernel(int* buf, int n, int value)
{
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = value;
}

/* Run the trivial kernel and return a value read back from the device, or -1. */
static long long gpu_server_run_warm_kernel(void)
{
    int const kN = 256;
    long long result = -1;
    int* d_buf = NULL;
    if (cudaMalloc((void**)&d_buf, (size_t)kN * sizeof(int)) == cudaSuccess) {
        zstd_gpu_server_warm_kernel<<<(kN + 255) / 256, 256>>>(d_buf, kN, 42);
        int h = 0;
        if (cudaMemcpy(&h, d_buf, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess)
            result = h;
        cudaFree(d_buf);
    }
    return result;
}

/* ====================================================================== */
/* Daemon-global match-finder state (G8 : one match finder per process)    */
/* ====================================================================== */

static ZSTD_GpuMatchFinder* g_mf = NULL;     /* NULL until the first session creates one */

/* G43 phase 3 : keep-alive. The match finder (and its device buffers) now
 * outlives its session : MF_FREE and disconnect release ownership but
 * retain it, and the next MF_CREATE with identical parameters reuses it
 * after ZSTD_gpuMatchFinder_reset (full fresh state) instead of paying the
 * ~23 ms cudaMalloc storm (create) and the ~11-21 ms cudaFree storm (free)
 * that the ZSRV_TIME measurements showed dominating a session's
 * server-side time. Different parameters mean different pipeline geometry :
 * free + recreate. ZSRV_KEEPALIVE=0 restores the phase-2b behaviour (free
 * on MF_FREE / disconnect). */
static ZSTD_GpuCompressionParameters g_mfParams;  /* params g_mf was created with */
static int g_mfOwned = 0;     /* 1 while an active session owns g_mf */
static int g_mfOwner = -1;    /* connection fd of the owning session */
static int g_keepalive = 1;

/* Input staging. The MF keeps chunkSrc pointing into g_chunkBuf between
 * CHUNK_BEGIN and the next CHUNK_BEGIN/reset/free, so the buffer outlives
 * the call that filled it (realloc only at the next CHUNK_BEGIN, and the
 * MF never reads chunkSrc outside a staging call). */
static unsigned char* g_chunkBuf = NULL;
static size_t         g_chunkCap = 0;
static unsigned char* g_blkBuf   = NULL;     /* MF_BLOCK (sync path) staging */
static size_t         g_blkCap   = 0;

/* G43 phase 3b : shared-memory chunk staging. The current chunk's bytes may
 * live in a mapping of a memfd the client passed over SCM_RIGHTS instead of
 * g_chunkBuf (the MF reads chunkSrc during per-block staging, so the mapping
 * must outlive the CHUNK_BEGIN call - the same contract g_chunkBuf has).
 * At most one mapping is live : a new CHUNK_BEGIN (either kind) replaces it,
 * MF_FREE and the session end release it. ZSRV_SHM=0 turns the feature off
 * (the daemon then advertises no caps and refuses the *_SHM tags). */
static void*  g_shmMap  = NULL;
static size_t g_shmLen  = 0;
static int    g_shmFd   = -1;
static int    g_shmSupported = 1;
static unsigned char g_emptyByte = 0;   /* valid non-NULL src for srcSize == 0 */

static void zsrv_shm_release(void)
{
    if (g_shmMap) { munmap(g_shmMap, g_shmLen); g_shmMap = NULL; g_shmLen = 0; }
    if (g_shmFd >= 0) { close(g_shmFd); g_shmFd = -1; }
}

/* Output staging : nbSeq (u64) + sequences, sent as one SEQS payload. */
static unsigned char* g_outBuf = NULL;
static size_t         g_outCap = 0;

/* Match-finder result staging : the largest sequence count a 128 KB block
 * can produce is ZSTD_GPU_BLOCKSIZE/4; ZSTD_GPU_MAX_SEQUENCES is the cap
 * the in-process wrapper itself passes (zc->seqStore.maxNbSeq is >= it). */
static ZSTD_GpuSequence* g_seqBuf = NULL;

static volatile int g_shutdown = 0;

/* ====================================================================== */
/* Framed I/O helpers                                                      */
/* ====================================================================== */

static int zsrv_write_full(int fd, const void* buf, size_t n)
{
    const char* p = (const char*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t const w = write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

/* Returns 0 on success, -1 on error or EOF (a message cut short by a
 * disconnect ends the session either way). */
static int zsrv_read_full(int fd, void* buf, size_t n)
{
    char* p = (char*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t const r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;   /* EOF */
        done += (size_t)r;
    }
    return 0;
}

/* G43 phase 3b : read one message header, capturing an fd the client attached
 * with SCM_RIGHTS (the *_SHM tags carry their chunk in a memfd). The kernel
 * delivers the fd with the first recvmsg that consumes bytes from the
 * sendmsg that carried it, so every iteration of this loop offers a control
 * buffer and the first fd seen wins. Messages without an fd simply leave
 * *outFd at -1. Returns 0 on success, -1 on EOF / error. */
static int zsrv_recv_header(int c, zsrv_msg_t* h, int* outFd)
{
    unsigned char buf[sizeof(zsrv_msg_t)];
    size_t done = 0;
    *outFd = -1;
    while (done < sizeof(buf)) {
        struct msghdr mh;
        struct cmsghdr* cm;
        char cbuf[CMSG_SPACE(sizeof(int))];
        struct iovec iov;
        memset(&mh, 0, sizeof(mh));
        memset(cbuf, 0, sizeof(cbuf));
        iov.iov_base = buf + done;
        iov.iov_len  = sizeof(buf) - done;
        mh.msg_iov = &iov;
        mh.msg_iovlen = 1;
        mh.msg_control = cbuf;
        mh.msg_controllen = sizeof(cbuf);
        ssize_t const r = recvmsg(c, &mh, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;   /* EOF */
        done += (size_t)r;
        for (cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm)) {
            if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
                cm->cmsg_len >= CMSG_LEN(sizeof(int)) && *outFd < 0) {
                int fd;
                memcpy(&fd, CMSG_DATA(cm), sizeof(fd));
                *outFd = fd;
            }
        }
    }
    memcpy(h, buf, sizeof(*h));
    return 0;
}

static int zsrv_send(int fd, uint32_t tag, const void* payload, uint64_t length)
{
    zsrv_msg_t h;
    h.magic = ZSRV_MAGIC;
    h.version = ZSRV_PROTO_VERSION;
    h.tag = tag;
    h.reserved = 0;
    h.length = length;
    if (zsrv_write_full(fd, &h, sizeof(h))) return -1;
    if (length > 0 && zsrv_write_full(fd, payload, (size_t)length)) return -1;
    return 0;
}

static int zsrv_send_ok(int fd)          { return zsrv_send(fd, ZSRV_TAG_OK, NULL, 0); }
static int zsrv_send_err(int fd, long long code)
{
    uint64_t u;
    memcpy(&u, &code, sizeof(u));
    return zsrv_send(fd, ZSRV_TAG_ERR, &u, sizeof(u));
}

/* Growable per-message input buffer (the daemon is single-threaded). */
static unsigned char* g_inBuf = NULL;
static size_t         g_inCap = 0;

static int zsrv_read_payload(int fd, uint64_t length, unsigned char** out)
{
    *out = NULL;
    if (length > ZSRV_MAX_PAYLOAD) return -1;
    if (length > g_inCap) {
        free(g_inBuf);
        g_inBuf = (unsigned char*)malloc((size_t)length);
        if (!g_inBuf) return -1;
        g_inCap = (size_t)length;
    }
    if (length > 0 && zsrv_read_full(fd, g_inBuf, (size_t)length)) return -1;
    *out = g_inBuf;
    return 0;
}

static int zsrv_ensure(unsigned char** buf, size_t* cap, size_t need)
{
    if (*cap >= need) return 0;
    free(*buf);
    *buf = (unsigned char*)malloc(need);
    if (!*buf) { *cap = 0; return -1; }
    *cap = need;
    return 0;
}

/* G43 phase 3b : the MF_CREATE OK reply carries the daemon's capability
 * bitmask (u64) so the client knows whether the *_SHM tags exist. An older
 * client reads exactly h.length payload bytes and ignores the content. */
static int zsrv_send_ok_caps(int fd, uint64_t caps)
{
    return zsrv_send(fd, ZSRV_TAG_OK, &caps, sizeof(caps));
}

/* Build and send a SEQS reply : u64 nbSeq + the records. */
static int zsrv_send_seqs(int fd, uint64_t nbSeq, const ZSTD_GpuSequence* seqs)
{
    size_t const need = sizeof(uint64_t) + (size_t)nbSeq * sizeof(ZSTD_GpuSequence);
    if (zsrv_ensure(&g_outBuf, &g_outCap, need)) return zsrv_send_err(fd, ZSRV_EINTERNAL);
    memcpy(g_outBuf, &nbSeq, sizeof(nbSeq));
    if (nbSeq > 0)
        memcpy(g_outBuf + sizeof(uint64_t), seqs, (size_t)nbSeq * sizeof(ZSTD_GpuSequence));
    return zsrv_send(fd, ZSRV_TAG_SEQS, g_outBuf, (uint64_t)need);
}

/* Forward a zstd size_t error (or a ZSRV_E* daemon code) as i64. */
static long long zsrv_err_code(size_t err)
{
    uint64_t u = (uint64_t)err;
    long long c;
    memcpy(&c, &u, sizeof(c));
    return c;
}

/* ====================================================================== */
/* Match-finder session                                                    */
/* ====================================================================== */

/* G43 phase 3 : optional per-message timing (ZSRV_TIME=1). The daemon is
 * the only place the server-side cost is visible : where a session's wall
 * time goes (MF_CREATE device allocation, chunk upload, the per-block
 * NEXT_BLOCK round-trips) is exactly what the phase-3 optimizations
 * target, so the numbers get measured, not guessed. NEXT_BLOCK fires once
 * per block, so it is aggregated instead of logged per message ; the
 * aggregate prints when the session closes. Times are ms since daemon
 * start (monotonic). */
static int    g_timeLog = 0;
static double g_tSess = 0, g_tPrev = 0;
static unsigned g_nbNext = 0;
static double g_msNext = 0, g_msNextMax = 0;

static double zsrv_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

#define ZSRV_T_MARK(name)   do { double const tN_ = zsrv_now_ms(); \
        fprintf(stderr, "zstd-gpu-server: [t] %7.2f ms (+%7.2f) %s\n", \
                tN_ - g_tSess, tN_ - g_tPrev, name); fflush(stderr); \
        g_tPrev = tN_; } while (0)

/* Returns 0 : keep accepting. Returns 1 : SHUTDOWN was requested. */
static int gpu_server_session(int c)
{
    g_tSess = g_tPrev = zsrv_now_ms();
    g_nbNext = 0; g_msNext = 0; g_msNextMax = 0;
    for (;;) {
        zsrv_msg_t h;
        unsigned char* payload = NULL;
        int recvFd = -1;   /* G43 phase 3b : SCM_RIGHTS fd, *_SHM tags only */
        if (zsrv_recv_header(c, &h, &recvFd)) return 0;   /* EOF / error */
        if (h.magic != ZSRV_MAGIC || h.version != ZSRV_PROTO_VERSION) {
            if (recvFd >= 0) close(recvFd);
            zsrv_send_err(c, ZSRV_EPROTOCOL);
            return 0;
        }
        if (zsrv_read_payload(c, h.length, &payload)) {
            if (recvFd >= 0) close(recvFd);
            zsrv_send_err(c, ZSRV_EINTERNAL);
            return 0;
        }
        /* Only the *_SHM tags carry an fd ; close any stray one so a
         * misbehaving client cannot leak daemon fds. */
        if (h.tag != ZSRV_TAG_MF_CHUNK_BEGIN_SHM && h.tag != ZSRV_TAG_MF_BLOCK_SHM) {
            if (recvFd >= 0) close(recvFd);
            recvFd = -1;
        }

        switch (h.tag) {

        case ZSRV_TAG_PING: {
            long long const result = gpu_server_run_warm_kernel();
            uint64_t u;
            memcpy(&u, &result, sizeof(u));
            if (zsrv_send(c, ZSRV_TAG_PONG, &u, sizeof(u))) return 0;
            break;
        }

        case ZSRV_TAG_SHUTDOWN: {
            zsrv_send(c, ZSRV_TAG_BYE, NULL, 0);
            g_shutdown = 1;
            return 1;
        }

        case ZSRV_TAG_MF_CREATE: {
            if (g_timeLog) ZSRV_T_MARK("recv MF_CREATE");
            if (h.length != 6 * sizeof(uint32_t) + sizeof(uint64_t)) {
                zsrv_send_err(c, ZSRV_EPROTOCOL);
                return 0;
            }
            {
                ZSTD_GpuCompressionParameters p;
                uint64_t srcHint;
                memcpy(&p, payload, sizeof(p));
                memcpy(&srcHint, payload + sizeof(p), sizeof(srcHint));
                if (g_mf != NULL && g_mfOwned && g_mfOwner != c) {
                    /* G8 : another active session owns the match finder. */
                    fprintf(stderr, "zstd-gpu-server: MF_CREATE refused : match finder already owned\n");
                    zsrv_send_err(c, ZSRV_EBUSY);
                    break;
                }
                int reused = 0;
                if (g_mf != NULL && !g_mfOwned) {
                    /* G43 phase 3 : keep-alive reuse. The match finder
                     * survived its last session ; identical parameters ->
                     * full fresh-state reset and reuse (the reset restores
                     * everything ZSTD_createGpuMatchFinder leaves zeroed,
                     * so the sequences are those of a fresh match finder).
                     * Different parameters -> the pipeline geometry differs
                     * : free and recreate. */
                    if (g_keepalive && memcmp(&p, &g_mfParams, sizeof(p)) == 0) {
                        size_t const rerr = ZSTD_gpuMatchFinder_reset(g_mf);
                        if (rerr) {
                            fprintf(stderr, "zstd-gpu-server: keep-alive reset failed : %zdu - recreating\n", rerr);
                            ZSTD_freeGpuMatchFinder(g_mf);
                            g_mf = NULL;
                        } else {
                            reused = 1;
                        }
                    }
                    if (!reused && g_mf != NULL) {
                        fprintf(stderr,
                                "zstd-gpu-server: parameters changed (hashLog %u->%u, minMatch %u->%u, strategy %u->%u, windowLog %u->%u) : recreating match finder\n",
                                g_mfParams.hashLog, p.hashLog,
                                g_mfParams.minMatch, p.minMatch,
                                g_mfParams.strategy, p.strategy,
                                g_mfParams.windowLog, p.windowLog);
                        ZSTD_freeGpuMatchFinder(g_mf);
                        g_mf = NULL;
                    }
                }
                if (!reused) {
                    ZSTD_GpuMatchFinder* mf = NULL;
                    size_t const err = ZSTD_createGpuMatchFinder(&mf, &p, (size_t)srcHint);
                    if (err) {
                        fprintf(stderr, "zstd-gpu-server: MF_CREATE failed : %zdu\n", err);
                        zsrv_send_err(c, zsrv_err_code(err));
                        break;
                    }
                    g_mf = mf;
                    g_mfParams = p;
                    fprintf(stderr, "zstd-gpu-server: match finder created "
                            "(hashLog %u, minMatch %u, strategy %u, windowLog %u)\n",
                            p.hashLog, p.minMatch, p.strategy, p.windowLog);
                } else {
                    fprintf(stderr, "zstd-gpu-server: match finder reused (keep-alive)\n");
                }
                g_mfOwned = 1;
                g_mfOwner = c;
                if (g_timeLog) ZSRV_T_MARK(reused ? "MF_CREATE done (reuse)" : "MF_CREATE done");
                /* G43 phase 3b : advertise capabilities (SHM chunk payloads).
                 * An older client reads the 8 bytes and ignores them. */
                zsrv_send_ok_caps(c, g_shmSupported ? ZSRV_CAP_SHM : 0);
            }
            break;
        }

        case ZSRV_TAG_MF_CHUNK_BEGIN: {
            if (!g_mf || !g_mfOwned) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length < sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); return 0; }
            {
                uint64_t srcSize;
                memcpy(&srcSize, payload, sizeof(srcSize));
                if (srcSize > ZSRV_MAX_PAYLOAD || h.length != sizeof(srcSize) + srcSize) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return 0;
                }
                if (zsrv_ensure(&g_chunkBuf, &g_chunkCap, (size_t)srcSize ? (size_t)srcSize : 1)) {
                    zsrv_send_err(c, ZSRV_EINTERNAL);
                    break;
                }
                if (srcSize > 0)
                    memcpy(g_chunkBuf, payload + sizeof(srcSize), (size_t)srcSize);
                {
                    size_t const err = ZSTD_gpuChunk_begin(g_mf, g_chunkBuf, (size_t)srcSize);
                    if (g_timeLog) ZSRV_T_MARK("MF_CHUNK_BEGIN done");
                    if (err) zsrv_send_err(c, zsrv_err_code(err));
                    else {
                        /* G43 phase 3b : chunkSrc is g_chunkBuf now ; any shm
                         * mapping from a previous CHUNK_BEGIN is unreferenced. */
                        zsrv_shm_release();
                        zsrv_send_ok(c);
                    }
                }
            }
            break;
        }

        /* G43 phase 3b : the shared-memory variants. Payload = u64 srcSize ;
         * the chunk / block bytes ride in the memfd passed over SCM_RIGHTS
         * with the message header. The daemon maps it read-only and hands
         * that pointer to the match finder. */
        case ZSRV_TAG_MF_CHUNK_BEGIN_SHM: {
            if (!g_shmSupported) { zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); break; }
            if (!g_mf || !g_mfOwned) { zsrv_send_err(c, ZSRV_ENOSESSION); close(recvFd); break; }
            if (h.length != sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return 0; }
            if (recvFd < 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); break; }   /* no fd attached */
            {
                uint64_t srcSize;
                memcpy(&srcSize, payload, sizeof(srcSize));
                if (srcSize > ZSRV_MAX_PAYLOAD) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return 0;
                }
                {
                    struct stat st;
                    if (fstat(recvFd, &st) != 0 || (uint64_t)st.st_size < srcSize) {
                        fprintf(stderr, "zstd-gpu-server: CHUNK_BEGIN_SHM memfd too small\n");
                        zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); break;
                    }
                }
                void* map = NULL;
                if (srcSize > 0) {
                    map = mmap(NULL, (size_t)srcSize, PROT_READ, MAP_PRIVATE, recvFd, 0);
                    if (map == MAP_FAILED) {
                        fprintf(stderr, "zstd-gpu-server: CHUNK_BEGIN_SHM mmap failed : %s\n", strerror(errno));
                        zsrv_send_err(c, ZSRV_EINTERNAL); close(recvFd); break;
                    }
                }
                void* const src = map ? map : (void*)&g_emptyByte;
                size_t const err = ZSTD_gpuChunk_begin(g_mf, src, (size_t)srcSize);
                if (g_timeLog) ZSRV_T_MARK("MF_CHUNK_BEGIN_SHM done");
                if (err) {
                    if (map) munmap(map, (size_t)srcSize);
                    close(recvFd);
                    zsrv_send_err(c, zsrv_err_code(err));
                    break;
                }
                /* Success : chunkSrc is the new mapping ; release the previous
                 * one (its chunk is fully consumed - the library only starts a
                 * new chunk after the previous one's last block was served). */
                zsrv_shm_release();
                g_shmMap = map;
                g_shmLen = (size_t)srcSize;
                g_shmFd = recvFd;
                recvFd = -1;   /* consumed */
                zsrv_send_ok(c);
            }
            break;
        }

        case ZSRV_TAG_MF_BLOCK_SHM: {
            if (!g_shmSupported) { zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); break; }
            if (!g_mf || !g_mfOwned) { zsrv_send_err(c, ZSRV_ENOSESSION); close(recvFd); break; }
            if (h.length != sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return 0; }
            if (recvFd < 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); break; }
            {
                uint64_t srcSize;
                memcpy(&srcSize, payload, sizeof(srcSize));
                if (srcSize > ZSRV_MAX_PAYLOAD) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return 0;
                }
                {
                    struct stat st;
                    if (fstat(recvFd, &st) != 0 || (uint64_t)st.st_size < srcSize) {
                        zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); break;
                    }
                }
                void* map = NULL;
                if (srcSize > 0) {
                    map = mmap(NULL, (size_t)srcSize, PROT_READ, MAP_PRIVATE, recvFd, 0);
                    if (map == MAP_FAILED) {
                        zsrv_send_err(c, ZSRV_EINTERNAL); close(recvFd); break;
                    }
                }
                void* const src = map ? map : (void*)&g_emptyByte;
                if (!g_seqBuf) {
                    g_seqBuf = (ZSTD_GpuSequence*)malloc(
                        ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
                    if (!g_seqBuf) {
                        if (map) munmap(map, (size_t)srcSize);
                        zsrv_send_err(c, ZSRV_EINTERNAL); close(recvFd); break;
                    }
                }
                {
                    /* Synchronous single-block path : the call completes (and
                     * the staging memcpy out of the mapping finishes) before it
                     * returns, so the mapping is released right after. */
                    unsigned rep[ZSTD_REP_NUM] = {0, 0, 0};
                    size_t const nb = ZSTD_compressBlock_gpu(
                        g_mf, (ZSTD_Sequence*)g_seqBuf, ZSTD_GPU_MAX_SEQUENCES,
                        src, (size_t)srcSize, rep, rep);
                    if (map) munmap(map, (size_t)srcSize);
                    close(recvFd);
                    recvFd = -1;
                    if (ZSTD_isError(nb)) zsrv_send_err(c, zsrv_err_code(nb));
                    else                  zsrv_send_seqs(c, (uint64_t)nb, g_seqBuf);
                }
            }
            break;
        }

        case ZSRV_TAG_MF_BLOCK: {
            if (!g_mf || !g_mfOwned) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length < sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); return 0; }
            {
                uint64_t srcSize;
                memcpy(&srcSize, payload, sizeof(srcSize));
                if (srcSize > ZSRV_MAX_PAYLOAD || h.length != sizeof(srcSize) + srcSize) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return 0;
                }
                if (zsrv_ensure(&g_blkBuf, &g_blkCap, (size_t)srcSize ? (size_t)srcSize : 1)) {
                    zsrv_send_err(c, ZSRV_EINTERNAL);
                    break;
                }
                if (srcSize > 0)
                    memcpy(g_blkBuf, payload + sizeof(srcSize), (size_t)srcSize);
                if (!g_seqBuf) {
                    g_seqBuf = (ZSTD_GpuSequence*)malloc(
                        ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
                    if (!g_seqBuf) { zsrv_send_err(c, ZSRV_EINTERNAL); break; }
                }
                {
                    /* The synchronous single-block path, the same call the
                     * wrapper makes (rep arrays unused : the GPU path never
                     * emits repcodes). The dst type-pun is the library's
                     * own : ZSTD_compressBlock_gpu casts back to
                     * ZSTD_GpuSequence* before writing. */
                    unsigned rep[ZSTD_REP_NUM] = {0, 0, 0};
                    size_t const nb = ZSTD_compressBlock_gpu(
                        g_mf, (ZSTD_Sequence*)g_seqBuf, ZSTD_GPU_MAX_SEQUENCES,
                        g_blkBuf, (size_t)srcSize, rep, rep);
                    if (ZSTD_isError(nb)) zsrv_send_err(c, zsrv_err_code(nb));
                    else                  zsrv_send_seqs(c, (uint64_t)nb, g_seqBuf);
                }
            }
            break;
        }

        case ZSRV_TAG_MF_NEXT_BLOCK: {
            if (!g_mf || !g_mfOwned) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length != 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); return 0; }
            if (!g_seqBuf) {
                g_seqBuf = (ZSTD_GpuSequence*)malloc(
                    ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
                if (!g_seqBuf) { zsrv_send_err(c, ZSRV_EINTERNAL); break; }
            }
            {
                double const tB = g_timeLog ? zsrv_now_ms() : 0;
                size_t const nb = ZSTD_gpuChunk_processBlock(
                    g_mf, g_seqBuf, ZSTD_GPU_MAX_SEQUENCES);
                if (g_timeLog) {
                    double const d_ = zsrv_now_ms() - tB;
                    g_nbNext++; g_msNext += d_;
                    if (d_ > g_msNextMax) g_msNextMax = d_;
                }
                if (ZSTD_isError(nb)) zsrv_send_err(c, zsrv_err_code(nb));
                else                  zsrv_send_seqs(c, (uint64_t)nb, g_seqBuf);
            }
            break;
        }

        case ZSRV_TAG_MF_RESET: {
            if (!g_mf || !g_mfOwned) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length != 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); return 0; }
            {
                /* G43 phase 2b : the library's per-frame reset is
                 * ZSTD_resetGpuMatchFinder ; call exactly that so the
                 * daemon's match-finder state evolves identically to the
                 * in-process path's (bit-identical frames across frames).
                 * ZSTD_gpuMatchFinder_reset clears more chunk-pipeline
                 * state than the library's reset does - mirroring the
                 * library, quirks included, is the parity contract. */
                size_t const err = ZSTD_resetGpuMatchFinder(g_mf);
                if (err) zsrv_send_err(c, zsrv_err_code(err));
                else     zsrv_send_ok(c);
            }
            break;
        }

        case ZSRV_TAG_MF_FREE: {
            if (!g_mf || !g_mfOwned || g_mfOwner != c) {
                zsrv_send_err(c, ZSRV_ENOSESSION);
                break;
            }
            if (h.length != 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); return 0; }
            /* G43 phase 3 : release ownership. With keep-alive (default)
             * the match finder survives for the next session ; with
             * ZSRV_KEEPALIVE=0 it is freed here (phase-2b behaviour). */
            g_mfOwned = 0;
            g_mfOwner = -1;
            /* G43 phase 3b : the session is done with its chunk ; drop the
             * mapping (the retained match finder's chunkSrc is cleared by the
             * next session's fresh-state reset before any read). */
            zsrv_shm_release();
            if (!g_keepalive) {
                ZSTD_freeGpuMatchFinder(g_mf);
                g_mf = NULL;
                fprintf(stderr, "zstd-gpu-server: match finder released\n");
            } else {
                fprintf(stderr, "zstd-gpu-server: match finder released (retained for reuse)\n");
            }
            if (g_timeLog) ZSRV_T_MARK("MF_FREE done");
            zsrv_send_ok(c);
            break;
        }

        default:
            zsrv_send_err(c, ZSRV_EPROTOCOL);
            return 0;
        }
    }
}

/* Report a fatal signal and exit, so a crash is never silent. Written with
 * async-signal-safe calls only. */
static void gpu_server_on_fatal(int sig)
{
    char buf[64];
    int n = 0;
    const char pre[] = "zstd-gpu-server: fatal signal ";
    write(2, pre, sizeof(pre) - 1);
    /* decode sig as decimal */
    buf[n++] = '0' + (sig % 10);
    if (sig >= 10) buf[n++] = '0' + ((sig / 10) % 10);
    if (sig >= 100) buf[n++] = '0' + (sig / 100);
    write(2, buf, (size_t)n);
    write(2, "\n", 1);
    _exit(128 + sig);
}

int main(void)
{
    /* A client that disconnects mid-session must not be able to kill the
     * daemon via SIGPIPE on a subsequent write. */
    signal(SIGPIPE, SIG_IGN);
    signal(SIGSEGV, gpu_server_on_fatal);
    signal(SIGBUS,  gpu_server_on_fatal);
    signal(SIGABRT, gpu_server_on_fatal);
    signal(SIGFPE,  gpu_server_on_fatal);

    char const* sock_path = getenv("ZSTD_GPU_SERVER_SOCK");
    if (sock_path == NULL || *sock_path == '\0')
        sock_path = ZSRV_SOCK_DEFAULT;

    {
        char const* const t = getenv("ZSRV_TIME");
        g_timeLog = (t != NULL && t[0] == '1') ? 1 : 0;
    }
    {
        /* G43 phase 3 : keep-alive is on by default ; ZSRV_KEEPALIVE=0 frees
         * the match finder on MF_FREE / disconnect (phase-2b behaviour). */
        char const* const k = getenv("ZSRV_KEEPALIVE");
        g_keepalive = (k != NULL && k[0] == '0') ? 0 : 1;
    }
    {
        /* G43 phase 3b : shared-memory chunk payloads are on by default ;
         * ZSRV_SHM=0 turns them off (no caps advertised, *_SHM tags refused). */
        char const* const s = getenv("ZSRV_SHM");
        g_shmSupported = (s != NULL && s[0] == '0') ? 0 : 1;
    }

    /* Bring the context up once. This is the cost every client avoids. */
    cudaError_t err = cudaFree(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "zstd-gpu-server: cudaFree(0) failed: %s\n",
                cudaGetErrorString(err));
        return 1;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);

    /* Warm the kernel module so the first client PING is not penalized. */
    long long const warm = gpu_server_run_warm_kernel();

    fprintf(stderr,
            "zstd-gpu-server: warm CUDA context on %s (device %d, warm kernel "
            "result %lld), listening on %s\n", prop.name, dev, warm, sock_path);
    fflush(stderr);

    unlink(sock_path);
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("zstd-gpu-server: socket"); return 1; }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("zstd-gpu-server: bind");
        close(srv);
        return 1;
    }
    if (listen(srv, 16) < 0) {
        perror("zstd-gpu-server: listen");
        close(srv);
        unlink(sock_path);
        return 1;
    }

    while (!g_shutdown) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR) continue;
            if (g_shutdown) break;
            perror("zstd-gpu-server: accept");
            break;
        }
        fprintf(stderr, "zstd-gpu-server: session open\n"); fflush(stderr);
        int const done = gpu_server_session(c);
        close(c);
        if (g_timeLog) {
            /* the aggregate the per-message marks cannot show : NEXT_BLOCK
             * fires once per block (64 per 8 MB chunk at 128 KB blocks) */
            fprintf(stderr,
                    "zstd-gpu-server: [t] session total %7.2f ms : NEXT_BLOCK "
                    "x%u = %7.2f ms (max %6.2f)\n",
                    zsrv_now_ms() - g_tSess, g_nbNext, g_msNext, g_msNextMax);
            fflush(stderr);
        }
        /* G43 phase 3 : a session that ends without MF_FREE (client crash,
         * kill, protocol error) releases ownership here. The match finder
         * itself is retained for the next session unless ZSRV_KEEPALIVE=0.
         * This also fixes the phase-2b orphan : a dead client used to leave
         * g_mf set forever, so every later MF_CREATE got EBUSY and the
         * daemon degraded to a permanent CPU fallback. */
        if (g_mfOwned && g_mfOwner == c) {
            g_mfOwned = 0;
            g_mfOwner = -1;
            /* G43 phase 3b : the dead session's chunk mapping is unreferenced
             * once ownership is released ; drop it (the retained match finder's
             * chunkSrc is cleared by the next session's fresh-state reset). */
            zsrv_shm_release();
            if (!g_keepalive) {
                ZSTD_freeGpuMatchFinder(g_mf);
                g_mf = NULL;
                fprintf(stderr, "zstd-gpu-server: orphaned match finder released\n");
            } else {
                fprintf(stderr, "zstd-gpu-server: session ended without MF_FREE : match finder retained for reuse\n");
            }
            fflush(stderr);
        }
        fprintf(stderr, "zstd-gpu-server: session closed (done=%d)\n", done); fflush(stderr);
        if (done) break;
    }

    /* A match finder still owned at shutdown (the client died without
     * MF_FREE) is released here. */
    if (g_mf) {
        ZSTD_freeGpuMatchFinder(g_mf);
        g_mf = NULL;
    }
    zsrv_shm_release();
    free(g_chunkBuf);
    free(g_blkBuf);
    free(g_outBuf);
    free(g_inBuf);
    free(g_seqBuf);
    close(srv);
    unlink(sock_path);
    fprintf(stderr, "zstd-gpu-server: shut down\n");
    return 0;
}
