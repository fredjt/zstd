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
 * the create/free device-allocation storms.
 *
 * G43 phase 3c : multi-client. The daemon is threaded - one detached
 * session thread per accepted connection, up to ZSRV_MAX_SESSIONS - so a
 * PING or a SHUTDOWN no longer waits behind an active session and a
 * client that dies mid-protocol cannot stall the daemon. G8 still allows
 * ONE match finder in the process, so an MF_CREATE that arrives while
 * another session owns the match finder QUEUES : the waiting session's
 * thread blocks until the owner releases (MF_FREE, disconnect/orphan) and
 * then proceeds with the keep-alive reuse path, exactly like the
 * single-threaded daemon served it back-to-back. The wait is bounded by
 * ZSRV_MF_WAITSEC (seconds, default 0 = wait as long as the owner holds
 * it); on timeout the client gets ZSRV_EBUSY and falls back as before.
 * A waiter whose client disconnected leaves quietly. Host-side concurrency
 * is I/O only : the match-finder calls themselves stay single-threaded
 * (one owner, exclusive), so the GPU pipeline sees exactly the call
 * sequence it saw in the single-threaded daemon - bit-identity is
 * unaffected. SHUTDOWN sweeps every live connection (shutdown(2) wakes
 * their blocked reads), drains the session threads, then exits; active
 * sessions are cut, and their clients fall back - an explicit shutdown is
 * explicit.
 *
 * Design and phasing : doc/gpu_poc_notes.md, section G43.
 * The socket path defaults to /tmp/zstd_gpu_server.sock and can be
 * overridden with the ZSTD_GPU_SERVER_SOCK environment variable.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <poll.h>     /* G43 phase 3c : is a queued MF_CREATE's client still there ? */
#include <pthread.h>  /* G43 phase 3c : one session thread per connection */
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>   /* G43 phase 3b : mmap the client's memfd chunk */
#include <sys/stat.h>   /* G43 phase 3b : fstat the received fd */
#include <sys/file.h>   /* flock */
#include <sys/syscall.h>
#include <linux/futex.h>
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
/* Daemon-global state                                                     */
/* ====================================================================== */

/* ---- the one match finder (G8 : one per process) ----
 * Every field below is only read or written while g_mfLock is held. The
 * match finder survives its owning session (keep-alive, phase 3) ; MF_FREE
 * and the disconnect/orphan path release ownership and broadcast
 * g_mfCond, which is what wakes the MF_CREATE waiters (phase 3c). */
static ZSTD_GpuMatchFinder* g_mf = NULL;     /* NULL until the first session creates one */

/* G43 phase 3 : keep-alive. The match finder (and its device buffers) now
 * outlives its session : MF_FREE and disconnect release ownership but
 * retain it, and the next MF_CREATE with identical parameters reuses it
 * after ZSTD_gpuMatchFinder_reset (full fresh state) instead of paying
 * the ~23 ms cudaMalloc storm (create) and the ~11-21 ms cudaFree storm
 * (free) that the ZSRV_TIME measurements showed dominating a session's
 * server-side time. Different parameters mean different pipeline geometry :
 * free + recreate. ZSRV_KEEPALIVE=0 restores the phase-2b behaviour (free
 * on MF_FREE / disconnect). */
static ZSTD_GpuCompressionParameters g_mfParams;  /* params g_mf was created with */
static int g_mfOwned = 0;     /* 1 while an active session owns g_mf */
static int g_mfOwner = -1;    /* session id of the owning session, -1 when free */

/* G45 : on-device dictionary residency (daemon side). The cache holds the
 * tail of the last dict content accepted via MF_DICT, for the daemon's
 * lifetime : MF_CREATE's reuse-reset and MF_RESET deliberately do NOT
 * clear it (that is the residency - the next session re-injects from here
 * via ZSRV_TAG_MF_DICT_REUSE instead of paying the transfer again). The
 * fingerprint (first/last 8 bytes of the cached tail) guards REUSE against
 * a same-size different-content collision across clients; the client only
 * ever asks for REUSE after proving its own tail matches its cache by
 * memcmp, so an ENODICT here is an expected flow, not an error. */
static pthread_mutex_t g_dictLock = PTHREAD_MUTEX_INITIALIZER;
static void*    g_dictCacheBuf  = NULL;
static size_t   g_dictCacheSize = 0;
static uint64_t g_dictFpLo = 0;
static uint64_t g_dictFpHi = 0;
static int g_keepalive = 1;
static pthread_mutex_t g_mfLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_mfCond;               /* CLOCK_MONOTONIC, init in main */

/* G43 phase 3c : how long an MF_CREATE queues for a busy match finder, in
 * seconds. 0 (default) = wait as long as the owner holds it - the old
 * single-threaded daemon blocked the same way, except that now the rest of
 * the daemon stays responsive. > 0 bounds the wait ; on timeout the client
 * gets ZSRV_EBUSY (the library maps that to its CPU fallback). */
static double g_mfWaitSec = 0;

/* G43 phase 3e : idle-free. The keep-alive match finder (phase 3) holds
 * its device buffers for the daemon's lifetime ; on a shared machine that
 * VRAM should not stay taken while no client is around. ZSRV_IDLE_SEC
 * (default 300, 0 = never) frees the retained - unowned - match finder
 * after that many seconds without ANY client activity (a new connection,
 * or a request on any session). The next MF_CREATE pays one create
 * (~23 ms, exactly what a fresh daemon pays). The watcher thread polls at
 * 500 ms and stops within one poll of g_shutdown. */
static double g_idleSec = 300.0;
static double g_lastActivityMs = 0;   /* zsrv_now_ms() at the last activity ; written under g_mfLock */
static pthread_t g_idleThread;
static int g_idleThreadRunning = 0;

/* G43 phase 3b : shared-memory chunk payloads. ZSRV_SHM=0 turns the
 * feature off (the daemon then advertises no caps and refuses the *_SHM
 * tags). The per-session mapping lives in zsrv_session_t. */
static int    g_shmSupported = 1;
static unsigned char g_emptyByte = 0;   /* valid non-NULL src for srcSize == 0 */

/* Output staging helper state is per-session now (zsrv_session_t). */

static volatile int g_shutdown = 0;   /* set under g_mfLock by the SHUTDOWN handler */
static int g_srvFd = -1;              /* listener, swept on SHUTDOWN to wake accept */
/* G64 : started by a client (--auto). It leaves when it has been idle for g_idleSec. */
static int g_auto = 0;
static int g_autoLeft = 0;            /* the socket may be another server's already */
static int g_lockFd = -1;
static char const* g_sockPath = NULL;
static int g_timeLog = 0;             /* ZSRV_TIME=1 : per-message marks */

/* ====================================================================== */
/* Session registry (G43 phase 3c)                                          */
/* ====================================================================== */

/* Fixed-size registry of live sessions : the SHUTDOWN sweep needs every
 * live fd to wake it, and the drain after the sweep needs to know when the
 * last session thread is out. A thread clears its slot on the way out ;
 * slots are only reused once free, and a session's fd stays open for the
 * whole session, so nothing races. */
#define ZSRV_MAX_SESSIONS 64
typedef struct {
    int inUse;
    int fd;
    int id;
} zsrv_slot_t;
static zsrv_slot_t      g_sess[ZSRV_MAX_SESSIONS];
static pthread_mutex_t  g_sessLock = PTHREAD_MUTEX_INITIALIZER;
static int              g_nextSessId = 0;

#define ZSRV_PIPE_BLOCK 131072u
#define ZSRV_PIPE_QUEUE 16   /* the client has 3 batches at most in flight */

/* Per-session state. Everything the old single-threaded daemon kept in
 * globals lived here instead : the message scratch buffers (inBuf/outBuf),
 * the match-finder result staging (seqBuf), the chunk staging the MF reads
 * chunkSrc from (chunkBuf inline, shmMap/shmFd via SCM_RIGHTS), and the
 * ZSRV_TIME accumulators. Only the session that owns the match finder uses
 * chunkBuf/blkBuf/shmMap, and ownership is exclusive, so these need no
 * lock ; the MF slot itself is guarded by g_mfLock. */
typedef struct zsrv_session_s {
    int  id;        /* unique, monotonic ; log prefix and MF ownership token */
    int  slot;      /* index in g_sess */
    int  fd;
    /* message scratch */
    unsigned char* inBuf;
    size_t         inCap;
    unsigned char* outBuf;
    size_t         outCap;
    /* match-finder result staging : the largest sequence count a 128 KB
     * block can produce is ZSTD_GPU_BLOCKSIZE/4; ZSTD_GPU_MAX_SEQUENCES is
     * the cap the in-process wrapper itself passes. */
    ZSTD_GpuSequence* seqBuf;
    /* chunk staging (inline path), used only while this session owns the MF */
    unsigned char* chunkBuf;
    size_t         chunkCap;
    unsigned char* blkBuf;      /* MF_BLOCK (sync path) staging */
    size_t         blkCap;
    /* G43 phase 3b : shm chunk staging (mapping of the client's memfd).
     * At most one mapping is live : a new CHUNK_BEGIN (either kind)
     * replaces it, MF_FREE and the session end release it. */
    void*  shmMap;
    size_t shmLen;
    int    shmFd;
    /* G62 : the shared pipeline. This thread submits the batches, `finisher` waits for
     * them in the same order, and tells the client. */
    int       attached;
    pthread_t finisher;
    pthread_mutex_t pipeLock;
    pthread_cond_t  pipeCond;
    struct { unsigned slot, seqBuf; int failed; } queue[ZSRV_PIPE_QUEUE];
    uint32_t  nbSubmitted;     /* protected by pipeLock, like the next two */
    uint32_t  nbFinished;
    int       stopFinisher;
    zsrv_shared_t* shared;
    /* ZSRV_TIME accumulators (phase 3 prep) */
    double   tSess, tPrev;
    unsigned nbNext;
    double   msNext, msNextMax;
} zsrv_session_t;

static void zsrv_sess_shm_release(zsrv_session_t* S)
{
    if (S->shmMap) { munmap(S->shmMap, S->shmLen); S->shmMap = NULL; S->shmLen = 0; }
    if (S->shmFd >= 0) { close(S->shmFd); S->shmFd = -1; }
}

/* G43 phase 3d : map [offset, offset+srcSize) of a received memfd read-only.
 * The mapping length is rounded up to a page and may extend past the file's
 * end (the kernel zero-fills the tail page ; nothing beyond offset+srcSize
 * is ever read - the caller has fstat-validated the range). Returns NULL
 * when srcSize == 0 (the caller uses the empty-byte stand-in), MAP_FAILED on
 * error. *outMapLen receives the length for the matching munmap. With a
 * borrowed feed-ring fd (3d) the mapping is over the client's OWN pages :
 * the client may refill the memfd afterwards, but only after the daemon has
 * staged every block that reads it (the ring protocol guarantees that). */
static void* zsrv_shm_map(int fd, uint64_t offset, uint64_t srcSize, size_t* outMapLen)
{
    size_t const page = (size_t)sysconf(_SC_PAGESIZE);
    size_t len;
    void* map;
    *outMapLen = 0;
    if (srcSize == 0) return NULL;
    len = (size_t)(((offset + srcSize) + page - 1) / page * page);
    map = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return MAP_FAILED;
    *outMapLen = len;
    return map;
}

/* G43 phase 3d : parse a *_SHM payload - u64 srcSize, plus u64 offset when
 * the message carries 16 bytes (a client only sends those against a daemon
 * that advertised ZSRV_CAP_SHM_OFF). @return : 0 on success, else the error
 * code to send (framing error - the session loop treats it like a bad
 * length : ERR then disconnect, as before 3d). */
static int zsrv_shm_parse_payload(const unsigned char* payload, uint64_t hLength,
                                  uint64_t* outSrcSize, uint64_t* outOffset)
{
    if (hLength == sizeof(uint64_t)) {
        memcpy(outSrcSize, payload, sizeof(uint64_t));
        *outOffset = 0;
        return 0;
    }
    if (hLength == 2 * sizeof(uint64_t)) {
        memcpy(outSrcSize, payload, sizeof(uint64_t));
        memcpy(outOffset, payload + sizeof(uint64_t), sizeof(uint64_t));
        return 0;
    }
    return ZSRV_EPROTOCOL;
}

static void zsrv_sess_free(zsrv_session_t* S)
{
    zsrv_sess_shm_release(S);
    free(S->inBuf);
    free(S->outBuf);
    free(S->seqBuf);
    free(S->chunkBuf);
    free(S->blkBuf);
}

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

/* Growable per-session message input buffer. */
static int zsrv_read_payload(zsrv_session_t* S, uint64_t length, unsigned char** out)
{
    *out = NULL;
    if (length > ZSRV_MAX_PAYLOAD) return -1;
    if (length > S->inCap) {
        free(S->inBuf);
        S->inBuf = (unsigned char*)malloc((size_t)length);
        if (!S->inBuf) return -1;
        S->inCap = (size_t)length;
    }
    if (length > 0 && zsrv_read_full(S->fd, S->inBuf, (size_t)length)) return -1;
    *out = S->inBuf;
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
static int zsrv_send_seqs(zsrv_session_t* S, uint64_t nbSeq, const ZSTD_GpuSequence* seqs)
{
    size_t const need = sizeof(uint64_t) + (size_t)nbSeq * sizeof(ZSTD_GpuSequence);
    if (zsrv_ensure(&S->outBuf, &S->outCap, need)) return zsrv_send_err(S->fd, ZSRV_EINTERNAL);
    memcpy(S->outBuf, &nbSeq, sizeof(nbSeq));
    if (nbSeq > 0)
        memcpy(S->outBuf + sizeof(uint64_t), seqs, (size_t)nbSeq * sizeof(ZSTD_GpuSequence));
    return zsrv_send(S->fd, ZSRV_TAG_SEQS, S->outBuf, (uint64_t)need);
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
 * start (monotonic). Per-session accumulators since phase 3c (threads). */
static double zsrv_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

#define ZSRV_T_MARK(S_, name_)   do { double const tN_ = zsrv_now_ms(); \
        fprintf(stderr, "zstd-gpu-server: [s%d] [t] %7.2f ms (+%7.2f) %s\n", \
                (S_)->id, tN_ - (S_)->tSess, tN_ - (S_)->tPrev, name_); \
        fflush(stderr); \
        (S_)->tPrev = tN_; } while (0)

/* G43 phase 3c : 1 when this session may use the match finder (owns it),
 * 0 otherwise. The ownership fields only change under g_mfLock, and only
 * the owning session releases them, so once this check passes the ownership
 * cannot change under the caller : no other thread can take it (it is
 * taken), and this thread does not release it mid-operation. */
static int zsrv_mf_mine(zsrv_session_t* S)
{
    int ok;
    pthread_mutex_lock(&g_mfLock);
    ok = (g_mf != NULL && g_mfOwned && g_mfOwner == S->id);
    pthread_mutex_unlock(&g_mfLock);
    return ok;
}

/* ---- G62 : the shared pipeline ---- */

static void* zsrv_finisher(void* arg)
{
    zsrv_session_t* const S = (zsrv_session_t*)arg;
    for (;;) {
        unsigned slot, seqBuf;
        int failed;
        pthread_mutex_lock(&S->pipeLock);
        while (S->nbFinished == S->nbSubmitted && !S->stopFinisher) pthread_cond_wait(&S->pipeCond, &S->pipeLock);
        if (S->nbFinished == S->nbSubmitted) { pthread_mutex_unlock(&S->pipeLock); return NULL; }
        slot = S->queue[S->nbFinished % ZSRV_PIPE_QUEUE].slot;
        seqBuf = S->queue[S->nbFinished % ZSRV_PIPE_QUEUE].seqBuf;
        failed = S->queue[S->nbFinished % ZSRV_PIPE_QUEUE].failed;
        pthread_mutex_unlock(&S->pipeLock);
        if (!failed) {
            size_t const err = ZSTD_gpuBatch_finish(g_mf, slot, seqBuf);
            if (err) {
                fprintf(stderr, "zstd-gpu-server: [s%d] batch failed : %zdu\n", S->id, err);
                failed = 1;
            }
        }
        if (failed) __atomic_store_n(&S->shared->failed, 1u, __ATOMIC_RELEASE);
        pthread_mutex_lock(&S->pipeLock);
        S->nbFinished++;
        __atomic_store_n(&S->shared->finished, S->nbFinished, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&S->pipeCond);
        pthread_mutex_unlock(&S->pipeLock);
        syscall(SYS_futex, &S->shared->finished, FUTEX_WAKE, 1, NULL, NULL, 0);
    }
}

/* The session owns g_mf. @return : 0, or an error to send. */
static int zsrv_pipe_attach(zsrv_session_t* S)
{
    if (S->attached) return ZSRV_EPROTOCOL;
    if (g_mf->h_blockFd < 0) return ZSRV_EINTERNAL;   /* no shared memory */
    S->shared = (zsrv_shared_t*)(void*)((char*)g_mf->h_block + g_mf->h_blockSize - ZSTD_GPU_HOST_PAGE);
    S->shared->finished = 0;
    S->shared->failed = 0;
    S->nbSubmitted = S->nbFinished = 0;
    S->stopFinisher = 0;
    pthread_mutex_init(&S->pipeLock, NULL);
    pthread_cond_init(&S->pipeCond, NULL);
    if (pthread_create(&S->finisher, NULL, zsrv_finisher, S) != 0) {
        pthread_mutex_destroy(&S->pipeLock);
        pthread_cond_destroy(&S->pipeCond);
        return ZSRV_EINTERNAL;
    }
    S->attached = 1;
    return 0;
}

/* Finish what has been submitted. Before the match finder is given up, in any way. */
static void zsrv_pipe_detach(zsrv_session_t* S)
{
    if (!S->attached) return;
    pthread_mutex_lock(&S->pipeLock);
    S->stopFinisher = 1;
    pthread_cond_broadcast(&S->pipeCond);
    pthread_mutex_unlock(&S->pipeLock);
    pthread_join(S->finisher, NULL);
    pthread_mutex_destroy(&S->pipeLock);
    pthread_cond_destroy(&S->pipeCond);
    S->attached = 0;
}

/* Payload : u32 slot + u32 offset + the blocks' sizes. @return : 0, or an error : a malformed request. */
static int zsrv_pipe_submit(zsrv_session_t* S, const unsigned char* payload, uint64_t length)
{
    uint32_t msg[2 + ZSTD_GPU_MAX_BATCH];
    unsigned count, u;
    size_t err, off = 0;
    if (!S->attached || length % sizeof(uint32_t) || length < 3 * sizeof(uint32_t) || length > sizeof(msg)) return ZSRV_EPROTOCOL;
    memcpy(msg, payload, (size_t)length);
    count = (unsigned)(length / sizeof(uint32_t)) - 2;
    g_mf->litMode = (msg[0] & ZSRV_SUBMIT_LITERALS) != 0;
    msg[0] &= ~ZSRV_SUBMIT_LITERALS;
    if (msg[0] != g_mf->batchBuf || count > g_mf->B) return ZSRV_EPROTOCOL;
    for (u = 0; u < count; u++) if (msg[2 + u] > ZSRV_PIPE_BLOCK) return ZSRV_EPROTOCOL;
    if (msg[1] > g_mf->h_blockSize - (size_t)count * ZSRV_PIPE_BLOCK) return ZSRV_EPROTOCOL;
    pthread_mutex_lock(&S->pipeLock);
    while (S->nbSubmitted - S->nbFinished >= ZSTD_GPU_DEPTH) pthread_cond_wait(&S->pipeCond, &S->pipeLock);
    pthread_mutex_unlock(&S->pipeLock);
    for (u = 0; u < count; u++) {
        g_mf->batchSize[u] = msg[2 + u];
        g_mf->batchStagingOffset[u] = (unsigned)off;
        off += msg[2 + u];
    }
    g_mf->batchStagingOffset[count] = (unsigned)off;
    g_mf->batchCount = count;
    g_mf->batchDirect = (const unsigned char*)g_mf->h_block + msg[1];
    err = ZSTD_gpuBatch_submit(g_mf);
    if (err) fprintf(stderr, "zstd-gpu-server: [s%d] submit failed : %zdu\n", S->id, err);
    pthread_mutex_lock(&S->pipeLock);
    S->queue[S->nbSubmitted % ZSRV_PIPE_QUEUE].slot = msg[0];
    S->queue[S->nbSubmitted % ZSRV_PIPE_QUEUE].seqBuf = S->nbSubmitted % g_mf->nbSeqBufs;
    S->queue[S->nbSubmitted % ZSRV_PIPE_QUEUE].failed = err != 0;
    S->nbSubmitted++;
    pthread_cond_broadcast(&S->pipeCond);
    pthread_mutex_unlock(&S->pipeLock);
    return 0;
}

static int zsrv_send_attach(int c)
{
    struct { zsrv_msg_t h; zsrv_attach_t at; } m;
    struct msghdr mh;
    struct cmsghdr* cm;
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec iov;
    memset(&m, 0, sizeof(m));
    m.h.magic = ZSRV_MAGIC;
    m.h.version = ZSRV_PROTO_VERSION;
    m.h.tag = ZSRV_TAG_OK;
    m.h.length = sizeof(m.at);
    m.at.size = g_mf->h_blockSize;
    m.at.batchBlocks = g_mf->B;
    m.at.depth = ZSTD_GPU_DEPTH;
    m.at.nbSeqBufs = g_mf->nbSeqBufs;
    m.at.maxSeqs = ZSRV_PIPE_BLOCK / 4;
    m.at.nbInputBufs = ZSTD_GPU_SHARED_INBUFS;
    m.at.inputBufSize = (uint32_t)ZSTD_GPU_SHARED_INBUFSIZE;
    memset(&mh, 0, sizeof(mh));
    memset(cbuf, 0, sizeof(cbuf));
    iov.iov_base = &m;
    iov.iov_len = sizeof(m.h) + sizeof(m.at);
    mh.msg_iov = &iov;
    mh.msg_iovlen = 1;
    mh.msg_control = cbuf;
    mh.msg_controllen = sizeof(cbuf);
    cm = CMSG_FIRSTHDR(&mh);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &g_mf->h_blockFd, sizeof(int));
    return sendmsg(c, &mh, MSG_NOSIGNAL) == (ssize_t)iov.iov_len ? 0 : -1;
}

/* Release the match finder ownership on the session's way out (the orphan
 * path : the client died, a protocol error ended the session, or SHUTDOWN
 * cut it). With keep-alive (default) the match finder survives for the
 * next session ; with ZSRV_KEEPALIVE=0 it is freed here. The session's own
 * chunk mapping must already be gone (chunkSrc is only read while owned) ;
 * the caller releases it before this runs, so a woken waiter can never see
 * the MF as free while its chunkSrc still points into an unmapped buffer. */
static void zsrv_mf_release_orphan(zsrv_session_t* S)
{
    pthread_mutex_lock(&g_mfLock);
    if (g_mfOwned && g_mfOwner == S->id) {
        g_mfOwned = 0;
        g_mfOwner = -1;
        pthread_cond_broadcast(&g_mfCond);   /* a queued MF_CREATE can proceed */
        if (!g_keepalive) {
            ZSTD_freeGpuMatchFinder(g_mf);
            g_mf = NULL;
            fprintf(stderr, "zstd-gpu-server: [s%d] orphaned match finder released\n", S->id);
        } else {
            fprintf(stderr, "zstd-gpu-server: [s%d] session ended without MF_FREE : "
                    "match finder retained for reuse\n", S->id);
        }
        fflush(stderr);
    }
    pthread_mutex_unlock(&g_mfLock);
}

/* G43 phase 3e : stamp the idle clock. Called on every accepted connection
 * and every request received on any session ; the lock is uncontended in
 * practice (the MF paths hold it only briefly) and keeps the stamp a
 * single coherent write against the watcher's reads. */
static void zsrv_touch(void)
{
    pthread_mutex_lock(&g_mfLock);
    g_lastActivityMs = zsrv_now_ms();
    pthread_mutex_unlock(&g_mfLock);
}

/* G43 phase 3e : the idle-free watcher. Frees the retained (unowned)
 * match finder once g_idleSec have passed without activity. While a
 * session owns the MF there is nothing to do ; a session negotiating
 * MF_CREATE always touched the clock with its request first, and even a
 * freed-under-it MF is safe : MF_CREATE treats g_mf == NULL as "create
 * fresh", which is exactly the state a new daemon starts in. */
static void* zsrv_idle_thread(void* arg)
{
    (void)arg;
    while (!g_shutdown) {
        struct timespec ts;
        ts.tv_sec = 0; ts.tv_nsec = 500 * 1000 * 1000L;
        nanosleep(&ts, NULL);
        if (g_idleSec <= 0) continue;
        if (g_auto) {
            int j, active = 0;
            pthread_mutex_lock(&g_sessLock);
            for (j = 0; j < ZSRV_MAX_SESSIONS; j++) active += g_sess[j].inUse;
            pthread_mutex_unlock(&g_sessLock);
            pthread_mutex_lock(&g_mfLock);
            if (!active && !g_mfOwned && zsrv_now_ms() - g_lastActivityMs >= g_idleSec * 1000.0) {
                /* From here on a client finds no server, and may start another one. One
                 * that has just connected gets no answer, and does without. */
                unlink(g_sockPath);
                g_autoLeft = 1;
                if (g_lockFd >= 0) { close(g_lockFd); g_lockFd = -1; }
                g_shutdown = 1;
                pthread_cond_broadcast(&g_mfCond);
                pthread_mutex_unlock(&g_mfLock);
                fprintf(stderr, "zstd-gpu-server: idle, leaving\n");
                shutdown(g_srvFd, SHUT_RDWR);
                return NULL;
            }
            pthread_mutex_unlock(&g_mfLock);
        }
        pthread_mutex_lock(&g_mfLock);
        if (g_mf != NULL && !g_mfOwned && g_lastActivityMs > 0) {
            double const idle = (zsrv_now_ms() - g_lastActivityMs) / 1000.0;
            if (idle >= g_idleSec) {
                ZSTD_freeGpuMatchFinder(g_mf);
                ZSTD_gpuMf_freeKeptHostBlock();
                g_mf = NULL;
                fprintf(stderr, "zstd-gpu-server: idle %.0f s without activity : "
                        "match finder released, VRAM freed (next session pays one create)\n",
                        idle);
                fflush(stderr);
                pthread_cond_broadcast(&g_mfCond);
            }
        }
        pthread_mutex_unlock(&g_mfLock);
    }
    return NULL;
}

/* G43 phase 3c : sleep on g_mfCond for up to ms milliseconds. The caller
 * holds g_mfLock (cond_timedwait releases it while sleeping). The cond is
 * CLOCK_MONOTONIC (set up in main), so the deadline cannot jump with the
 * wall clock. */
static void zsrv_mf_sleep_ms(long ms)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_nsec += ms * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec  += ts.tv_nsec / 1000000000L;
        ts.tv_nsec %= 1000000000L;
    }
    pthread_cond_timedwait(&g_mfCond, &g_mfLock, &ts);
}

/* G43 phase 3c : the session queue. G8 keeps ONE match finder in the
 * daemon, so an MF_CREATE that arrives while another session owns it waits
 * for the release instead of failing : the waiting client's request simply
 * takes longer (the library's MF_CREATE is a blocking request/response, so
 * its caller waits exactly like it did behind the single-threaded daemon's
 * head-of-line block - except now the rest of the daemon stays responsive
 * and this session can be told apart in the logs). While waiting, the
 * client is polled for a hangup every slice (a waiter whose client died
 * leaves quietly), and the wait ends in ZSRV_EBUSY after ZSRV_MF_WAITSEC
 * when that is set. g_mfLock is held on entry and held (or re-taken) on
 * every exit path ; the caller continues under the lock.
 * Returns : 0 = the MF is free, proceed with create/reuse (lock held).
 *           1 = timed out (EBUSY to send, lock NOT held).
 *           2 = shutdown or the client is gone (lock NOT held, end session
 *               quietly - no reply : the connection is torn down). */
static int zsrv_mf_queue_wait(zsrv_session_t* S)
{
    double const tWait = zsrv_now_ms();
    double const deadline = (g_mfWaitSec > 0) ? (tWait + g_mfWaitSec * 1e3) : 0;
    for (;;) {
        /* predicate : still owned by someone else, and not shutting down */
        if (!g_mfOwned || g_shutdown) return 0;
        zsrv_mf_sleep_ms(200);
        if (g_shutdown) {
            fprintf(stderr, "zstd-gpu-server: [s%d] MF_CREATE wait ended : "
                    "daemon shutting down\n", S->id);
            fflush(stderr);
            return 2;
        }
        if (!g_mfOwned) return 0;
        struct pollfd pfd;
        pfd.fd = S->fd;
        pfd.events = POLLHUP | POLLERR | POLLNVAL;
        pfd.revents = 0;
        if (poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLNVAL))) {
            fprintf(stderr, "zstd-gpu-server: [s%d] MF_CREATE wait ended : client "
                    "hung up (revents 0x%x)\n", S->id, pfd.revents);
            fflush(stderr);
            return 2;   /* the waiter's client is gone : leave quietly */
        }
        if (deadline && zsrv_now_ms() >= deadline) return 1;
    }
}

/* Runs one session to its end (EOF, protocol error, SHUTDOWN, or the
 * daemon being shut down around it). Everything this function touches is
 * per-session except the MF slot (g_mfLock) and the registry. */
static void zsrv_session_run(zsrv_session_t* S)
{
    const int c = S->fd;
    S->tSess = S->tPrev = zsrv_now_ms();
    S->nbNext = 0; S->msNext = 0; S->msNextMax = 0;
    for (;;) {
        zsrv_msg_t h;
        unsigned char* payload = NULL;
        int recvFd = -1;   /* G43 phase 3b : SCM_RIGHTS fd, *_SHM tags only */
        if (zsrv_recv_header(c, &h, &recvFd)) {
            fprintf(stderr, "zstd-gpu-server: [s%d] session_run : recv failed on fd %d "
                    "(errno %d = %s)\n", S->id, c, errno, strerror(errno));
            fflush(stderr);
            break;   /* EOF / error */
        }
        /* G43 phase 3e : any request from any session resets the idle clock. */
        zsrv_touch();
        if (h.magic != ZSRV_MAGIC || h.version != ZSRV_PROTO_VERSION) {
            if (recvFd >= 0) close(recvFd);
            zsrv_send_err(c, ZSRV_EPROTOCOL);
            break;
        }
        if (zsrv_read_payload(S, h.length, &payload)) {
            if (recvFd >= 0) close(recvFd);
            zsrv_send_err(c, ZSRV_EINTERNAL);
            break;
        }
        /* Only the *_SHM tags carry an fd ; close any stray one so a
         * misbehaving client cannot leak daemon fds. */
        if (h.tag != ZSRV_TAG_MF_CHUNK_BEGIN_SHM && h.tag != ZSRV_TAG_MF_BLOCK_SHM) {
            if (recvFd >= 0) close(recvFd);
            recvFd = -1;
        }

        switch (h.tag) {

        case ZSRV_TAG_PING: {
            /* Served from any session thread : a PING no longer waits
             * behind an active match-finder session (phase 3c). The warm
             * kernel uses its own allocation and the default stream ; the
             * CUDA runtime is thread-safe, and the MF owner's work runs on
             * its own NonBlocking streams. */
            long long const result = gpu_server_run_warm_kernel();
            uint64_t u;
            memcpy(&u, &result, sizeof(u));
            if (zsrv_send(c, ZSRV_TAG_PONG, &u, sizeof(u))) return;   /* client gone */
            break;
        }

        case ZSRV_TAG_SHUTDOWN: {
            zsrv_send(c, ZSRV_TAG_BYE, NULL, 0);
            /* Set the flag under g_mfLock and broadcast : every MF_CREATE
             * waiter re-checks g_shutdown under the lock, so none can miss
             * it. Then sweep : shutdown(2) on every live connection wakes
             * their blocked reads/writes (they end quietly), and on the
             * listener so accept() returns. Active sessions are CUT - an
             * explicit shutdown is explicit ; their clients see a transport
             * error and fall back. */
            pthread_mutex_lock(&g_mfLock);
            g_shutdown = 1;
            pthread_cond_broadcast(&g_mfCond);
            pthread_mutex_unlock(&g_mfLock);
            {
                int j;
                pthread_mutex_lock(&g_sessLock);
                for (j = 0; j < ZSRV_MAX_SESSIONS; j++)
                    if (g_sess[j].inUse) shutdown(g_sess[j].fd, SHUT_RDWR);
                pthread_mutex_unlock(&g_sessLock);
                if (g_srvFd >= 0) shutdown(g_srvFd, SHUT_RDWR);
            }
            fprintf(stderr, "zstd-gpu-server: [s%d] SHUTDOWN requested\n", S->id);
            fflush(stderr);
            return;   /* this session's fd was swept too : it ends with the daemon */
        }

        case ZSRV_TAG_MF_CREATE: {
            if (g_timeLog) ZSRV_T_MARK(S, "recv MF_CREATE");
            if (h.length != 6 * sizeof(uint32_t) + sizeof(uint64_t)) {
                zsrv_send_err(c, ZSRV_EPROTOCOL);
                return;
            }
            {
                ZSTD_GpuCompressionParameters p;
                uint64_t srcHint;
                memcpy(&p, payload, sizeof(p));
                memcpy(&srcHint, payload + sizeof(p), sizeof(srcHint));

                pthread_mutex_lock(&g_mfLock);
                /* Malformed : the protocol creates the match finder once
                 * per session. Refuse BEFORE queueing - a session that
                 * already owns the MF would otherwise wait for a release
                 * only it can perform. (The single-threaded daemon leaked
                 * the first match finder here ; this ends the session.) */
                if (g_mfOwned && g_mfOwner == S->id) {
                    pthread_mutex_unlock(&g_mfLock);
                    fprintf(stderr, "zstd-gpu-server: [s%d] MF_CREATE refused : session already "
                            "owns the match finder\n", S->id);
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return;
                }
                /* G43 phase 3c : the session queue. G8 allows ONE match
                 * finder in the process, so a session that finds the MF
                 * owned by another waits for the release instead of being
                 * refused (the old single-threaded daemon made it wait by
                 * construction ; refusing with EBUSY here would push the
                 * client to the CPU match finder for its whole run, which
                 * is strictly worse than the wait for anything shorter
                 * than the owner's remaining session). */
                double const tQ = zsrv_now_ms();
                int const queue = zsrv_mf_queue_wait(S);
                if (queue == 2) {   /* shutdown or client gone */
                    pthread_mutex_unlock(&g_mfLock);
                    return;
                }
                if (queue == 1) {   /* ZSRV_MF_WAITSEC elapsed : the old EBUSY */
                    pthread_mutex_unlock(&g_mfLock);
                    fprintf(stderr, "zstd-gpu-server: [s%d] MF_CREATE refused : match finder "
                            "still owned after %.0f s (ZSRV_MF_WAITSEC)\n",
                            S->id, g_mfWaitSec);
                    zsrv_send_err(c, ZSRV_EBUSY);
                    break;   /* session continues, as the old EBUSY did */
                }
                {
                    double const tCreate = zsrv_now_ms();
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
                                fprintf(stderr, "zstd-gpu-server: [s%d] keep-alive reset failed : %zdu - recreating\n", S->id, rerr);
                                ZSTD_freeGpuMatchFinder(g_mf);
                                g_mf = NULL;
                            } else {
                                reused = 1;
                            }
                        }
                        if (!reused && g_mf != NULL) {
                            fprintf(stderr,
                                    "zstd-gpu-server: [s%d] parameters changed (hashLog %u->%u, minMatch %u->%u, strategy %u->%u, windowLog %u->%u) : recreating match finder\n",
                                    S->id,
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
                            fprintf(stderr, "zstd-gpu-server: [s%d] MF_CREATE failed : %zdu\n", S->id, err);
                            pthread_mutex_unlock(&g_mfLock);
                            zsrv_send_err(c, zsrv_err_code(err));
                            break;
                        }
                        g_mf = mf;
                        g_mfParams = p;
                        fprintf(stderr, "zstd-gpu-server: [s%d] match finder created "
                                "(hashLog %u, minMatch %u, strategy %u, windowLog %u)\n",
                                S->id, p.hashLog, p.minMatch, p.strategy, p.windowLog);
                    } else {
                        fprintf(stderr, "zstd-gpu-server: [s%d] match finder reused (keep-alive)\n", S->id);
                    }
                    g_mfOwned = 1;
                    g_mfOwner = S->id;
                    pthread_mutex_unlock(&g_mfLock);
                    {
                        double const waited = tCreate - tQ;
                        if (waited >= 1.0)
                            fprintf(stderr, "zstd-gpu-server: [s%d] MF_CREATE queued %6.2f ms "
                                    "(waited for the match finder)\n", S->id, waited);
                    }
                    if (g_timeLog) ZSRV_T_MARK(S, reused ? "MF_CREATE done (reuse)" : "MF_CREATE done");
                    /* G43 phase 3b : advertise capabilities (SHM chunk payloads).
                     * An older client reads the 8 bytes and ignores them.
                     * G43 phase 3d : + ZSRV_CAP_SHM_OFF (16-byte payload with a
                     * u64 offset, for sync-path blocks inside ring slots). */
                    zsrv_send_ok_caps(c, (g_shmSupported ? (ZSRV_CAP_SHM | ZSRV_CAP_SHM_OFF) : 0)
                                        | ((g_shmSupported && g_mf->h_blockFd >= 0) ? ZSRV_CAP_PIPE : 0)
                                        | ZSRV_CAP_DICT);
                }
            }
            break;
        }

        case ZSRV_TAG_MF_CHUNK_BEGIN: {
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length < sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); return; }
            {
                uint64_t srcSize;
                memcpy(&srcSize, payload, sizeof(srcSize));
                if (srcSize > ZSRV_MAX_PAYLOAD || h.length != sizeof(srcSize) + srcSize) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return;
                }
                if (zsrv_ensure(&S->chunkBuf, &S->chunkCap, (size_t)srcSize ? (size_t)srcSize : 1)) {
                    zsrv_send_err(c, ZSRV_EINTERNAL);
                    break;
                }
                if (srcSize > 0)
                    memcpy(S->chunkBuf, payload + sizeof(srcSize), (size_t)srcSize);
                {
                    size_t const err = ZSTD_gpuChunk_begin(g_mf, S->chunkBuf, (size_t)srcSize);
                    if (g_timeLog) ZSRV_T_MARK(S, "MF_CHUNK_BEGIN done");
                    if (err) zsrv_send_err(c, zsrv_err_code(err));
                    else {
                        /* G43 phase 3b : chunkSrc is S->chunkBuf now ; any shm
                         * mapping from a previous CHUNK_BEGIN is unreferenced. */
                        zsrv_sess_shm_release(S);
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
            if (!g_shmSupported) { zsrv_send_err(c, ZSRV_EPROTOCOL); if (recvFd >= 0) close(recvFd); break; }
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); if (recvFd >= 0) close(recvFd); break; }
            if (recvFd < 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); break; }   /* no fd attached */
            {
                uint64_t srcSize = 0, offset = 0;
                /* G43 phase 3d : 8-byte payload (offset 0) or 16-byte one ;
                 * a chunk always starts at offset 0 of its memfd (a ring
                 * slot holds exactly one chunk), so a non-zero offset here
                 * is a protocol violation. Framing errors keep the pre-3d
                 * treatment : ERR then disconnect. */
                if (zsrv_shm_parse_payload(payload, h.length, &srcSize, &offset) != 0
                    || offset != 0) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return;
                }
                if (srcSize > ZSRV_MAX_PAYLOAD) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return;
                }
                {
                    struct stat st;
                    if (fstat(recvFd, &st) != 0 || (uint64_t)st.st_size < srcSize) {
                        fprintf(stderr, "zstd-gpu-server: [s%d] CHUNK_BEGIN_SHM memfd too small\n", S->id);
                        zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); break;
                    }
                }
                size_t mapLen = 0;
                void* map = zsrv_shm_map(recvFd, offset, srcSize, &mapLen);
                if (map == MAP_FAILED) {
                    fprintf(stderr, "zstd-gpu-server: [s%d] CHUNK_BEGIN_SHM mmap failed : %s\n", S->id, strerror(errno));
                    zsrv_send_err(c, ZSRV_EINTERNAL); close(recvFd); break;
                }
                void* const src = map ? map : (void*)&g_emptyByte;
                size_t const err = ZSTD_gpuChunk_begin(g_mf, src, (size_t)srcSize);
                if (g_timeLog) ZSRV_T_MARK(S, "MF_CHUNK_BEGIN_SHM done");
                if (err) {
                    if (map) munmap(map, mapLen);
                    close(recvFd);
                    zsrv_send_err(c, zsrv_err_code(err));
                    break;
                }
                /* Success : chunkSrc is the new mapping ; release the previous
                 * one (its chunk is fully consumed - the library only starts a
                 * new chunk after the previous one's last block was served). */
                zsrv_sess_shm_release(S);
                S->shmMap = map;
                S->shmLen = mapLen;   /* G43 3d : the rounded mapping length */
                S->shmFd = recvFd;
                recvFd = -1;   /* consumed */
                zsrv_send_ok(c);
            }
            break;
        }

        case ZSRV_TAG_MF_BLOCK_SHM: {
            if (!g_shmSupported) { zsrv_send_err(c, ZSRV_EPROTOCOL); if (recvFd >= 0) close(recvFd); break; }
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); if (recvFd >= 0) close(recvFd); break; }
            if (recvFd < 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); break; }
            {
                uint64_t srcSize = 0, offset = 0;
                /* G43 phase 3d : 8-byte payload (offset 0) or 16-byte one
                 * with the block's offset inside the memfd - sync-path
                 * blocks live mid-ring-slot, so this is where borrowing a
                 * feed-ring buffer needs the offset. */
                if (zsrv_shm_parse_payload(payload, h.length, &srcSize, &offset) != 0) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return;
                }
                if (srcSize > ZSRV_MAX_PAYLOAD || offset > ZSRV_MAX_PAYLOAD) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); return;
                }
                {
                    struct stat st;
                    if (fstat(recvFd, &st) != 0 ||
                        (uint64_t)st.st_size < offset + srcSize) {
                        fprintf(stderr, "zstd-gpu-server: [s%d] MF_BLOCK_SHM memfd too small (offset+size past EOF)\n", S->id);
                        zsrv_send_err(c, ZSRV_EPROTOCOL); close(recvFd); break;
                    }
                }
                size_t mapLen = 0;
                void* map = zsrv_shm_map(recvFd, offset, srcSize, &mapLen);
                if (map == MAP_FAILED) {
                    zsrv_send_err(c, ZSRV_EINTERNAL); close(recvFd); break;
                }
                void* const src = map ? (void*)((char*)map + offset) : (void*)&g_emptyByte;
                if (!S->seqBuf) {
                    S->seqBuf = (ZSTD_GpuSequence*)malloc(
                        ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
                    if (!S->seqBuf) {
                        if (map) munmap(map, mapLen);
                        zsrv_send_err(c, ZSRV_EINTERNAL); close(recvFd); break;
                    }
                }
                {
                    /* Synchronous single-block path : the call completes (and
                     * the staging memcpy out of the mapping finishes) before it
                     * returns, so the mapping is released right after. */
                    unsigned rep[ZSTD_REP_NUM] = {0, 0, 0};
                    size_t const nb = ZSTD_compressBlock_gpu(
                        g_mf, (ZSTD_Sequence*)S->seqBuf, ZSTD_GPU_MAX_SEQUENCES,
                        src, (size_t)srcSize, rep, rep);
                    if (map) munmap(map, mapLen);
                    close(recvFd);
                    recvFd = -1;
                    if (ZSTD_isError(nb)) zsrv_send_err(c, zsrv_err_code(nb));
                    else                  zsrv_send_seqs(S, (uint64_t)nb, S->seqBuf);
                }
            }
            break;
        }

        case ZSRV_TAG_MF_BLOCK: {
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length < sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); break; }
            {
                uint64_t srcSize;
                memcpy(&srcSize, payload, sizeof(srcSize));
                if (srcSize > ZSRV_MAX_PAYLOAD || h.length != sizeof(srcSize) + srcSize) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return;
                }
                if (zsrv_ensure(&S->blkBuf, &S->blkCap, (size_t)srcSize ? (size_t)srcSize : 1)) {
                    zsrv_send_err(c, ZSRV_EINTERNAL);
                    break;
                }
                if (srcSize > 0)
                    memcpy(S->blkBuf, payload + sizeof(srcSize), (size_t)srcSize);
                if (!S->seqBuf) {
                    S->seqBuf = (ZSTD_GpuSequence*)malloc(
                        ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
                    if (!S->seqBuf) { zsrv_send_err(c, ZSRV_EINTERNAL); break; }
                }
                {
                    /* The synchronous single-block path, the same call the
                     * wrapper makes (rep arrays unused : the GPU path never
                     * emits repcodes). The dst type-pun is the library's
                     * own : ZSTD_compressBlock_gpu casts back to
                     * ZSTD_GpuSequence* before writing. */
                    unsigned rep[ZSTD_REP_NUM] = {0, 0, 0};
                    size_t const nb = ZSTD_compressBlock_gpu(
                        g_mf, (ZSTD_Sequence*)S->seqBuf, ZSTD_GPU_MAX_SEQUENCES,
                        S->blkBuf, (size_t)srcSize, rep, rep);
                    if (ZSTD_isError(nb)) zsrv_send_err(c, zsrv_err_code(nb));
                    else                  zsrv_send_seqs(S, (uint64_t)nb, S->seqBuf);
                }
            }
            break;
        }

        case ZSRV_TAG_MF_NEXT_BLOCK: {
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length != 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); return; }
            if (!S->seqBuf) {
                S->seqBuf = (ZSTD_GpuSequence*)malloc(
                    ZSTD_GPU_MAX_SEQUENCES * sizeof(ZSTD_GpuSequence));
                if (!S->seqBuf) { zsrv_send_err(c, ZSRV_EINTERNAL); break; }
            }
            {
                double const tB = g_timeLog ? zsrv_now_ms() : 0;
                size_t const nb = ZSTD_gpuChunk_processBlock(
                    g_mf, S->seqBuf, ZSTD_GPU_MAX_SEQUENCES);
                if (g_timeLog) {
                    double const d_ = zsrv_now_ms() - tB;
                    S->nbNext++; S->msNext += d_;
                    if (d_ > S->msNextMax) S->msNextMax = d_;
                }
                if (ZSTD_isError(nb)) zsrv_send_err(c, zsrv_err_code(nb));
                else                  zsrv_send_seqs(S, (uint64_t)nb, S->seqBuf);
            }
            break;
        }

        case ZSRV_TAG_MF_RESET: {
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length != 0) { zsrv_send_err(c, ZSRV_EPROTOCOL); return; }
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

        case ZSRV_TAG_MF_DICT: {
            /* G45 : dictionary injection. Payload : u64 dictSize + the
             * bytes (the client's injectable tail). Cache it (process
             * lifetime) and hand it to the library's loadDict - the same
             * entry the in-process path uses, so the daemon's match-finder
             * state evolves identically to the local one (parity). */
            if (g_timeLog) ZSRV_T_MARK(S, "recv MF_DICT");
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length < sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); return; }
            {
                uint64_t dictSize;
                size_t err;
                memcpy(&dictSize, payload, sizeof(dictSize));
                if (dictSize == 0 || dictSize > ZSRV_MAX_PAYLOAD - sizeof(uint64_t)
                    || h.length != sizeof(uint64_t) + dictSize) {
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return;
                }
                pthread_mutex_lock(&g_dictLock);
                if (g_dictCacheBuf == NULL || g_dictCacheSize < dictSize) {
                    void* const nb = realloc(g_dictCacheBuf, (size_t)dictSize);
                    if (nb == NULL) {
                        pthread_mutex_unlock(&g_dictLock);
                        zsrv_send_err(c, ZSRV_EINTERNAL);
                        break;
                    }
                    g_dictCacheBuf = nb;
                }
                memcpy(g_dictCacheBuf, payload + sizeof(uint64_t), (size_t)dictSize);
                g_dictCacheSize = (size_t)dictSize;
                {   uint64_t b = 0; size_t const n = dictSize < 8 ? (size_t)dictSize : 8;
                    memcpy(&b, g_dictCacheBuf, n); g_dictFpLo = b; }
                {   uint64_t b = 0; size_t const n = dictSize < 8 ? (size_t)dictSize : 8;
                    memcpy(&b, (char*)g_dictCacheBuf + dictSize - n, n); g_dictFpHi = b; }
                pthread_mutex_unlock(&g_dictLock);
                err = ZSTD_gpuMatchFinder_loadDict(g_mf, g_dictCacheBuf, (size_t)dictSize);
                if (err) zsrv_send_err(c, zsrv_err_code(err));
                else     zsrv_send_ok(c);
            }
            break;
        }

        case ZSRV_TAG_MF_DICT_REUSE: {
            /* G45 : re-inject the cached dict, no transfer. Payload :
             * u64 dictSize + u64 fpLo + u64 fpHi ; any mismatch (or no
             * cache) is ZSRV_ENODICT and the client falls back to a full
             * MF_DICT send. */
            if (g_timeLog) ZSRV_T_MARK(S, "recv MF_DICT_REUSE");
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            if (h.length != 3 * sizeof(uint64_t)) { zsrv_send_err(c, ZSRV_EPROTOCOL); return; }
            {
                uint64_t req[3];
                size_t err;
                memcpy(req, payload, sizeof(req));
                pthread_mutex_lock(&g_dictLock);
                if (g_dictCacheBuf != NULL && g_dictCacheSize == (size_t)req[0]
                    && g_dictFpLo == req[1] && g_dictFpHi == req[2]) {
                    err = ZSTD_gpuMatchFinder_loadDict(g_mf, g_dictCacheBuf, g_dictCacheSize);
                    pthread_mutex_unlock(&g_dictLock);
                    if (err) zsrv_send_err(c, zsrv_err_code(err));
                    else     zsrv_send_ok(c);
                } else {
                    pthread_mutex_unlock(&g_dictLock);
                    zsrv_send_err(c, ZSRV_ENODICT);
                }
            }
            break;
        }

        case ZSRV_TAG_MF_ATTACH: {
            int err;
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); break; }
            err = zsrv_pipe_attach(S);
            if (err) { zsrv_send_err(c, err); break; }
            if (zsrv_send_attach(c)) return;
            break;
        }

        /* No replies to these two : an error message would be the only thing the client
         * ever finds on the socket, and tells it that something is wrong. */
        case ZSRV_TAG_MF_SUBMIT: {
            int err;
            if (!zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); return; }
            err = zsrv_pipe_submit(S, payload, h.length);
            if (err) { zsrv_send_err(c, err); return; }
            break;
        }

        case ZSRV_TAG_MF_RESET_PIPE: {
            size_t err;
            if (!S->attached || !zsrv_mf_mine(S)) { zsrv_send_err(c, ZSRV_ENOSESSION); return; }
            if (h.length != 0) {   /* G67 : the batches in the pipeline are not concerned */
                err = ZSTD_gpuMf_startFrame(g_mf);
                if (err) { zsrv_send_err(c, zsrv_err_code(err)); return; }
                break;
            }
            /* The finisher looks at the batches' own data : not while it does. */
            pthread_mutex_lock(&S->pipeLock);
            while (S->nbSubmitted != S->nbFinished) pthread_cond_wait(&S->pipeCond, &S->pipeLock);
            pthread_mutex_unlock(&S->pipeLock);
            err = ZSTD_resetGpuMatchFinder(g_mf);
            if (err) { zsrv_send_err(c, zsrv_err_code(err)); return; }
            break;
        }

        case ZSRV_TAG_MF_FREE: {
            {
                zsrv_pipe_detach(S);
                /* The session's chunk mapping must die BEFORE the MF is
                 * visible as free : a woken waiter may reset/reuse the
                 * match finder the moment ownership is released, and the
                 * retained MF's chunkSrc still points into this session's
                 * buffers until the next fresh-state reset clears it. */
                zsrv_sess_shm_release(S);
                pthread_mutex_lock(&g_mfLock);
                if (!g_mf || !g_mfOwned || g_mfOwner != S->id) {
                    pthread_mutex_unlock(&g_mfLock);
                    zsrv_send_err(c, ZSRV_ENOSESSION);
                    break;   /* session continues, as before */
                }
                if (h.length != 0) {
                    pthread_mutex_unlock(&g_mfLock);
                    zsrv_send_err(c, ZSRV_EPROTOCOL);
                    return;
                }
                /* G43 phase 3 : release ownership. With keep-alive (default)
                 * the match finder survives for the next session ; with
                 * ZSRV_KEEPALIVE=0 it is freed here (phase-2b behaviour).
                 * Phase 3c : broadcast - a queued MF_CREATE can proceed. */
                g_mfOwned = 0;
                g_mfOwner = -1;
                pthread_cond_broadcast(&g_mfCond);
                if (!g_keepalive) {
                    ZSTD_freeGpuMatchFinder(g_mf);
                    g_mf = NULL;
                    fprintf(stderr, "zstd-gpu-server: [s%d] match finder released\n", S->id);
                } else {
                    fprintf(stderr, "zstd-gpu-server: [s%d] match finder released (retained for reuse)\n", S->id);
                }
                fflush(stderr);
                pthread_mutex_unlock(&g_mfLock);
                if (g_timeLog) ZSRV_T_MARK(S, "MF_FREE done");
                zsrv_send_ok(c);
            }
            break;
        }

        default:
            zsrv_send_err(c, ZSRV_EPROTOCOL);
            return;
        }
    }
}

/* The session thread : runs the session to its end (every exit path of
 * zsrv_session_run returns here), does the end-of-session cleanup, clears
 * its registry slot (the shutdown drain waits for exactly this), and frees
 * the scratch. */
static void* zsrv_session_thread(void* arg)
{
    zsrv_session_t* const S = (zsrv_session_t*)arg;
    zsrv_session_run(S);
    /* Session ended (EOF, protocol error, SHUTDOWN sweep, or a write
     * failure) : if this session still owns the match finder, release it
     * (the orphan path the single-threaded daemon ran after every
     * session). The session's own chunk mapping goes first - see
     * zsrv_mf_release_orphan. */
    zsrv_pipe_detach(S);
    zsrv_sess_shm_release(S);
    zsrv_mf_release_orphan(S);
    /* Deregister FIRST, then close : the SHUTDOWN sweep only shuts down
     * registered fds, so a reused fd number can never be swept by accident
     * (the original daemon closed c in main after the session returned). */
    pthread_mutex_lock(&g_sessLock);
    if (g_sess[S->slot].inUse && g_sess[S->slot].fd == S->fd)
        g_sess[S->slot].inUse = 0;
    pthread_mutex_unlock(&g_sessLock);
    close(S->fd);
    if (g_timeLog) {
        /* the aggregate the per-message marks cannot show : NEXT_BLOCK
         * fires once per block (64 per 8 MB chunk at 128 KB blocks) */
        fprintf(stderr,
                "zstd-gpu-server: [s%d] [t] session total %7.2f ms : NEXT_BLOCK "
                "x%u = %7.2f ms (max %6.2f)\n",
                S->id, zsrv_now_ms() - S->tSess, S->nbNext, S->msNext, S->msNextMax);
        fflush(stderr);
    }
    zsrv_sess_free(S);
    free(S);
    return NULL;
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
    if (sig >= 100) buf[n++] = '0' + ((sig / 100) % 10);
    write(2, buf, (size_t)n);
    write(2, "\n", 1);
    _exit(128 + sig);
}

/* G64 : only one server per socket. A second one would take the socket away from it.
 * @return : 0 : it is ours */
static int zsrv_lock(const char* sockPath)
{
    char path[sizeof(((struct sockaddr_un*)0)->sun_path) + 8];
    if ((size_t)snprintf(path, sizeof(path), "%s.lock", sockPath) >= sizeof(path)) return -1;
    g_lockFd = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (g_lockFd < 0) return -1;
    if (flock(g_lockFd, LOCK_EX | LOCK_NB) != 0) { close(g_lockFd); g_lockFd = -1; return -1; }
    return ftruncate(g_lockFd, 0);   /* not ready */
}

static int zsrv_listen(const char* sock_path)
{
    struct sockaddr_un addr;
    int srv;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) { fprintf(stderr, "zstd-gpu-server: socket path too long\n"); return -1; }
    if (zsrv_lock(sock_path)) {
        fprintf(stderr, "zstd-gpu-server: another server is running on %s (or %s.lock cannot be opened)\n", sock_path, sock_path);
        return -1;
    }
    unlink(sock_path);
    srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (srv < 0) { perror("zstd-gpu-server: socket"); return -1; }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strcpy(addr.sun_path, sock_path);
    if (g_auto) umask(0077);   /* for this user only */
    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("zstd-gpu-server: bind");
        close(srv);
        return -1;
    }
    if (listen(srv, ZSRV_MAX_SESSIONS) < 0) {
        perror("zstd-gpu-server: listen");
        close(srv);
        unlink(sock_path);
        return -1;
    }
    return srv;
}

int main(int argc, char** argv)
{
    /* Classic daemon hygiene (what daemon(3) does) : fds 0, 1 and 2 must
     * all be open. A launcher that leaves stdin closed makes fd 0 the
     * lowest free number, and it then circulates between sessions, CUDA
     * and every temporary open - a session whose fd number gets reused
     * sees phantom hangups (POLLNVAL) and dead connections. Observed in
     * G43 phase 3c testing : a daemon launched from a shell subshell had
     * no fd 0, and sessions kept landing on it. */
    if (fcntl(0, F_GETFD) == -1) {
        if (open("/dev/null", O_RDONLY) < 0) { /* nothing we can do */ }
    }
    if (fcntl(1, F_GETFD) == -1) {
        if (open("/dev/null", O_WRONLY) < 0) { /* nothing we can do */ }
    }
    if (fcntl(2, F_GETFD) == -1) {
        if (open("/dev/null", O_WRONLY) < 0) { /* nothing we can do */ }
    }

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
    {
        /* G43 phase 3c : how long an MF_CREATE queues for a busy match
         * finder. 0 (default) = wait as long as the owner holds it. */
        char const* const w = getenv("ZSRV_MF_WAITSEC");
        if (w != NULL && *w != '\0') {
            char* end = NULL;
            double const v = strtod(w, &end);
            if (end != w && v >= 0) g_mfWaitSec = v;
        }
    }
    {
        /* G43 phase 3e : idle-free timeout in seconds (default 300,
         * 0 = retain the match finder forever, the pre-3e behaviour). */
        char const* const ienv = getenv("ZSRV_IDLE_SEC");
        if (ienv != NULL && *ienv != '\0') {
            char* end = NULL;
            double const v = strtod(ienv, &end);
            if (end != ienv && v >= 0) g_idleSec = v;
        }
    }

    /* The MF-create condition variable waits on a monotonic deadline
     * (ZSRV_MF_WAITSEC must not jump with the wall clock). */
    {
        pthread_condattr_t attr;
        pthread_condattr_init(&attr);
        pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
        pthread_cond_init(&g_mfCond, &attr);
        pthread_condattr_destroy(&attr);
    }

    if (argc > 1) {
        if (argc == 2 && strcmp(argv[1], "--auto") == 0) g_auto = 1;
        else {
            fprintf(stderr, "usage : %s [--auto]\n  --auto : exit when idle (zstd starts it like this with ZSTD_GPU_SERVER=auto)\n", argv[0]);
            return 1;
        }
    }
    if (g_auto && g_idleSec <= 0) g_idleSec = 300.0;

    /* G64 : listen first. Clients can connect at once, and are served when CUDA is up. */
    g_sockPath = sock_path;
    int const srv = zsrv_listen(sock_path);
    if (srv < 0) return 1;

    ZSTD_gpuMf_prepareEnv();       /* as in zstd : CUDA starts faster with fewer queues */
    ZSTD_gpuMf_shareHostBlock();   /* G62 */
    ZSTD_gpuMf_prepareHostBlock();

    /* Bring the context up once. This is the cost every client avoids. */
    cudaError_t err = cudaFree(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "zstd-gpu-server: cudaFree(0) failed: %s\n",
                cudaGetErrorString(err));
        unlink(sock_path);
        _exit(1);   /* the clients that are waiting go on without us */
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

    g_srvFd = srv;
    {   char const ready = ZSRV_READY;
        if (write(g_lockFd, &ready, 1) != 1) { /* clients think it is still starting : slower, no harm */ }
    }

    /* G43 phase 3e : the idle clock starts at daemon start ; the watcher
     * thread runs for the daemon's whole life (two wakeups a second, and
     * it stops within one poll of g_shutdown). */
    {
        pthread_mutex_lock(&g_mfLock);
        g_lastActivityMs = zsrv_now_ms();
        pthread_mutex_unlock(&g_mfLock);
        if (pthread_create(&g_idleThread, NULL, zsrv_idle_thread, NULL) == 0) {
            g_idleThreadRunning = 1;
        } else {
            fprintf(stderr, "zstd-gpu-server: idle watcher thread create failed - "
                    "continuing without idle-free\n");
            fflush(stderr);
            g_idleSec = 0;   /* nothing watches ; make the state honest */
        }
    }

    /* G43 phase 3c : accept loop spawns one detached session thread per
     * connection. The old single-threaded loop served one session at a
     * time : a second client's PING (or SHUTDOWN) waited behind an active
     * match-finder session, and a client that died holding the connection
     * stalled everything until its socket gave up. Threads now serve the
     * connections concurrently ; the match finder itself stays single-
     * threaded by ownership (G8), with MF_CREATE queueing for it. */
    while (!g_shutdown) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR) continue;
            if (g_shutdown) break;
            perror("zstd-gpu-server: accept");
            break;
        }
        /* G43 phase 3e : a new connection is activity. */
        zsrv_touch();

        /* Register the session : a slot holds the fd for the sweep, and
         * the id is the log prefix and the MF ownership token. At the cap
         * the connection is refused (closed) - the client's connect
         * already succeeded, so it sees the close as a transport error
         * and falls back. */
        int slot = -1, id = 0;
        pthread_mutex_lock(&g_sessLock);
        {
            int j;
            for (j = 0; j < ZSRV_MAX_SESSIONS; j++)
                if (!g_sess[j].inUse) { slot = j; break; }
            if (slot >= 0) {
                id = ++g_nextSessId;
                g_sess[slot].inUse = 1;
                g_sess[slot].fd = c;
                g_sess[slot].id = id;
            }
        }
        pthread_mutex_unlock(&g_sessLock);
        if (slot < 0) {
            fprintf(stderr, "zstd-gpu-server: connection refused : %d sessions open (cap)\n",
                    ZSRV_MAX_SESSIONS);
            fflush(stderr);
            close(c);
            continue;
        }
        {
            zsrv_session_t* const S = (zsrv_session_t*)calloc(1, sizeof(*S));
            pthread_t th;
            if (!S) {
                pthread_mutex_lock(&g_sessLock);
                g_sess[slot].inUse = 0;
                pthread_mutex_unlock(&g_sessLock);
                close(c);
                continue;
            }
            S->id = id;
            S->slot = slot;
            S->fd = c;
            /* G43 phase 3c : shmFd must be -1, not calloc's 0 - the release
             * path closes it on >= 0, so an uninitialised 0 closes fd 0
             * (/dev/null, or the session's own connection when fd 0 was
             * the lowest free number). Observed : every SHM session after
             * the first died with EBADF on its own fd. */
            S->shmFd = -1;
            if (pthread_create(&th, NULL, zsrv_session_thread, S) != 0) {
                fprintf(stderr, "zstd-gpu-server: session thread create failed\n");
                fflush(stderr);
                pthread_mutex_lock(&g_sessLock);
                g_sess[slot].inUse = 0;
                pthread_mutex_unlock(&g_sessLock);
                close(c);
                free(S);
                continue;
            }
            pthread_detach(th);
            fprintf(stderr, "zstd-gpu-server: [s%d] session open (fd %d)\n", id, c);
            fflush(stderr);
        }
    }

    /* G43 phase 3c : SHUTDOWN (or an accept failure). The sweep already
     * woke every session thread ; wait for the last one to clear its slot
     * so nothing is still touching the match finder or the scratch buffers
     * when the daemon tears down. Bounded : every thread ends within one
     * message or GPU call (ms) of the sweep ; after 5 s something is stuck
     * and the daemon exits anyway (the process teardown reclaims what is
     * left - the retained match finder is deliberately NOT freed then, to
     * avoid racing a thread that may still be inside it). */
    {
        int drained = 0;
        int i;
        for (i = 0; i < 500; i++) {
            int active = 0, j;
            pthread_mutex_lock(&g_sessLock);
            for (j = 0; j < ZSRV_MAX_SESSIONS; j++) active += g_sess[j].inUse;
            pthread_mutex_unlock(&g_sessLock);
            if (!active) { drained = 1; break; }
            usleep(10 * 1000);
        }
        if (!drained) {
            fprintf(stderr, "zstd-gpu-server: shutdown drain timed out : exiting with "
                    "session threads still active\n");
            fflush(stderr);
            close(srv);
            if (!g_autoLeft) unlink(sock_path);
            _exit(0);
        }
    }

    /* The idle watcher stops within one poll of g_shutdown ; join it before
     * the retained-MF sweep so the two can never touch g_mf together. */
    if (g_idleThreadRunning) pthread_join(g_idleThread, NULL);

    /* A match finder still retained at shutdown is released here (no
     * session thread is running any more). */
    if (g_mf) {
        ZSTD_freeGpuMatchFinder(g_mf);
        g_mf = NULL;
    }
    close(srv);
    if (!g_autoLeft) unlink(sock_path);
    fprintf(stderr, "zstd-gpu-server: shut down\n");
    return 0;
}
