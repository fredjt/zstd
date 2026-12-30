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
 * zstd_gpu_mf_remote.c - G43 phase 2b : transport of the remote match
 * finder (see zstd_gpu_mf_remote.h).
 *
 * Pure C + POSIX sockets : this file links no CUDA, so a daemon-served
 * compression never initializes a local CUDA context and never pays the
 * per-process context-init floor (G39) - the point of hosting the match
 * finder in the persistent GPU server (gpu_server/).
 *
 * Wire protocol : zstd_gpu_server_proto.h (shared with the daemon). One
 * session per connection ; the daemon owns the match finder (G8) and
 * serves one session at a time (a second MF_CREATE gets ZSRV_EBUSY).
 *
 * Threading : the library's GPU path is single-threaded (the CLI pins
 * --gpu to nbWorkers=0, and G8 allows one match finder per process), so
 * the static request/response buffers below need no lock. They live for
 * the process lifetime, like the wrapper's statics.
 *
 * Error mapping : the daemon reports failures as i64 codes - zstd error
 * codes pass through unchanged (bit-identical, ZSTD_isError stays true),
 * its own small-negative ZSRV_E* codes map to the closest GPU error, and
 * any transport failure (unreachable daemon, session died mid-flight,
 * malformed reply) is ERROR(GPU_serverUnreachable), which the caller
 * (ZSTD_buildSeqStore) turns into its one-time CPU fallback.
 */

/* See the note in zstd_gpu_shm_ring.c : under -std=c99/-std=c11
 * (__STRICT_ANSI__) glibc hides the syscall / ftruncate / mmap prototypes
 * the shm transport needs, so ask for the GNU surface before the first
 * include. Guarded so an externally supplied -D_GNU_SOURCE wins. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
# define _GNU_SOURCE 1
#endif

#include "zstd_compress_internal.h"   /* ERROR(), ZSTD_isError, memcpy */
#include "zstd_gpu_mf_remote.h"
#include "zstd_gpu_server_proto.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <stdio.h>    /* G45 : the once-only ZSRV_CAP_DICT warning */
#include <sys/socket.h>
#include <sys/un.h>

/* G43 phase 3b : shared-memory chunk payloads (memfd over SCM_RIGHTS).
 * Linux-only by nature ; anywhere else the transport simply keeps the inline
 * socket path. ZSRV_HAVE_MEMFD gates every piece of the shm code. */
#ifdef __linux__
# include <sys/syscall.h>
# include <sys/mman.h>
# include <linux/futex.h>
# include <time.h>
# ifdef SYS_memfd_create
#  define ZSRV_HAVE_MEMFD 1
#  ifndef MFD_CLOEXEC
#   define MFD_CLOEXEC 0x0001U
#  endif
# endif
#endif

/* ---- process-wide env gate (cached, like the wrapper's host-prof gate) ---- */

static int g_wanted = -1;
static int g_noStart = -1;   /* G64 : the server was up when we asked first */
static int g_expected = 0;   /* G64 : one has just been started, by the caller or another process */

/* ZSTD_GPU_SERVER : 0 : off, 1 : use the server, 2 : "auto" (G64) */
static int remote_mode(void)
{
    const char* const e = getenv("ZSTD_GPU_SERVER");
    if (e == NULL || e[0] == '\0' || e[0] == '0') return 0;
    return strcmp(e, "auto") == 0 ? 2 : 1;
}

/* Where the server listens. In auto mode, by default, a place of the user's own; with
 * CUDA_VISIBLE_DEVICES set, one server per value. */
int ZSTD_gpuMfRemote_sockPath(char* path, size_t size)
{
    const char* const sock = getenv("ZSTD_GPU_SERVER_SOCK");
    int n;
    if (sock != NULL && *sock != '\0') {
        n = snprintf(path, size, "%s", sock);
    } else if (remote_mode() != 2) {
        n = snprintf(path, size, "%s", ZSRV_SOCK_DEFAULT);
    } else {
        const char* const dir = getenv("XDG_RUNTIME_DIR");
        const char* const gpus = getenv("CUDA_VISIBLE_DEVICES");
        char suffix[40] = "";
        if (gpus != NULL) {
            size_t u, len = 1;
            suffix[0] = '-';
            for (u = 0; gpus[u] && len < sizeof(suffix) - 1; u++)
                suffix[len++] = ((gpus[u] >= '0' && gpus[u] <= '9') || (gpus[u] >= 'a' && gpus[u] <= 'z')
                              || (gpus[u] >= 'A' && gpus[u] <= 'Z')) ? gpus[u] : '_';
            suffix[len] = '\0';
        }
        n = (dir != NULL && dir[0] == '/') ?
            snprintf(path, size, "%s/zstd_gpu_server%s.sock", dir, suffix) :
            snprintf(path, size, "/tmp/zstd_gpu_server-%lu%s.sock", (unsigned long)geteuid(), suffix);
    }
    return n > 0 && (size_t)n < size && (size_t)n < sizeof(((struct sockaddr_un*)0)->sun_path);
}

static int remote_connect(void);

/* The server says so in its lock file (<socket>.lock). */
static int remote_isReady(void)
{
    char path[sizeof(((struct sockaddr_un*)0)->sun_path) + 8];
    char c = 0;
    int fd;
    if (!ZSTD_gpuMfRemote_sockPath(path, sizeof(path) - 8)) return 0;
    strcat(path, ".lock");
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    if (read(fd, &c, 1) != 1) c = 0;
    close(fd);
    return c == ZSRV_READY;
}

/* The answers must not change while a frame is compressed. Several threads may ask. */
int ZSTD_gpuMfRemote_wanted(void)
{
    int wanted = __atomic_load_n(&g_wanted, __ATOMIC_RELAXED);
    if (wanted < 0) {
        int const mode = remote_mode();
        int up = (mode == 1);
        if (mode == 2 && !g_expected) {
            int const fd = remote_connect();
            if (fd >= 0) {
                close(fd);
                /* It listens before it is ready : not `up` then, but it soon will be. */
                up = remote_isReady();
                if (!up) g_expected = 1;
            }
        }
        wanted = up || (mode == 2 && g_expected);
        __atomic_store_n(&g_noStart, up, __ATOMIC_RELAXED);
        __atomic_store_n(&g_wanted, wanted, __ATOMIC_RELAXED);
    }
    return wanted;
}

int ZSTD_gpuMfRemote_isUp(void)
{
    (void)ZSTD_gpuMfRemote_wanted();
    return __atomic_load_n(&g_noStart, __ATOMIC_RELAXED) > 0;
}

int ZSTD_gpuMfRemote_autoMissing(void)
{
    return remote_mode() == 2 && !ZSTD_gpuMfRemote_wanted();
}

void ZSTD_gpuMfRemote_expect(void)
{
    g_expected = 1;
    __atomic_store_n(&g_wanted, -1, __ATOMIC_RELAXED);
}

int ZSTD_gpuMfRemote_giveUp(void)
{
    if (remote_mode() != 2) return 0;
    __atomic_store_n(&g_wanted, 0, __ATOMIC_RELAXED);   /* but isUp() stays : see there */
    return 1;
}

/* ---- G43 phase 3b : shm gates (parsed once, at create) ----
 *
 * ZSRV_SHM=0      disables the shm path on the client (the daemon's own
 *                 ZSRV_SHM=0 stops it advertising the capability ; either
 *                 side alone degrades to the inline path).
 * ZSRV_SHM_MIN    payload size at/above which the shm path is used ;
 *                 default ZSRV_SHM_MIN_DEFAULT (below it the memfd syscalls
 *                 and first-touch page faults cost more than the socket). */

static uint64_t g_caps   = 0;                  /* daemon capability bitmask */
static int      g_shmOn  = 1;                  /* ZSRV_SHM client gate */
static int      g_borrowOn = 1;                /* ZSRV_BORROW client gate (3d) */
static uint64_t g_shmMin = ZSRV_SHM_MIN_DEFAULT;

static void remote_init_shm_gates(void)
{
    char const* const e = getenv("ZSRV_SHM");
    g_shmOn = (e != NULL && e[0] == '0') ? 0 : 1;
    {
        /* G43 phase 3d : ZSRV_BORROW=0 keeps the phase-3b copy path even for
         * registered feed-ring buffers (A/B control against the zero-copy
         * borrow path ; the daemon side is identical either way). */
        char const* const b = getenv("ZSRV_BORROW");
        g_borrowOn = (b != NULL && b[0] == '0') ? 0 : 1;
    }
    {
        char const* const m = getenv("ZSRV_SHM_MIN");
        if (m != NULL && m[0] != '\0') {
            char* end = NULL;
            unsigned long long const v = strtoull(m, &end, 10);
            if (end != m) g_shmMin = (uint64_t)v;
        }
    }
}

#ifdef ZSRV_HAVE_MEMFD
/* Use the shm path for a payload of this length ? Needs the OS support, the
 * client gate, the daemon's advertised capability, and the size threshold. */
static int remote_shm_wanted(uint64_t length)
{
    return g_shmOn && (g_caps & ZSRV_CAP_SHM) != 0 && length >= g_shmMin;
}

/* Write data into a fresh memfd and hand it to the daemon in one sendmsg :
 * [header][u64 length] with the fd attached over SCM_RIGHTS (the kernel
 * delivers the fd with the daemon's first recvmsg over those bytes). The
 * client's fd is closed right after - the daemon's received reference keeps
 * the memfd (and its pages) alive for as long as it needs the mapping. */
static int remote_send_shm(int fd, uint32_t tag, const void* data, uint64_t length)
{
    int const mfd = (int)syscall(SYS_memfd_create, "zstd-gpu-chunk", MFD_CLOEXEC);
    zsrv_msg_t h;
    struct msghdr mh;
    struct cmsghdr* cm;
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec iov[2];
    size_t done = 0;
    ssize_t w;
    if (mfd < 0) return -1;
    if (ftruncate(mfd, (off_t)length) != 0) { close(mfd); return -1; }
    while (done < length) {
        w = write(mfd, (const char*)data + done, (size_t)(length - done));
        if (w < 0) { if (errno == EINTR) continue; close(mfd); return -1; }
        if (w == 0) { close(mfd); return -1; }
        done += (size_t)w;
    }
    memset(&h, 0, sizeof(h));
    h.magic   = ZSRV_MAGIC;
    h.version = ZSRV_PROTO_VERSION;
    h.tag     = tag;
    h.length  = sizeof(uint64_t);
    memset(&mh, 0, sizeof(mh));
    iov[0].iov_base = &h;
    iov[0].iov_len  = sizeof(h);
    iov[1].iov_base = (void*)&length;
    iov[1].iov_len  = sizeof(length);
    mh.msg_iov = iov;
    mh.msg_iovlen = 2;
    mh.msg_control = cbuf;
    mh.msg_controllen = sizeof(cbuf);
    cm = CMSG_FIRSTHDR(&mh);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type  = SCM_RIGHTS;
    cm->cmsg_len   = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &mfd, sizeof(mfd));
    w = sendmsg(fd, &mh, MSG_NOSIGNAL);
    close(mfd);
    /* 32 bytes on an AF_UNIX stream never partially send in practice ; a
     * short write here means the socket is in trouble -> transport error. */
    if (w != (ssize_t)(sizeof(h) + sizeof(length))) return -1;
    return 0;
}

/* G43 phase 3d : borrow an ALREADY-EXISTING memfd (a registered feed-ring
 * buffer) instead of copying into a fresh one. Wire shape as remote_send_shm :
 * [header][u64 length] with the fd attached over SCM_RIGHTS - plus a second
 * u64 offset when offset != 0 (the daemon advertised ZSRV_CAP_SHM_OFF ; the
 * caller gates that). The ring owns @memfd : it stays open until the ring
 * stops, and the daemon's received SCM_RIGHTS reference is independent, so
 * this function must NOT close it. */
static int remote_send_shm_borrow(int fd, uint32_t tag, int memfd,
                                  uint64_t offset, uint64_t length)
{
    uint64_t payload[2];
    zsrv_msg_t h;
    struct msghdr mh;
    struct cmsghdr* cm;
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec iov[2];
    size_t const plen = (offset != 0) ? sizeof(payload) : sizeof(uint64_t);
    ssize_t w;
    payload[0] = length;
    if (offset != 0) payload[1] = offset;
    memset(&h, 0, sizeof(h));
    h.magic   = ZSRV_MAGIC;
    h.version = ZSRV_PROTO_VERSION;
    h.tag     = tag;
    h.length  = plen;
    memset(&mh, 0, sizeof(mh));
    iov[0].iov_base = &h;
    iov[0].iov_len  = sizeof(h);
    iov[1].iov_base = payload;
    iov[1].iov_len  = plen;
    mh.msg_iov = iov;
    mh.msg_iovlen = 2;
    mh.msg_control = cbuf;
    mh.msg_controllen = sizeof(cbuf);
    cm = CMSG_FIRSTHDR(&mh);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type  = SCM_RIGHTS;
    cm->cmsg_len   = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &memfd, sizeof(memfd));
    w = sendmsg(fd, &mh, MSG_NOSIGNAL);
    /* no close(memfd) : the ring owns it (see above) */
    if (w != (ssize_t)(sizeof(h) + plen)) return -1;
    return 0;
}
#endif /* ZSRV_HAVE_MEMFD */

/* ---- static request/response buffers (single-threaded contract, see top) ---- */

static unsigned char* g_req     = NULL;
static size_t         g_reqCap  = 0;
static unsigned char* g_resp    = NULL;
static size_t         g_respCap = 0;
static size_t         g_respLen = 0;   /* payload length of the last remote_recv */

/* Grow a static buffer to at least n bytes ; NULL when allocation failed. */
static unsigned char* remote_buf(unsigned char** buf, size_t* cap, size_t n)
{
    if (*cap >= n) return *buf;
    {
        unsigned char* const nb = (unsigned char*)realloc(*buf, n);
        if (!nb) return NULL;
        *buf = nb; *cap = n;
    }
    return *buf;
}

/* ---- minimal socket io (mirrors gpu_server/gpu_mf_probe.c, with
 *      MSG_NOSIGNAL : a daemon that died mid-session must surface as a
 *      write error -> CPU fallback, never as a SIGPIPE kill) ---- */

static int remote_write_full(int fd, const void* data, size_t n)
{
    const unsigned char* p = (const unsigned char*)data;
    while (n > 0) {
        ssize_t const w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (w == 0) return -1;
        p += (size_t)w; n -= (size_t)w;
    }
    return 0;
}

static int remote_read_full(int fd, void* buf, size_t n)
{
    unsigned char* p = (unsigned char*)buf;
    while (n > 0) {
        ssize_t const r = read(fd, p, n);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;   /* peer closed mid-message */
        p += (size_t)r; n -= (size_t)r;
    }
    return 0;
}

static int remote_connect(void)
{
    struct sockaddr_un addr;
    /* G64 : a server that has just been started listens after a few ms (long before it is
     * ready, but it answers when it is). */
    int tries = g_expected ? 250 : 1;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (!ZSTD_gpuMfRemote_sockPath(addr.sun_path, sizeof(addr.sun_path))) return -1;
    while (tries--) {
        int const fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
#ifdef SO_PEERCRED
            /* In auto mode nobody has said whose server this is : only ours will do. */
            struct ucred peer;
            socklen_t len = sizeof(peer);
            if (remote_mode() == 2
             && (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) != 0 || peer.uid != geteuid())) {
                close(fd);
                return -1;
            }
#endif
            return fd;
        }
        close(fd);
        if (tries) usleep(2000);
    }
    return -1;
}

/* Send one tagged message. Payload may be NULL when length == 0. */
static int remote_send(int fd, uint32_t tag, const void* payload, uint64_t length)
{
    zsrv_msg_t h;
    memset(&h, 0, sizeof(h));
    h.magic   = ZSRV_MAGIC;
    h.version = ZSRV_PROTO_VERSION;
    h.tag     = tag;
    h.length  = length;
    if (remote_write_full(fd, &h, sizeof(h))) return -1;
    if (length && remote_write_full(fd, payload, (size_t)length)) return -1;
    return 0;
}

/* Receive one response. Returns its tag, 0 on a transport or framing
 * error. The payload is left in the static response buffer (g_respLen
 * bytes) ; an ERR/PONG code is stored through *errCode when given. */
static uint32_t remote_recv(int fd, long long* errCode)
{
    zsrv_msg_t h;
    if (errCode) *errCode = 0;
    g_respLen = 0;
    if (remote_read_full(fd, &h, sizeof(h))) return 0;
    if (h.magic != ZSRV_MAGIC || h.version != ZSRV_PROTO_VERSION) return 0;
    if (h.length > 0) {
        unsigned char* const p = remote_buf(&g_resp, &g_respCap, (size_t)h.length);
        if (!p) return 0;
        if (remote_read_full(fd, p, (size_t)h.length)) return 0;
        g_respLen = (size_t)h.length;
    }
    if ((h.tag == ZSRV_TAG_ERR || h.tag == ZSRV_TAG_PONG) && h.length >= 8 && errCode) {
        int64_t code;
        memcpy(&code, g_resp, 8);
        *errCode = (long long)code;
    }
    return h.tag;
}

/* Map a daemon reply (tag + i64 code) to a zstd error : 0 on OK. */
static size_t remote_map_reply(uint32_t tag, long long code)
{
    if (tag == ZSRV_TAG_OK) return 0;
    if (tag != ZSRV_TAG_ERR) return ERROR(GPU_serverUnreachable);  /* transport/framing error */
    switch (code) {
        case ZSRV_EBUSY:      return ERROR(GPU_cudaNotAvailable);  /* another session owns the match finder */
        case ZSRV_EPROTOCOL:
        case ZSRV_ENOSESSION: return ERROR(GPU_invalidParameter);  /* client/daemon disagreement */
        case ZSRV_EINTERNAL:  return ERROR(GPU_allocationFailed);  /* daemon-side allocation failure */
        default: break;
    }
    if (code < -1000) return (size_t)code;   /* a zstd error code : pass it through unchanged */
    return ERROR(GPU_serverUnreachable);
}

/* Send a message and wait for its OK/ERR reply. Returns 0 or a zstd error. */
static size_t remote_request(int fd, uint32_t tag, const void* payload, uint64_t length)
{
    long long code = 0;
    uint32_t replyTag;
    if (remote_send(fd, tag, payload, length)) return ERROR(GPU_serverUnreachable);
    replyTag = remote_recv(fd, &code);
    return remote_map_reply(replyTag, code);
}

/* Receive the SEQS reply of an MF_NEXT_BLOCK / MF_BLOCK request : copy the
 * records into dst and return their count, or a zstd error (dstCapacity
 * overrun -> GPU_allocationFailed, mirroring the local
 * ZSTD_gpuBatch_waitBlock ; a malformed reply -> GPU_serverUnreachable).
 * dstCapacity is a RECORD count, as everywhere in this API. */
static size_t remote_recv_seqs(int fd, ZSTD_GpuSequence* dst, size_t dstCapacity)
{
    long long code = 0;
    uint32_t const tag = remote_recv(fd, &code);
    uint64_t nb;
    if (tag == ZSRV_TAG_ERR) return remote_map_reply(tag, code);
    if (tag != ZSRV_TAG_SEQS) return ERROR(GPU_serverUnreachable);
    if (g_respLen < 8) return ERROR(GPU_serverUnreachable);
    memcpy(&nb, g_resp, 8);
    if (nb > dstCapacity) return ERROR(GPU_allocationFailed);
    if (g_respLen != 8 + (size_t)nb * sizeof(ZSTD_GpuSequence))
        return ERROR(GPU_serverUnreachable);
    if (nb) memcpy(dst, g_resp + 8, (size_t)nb * sizeof(ZSTD_GpuSequence));
    return (size_t)nb;
}

/* ---- G62 : the shared pipeline ---- */

typedef struct ZSTD_GpuRemotePipe_s {
    int fd;
    void* map;
    size_t mapSize;
    zsrv_shared_t* shared;
    uint32_t submitted;                    /* batches of this session */
    uint32_t slotBatch[ZSTD_GPU_DEPTH];    /* number (from 1) of each slot's last one, 0 : none */
    unsigned nbInputBufs;
    int orphan;                            /* the match finder is gone, but the input buffers are lent */
} ZSTD_GpuRemotePipe;

static ZSTD_GpuRemotePipe* g_lent = NULL;   /* whose input buffers are lent; one match finder per process (G8) */

#if defined(ZSRV_HAVE_MEMFD) && defined(SYS_futex)
/* The reply to ZSRV_TAG_MF_ATTACH : @return the fd that comes with it, or -1. */
static int remote_recv_attach(int fd, zsrv_attach_t* attach)
{
    zsrv_msg_t h;
    struct msghdr mh;
    struct cmsghdr* cm;
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec iov;
    ssize_t r;
    int mfd = -1;
    memset(&mh, 0, sizeof(mh));
    iov.iov_base = &h;
    iov.iov_len = sizeof(h);
    mh.msg_iov = &iov;
    mh.msg_iovlen = 1;
    mh.msg_control = cbuf;
    mh.msg_controllen = sizeof(cbuf);
    do r = recvmsg(fd, &mh, MSG_CMSG_CLOEXEC); while (r < 0 && errno == EINTR);
    if (r <= 0) return -1;
    for (cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm))
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS && cm->cmsg_len >= CMSG_LEN(sizeof(int)))
            memcpy(&mfd, CMSG_DATA(cm), sizeof(mfd));
    if ((size_t)r < sizeof(h) && remote_read_full(fd, (char*)&h + r, sizeof(h) - (size_t)r)) h.magic = 0;
    if (h.magic != ZSRV_MAGIC || h.version != ZSRV_PROTO_VERSION
     || h.tag != ZSRV_TAG_OK || h.length != sizeof(*attach) || remote_read_full(fd, attach, sizeof(*attach))) {
        if (mfd >= 0) close(mfd);
        return -1;
    }
    return mfd;
}

/* @return : 1 if gpuMF now uses the shared pipeline, 0 : the connection is as before,
 * -1 : it is of no use any more. */
static int remote_attach(ZSTD_GpuMatchFinder* gpuMF, int fd)
{
    const char* const e = getenv("ZSRV_PIPE");
    zsrv_attach_t at;
    ZSTD_GpuRemotePipe* pipe;
    void* map;
    int mfd;
    if ((g_caps & ZSRV_CAP_PIPE) == 0 || !g_shmOn || (e != NULL && e[0] == '0')) return 0;
    if (remote_send(fd, ZSRV_TAG_MF_ATTACH, NULL, 0)) return -1;
    mfd = remote_recv_attach(fd, &at);
    if (mfd < 0) return -1;
    if (at.depth != ZSTD_GPU_DEPTH || at.nbSeqBufs != ZSTD_GPU_MAX_SEQBUFS || at.maxSeqs != ZSTD_BLOCKSIZE_MAX / 4
     || at.batchBlocks == 0 || at.batchBlocks > ZSTD_GPU_MAX_BATCH
     || at.nbInputBufs > ZSTD_GPU_MAX_INBUFS || at.inputBufSize != ZSTD_GPU_SHARED_INBUFSIZE
     || at.size != ZSTD_gpuMf_hostBlockSize(at.batchBlocks, at.nbSeqBufs, at.nbInputBufs)) {
        close(mfd);
        return 0;   /* another version : the older way still works */
    }
    map = ZSTD_gpuMf_mapShared(mfd, (size_t)at.size);
    close(mfd);
    pipe = (ZSTD_GpuRemotePipe*)calloc(1, sizeof(*pipe));
    if (map == NULL || pipe == NULL) {
        if (map != NULL) munmap(map, (size_t)at.size);
        free(pipe);
        return 0;
    }
    pipe->fd = fd;
    pipe->map = map;
    pipe->mapSize = (size_t)at.size;
    pipe->shared = (zsrv_shared_t*)(void*)((char*)map + at.size - ZSTD_GPU_HOST_PAGE);
    gpuMF->B = at.batchBlocks;
    ZSTD_gpuMf_setHostBlock(gpuMF, map, at.nbSeqBufs, at.nbInputBufs);
    pipe->nbInputBufs = at.nbInputBufs;
    gpuMF->h_blockFd = -1;
    gpuMF->remotePipe = pipe;
    gpuMF->remoteFd = -1;
    return 1;
}

size_t ZSTD_gpuMfRemote_pipeSubmit(ZSTD_GpuMatchFinder* gpuMF, unsigned* seqBuf)
{
    ZSTD_GpuRemotePipe* const pipe = gpuMF->remotePipe;
    uint32_t msg[2 + ZSTD_GPU_MAX_BATCH];
    unsigned const slot = gpuMF->batchBuf;
    const unsigned char* const bytes = gpuMF->batchDirect ? gpuMF->batchDirect : (const unsigned char*)gpuMF->h_staging[slot];
    unsigned u;
    msg[0] = slot | (gpuMF->wantLits ? ZSRV_SUBMIT_LITERALS : 0);
    msg[1] = (uint32_t)(bytes - (const unsigned char*)pipe->map);
    for (u = 0; u < gpuMF->batchCount; u++) msg[2 + u] = gpuMF->batchSize[u];
    if (remote_send(pipe->fd, ZSRV_TAG_MF_SUBMIT, msg, (2 + (uint64_t)gpuMF->batchCount) * sizeof(msg[0])))
        return ERROR(GPU_serverUnreachable);
    *seqBuf = pipe->submitted % gpuMF->nbSeqBufs;
    pipe->slotBatch[slot] = ++pipe->submitted;
    return 0;
}

int ZSTD_gpuMfRemote_pipeIsDone(const ZSTD_GpuMatchFinder* gpuMF, unsigned slot)
{
    const ZSTD_GpuRemotePipe* const pipe = gpuMF->remotePipe;
    uint32_t const target = pipe->slotBatch[slot];
    return target == 0 || (int32_t)(__atomic_load_n(&pipe->shared->finished, __ATOMIC_ACQUIRE) - target) >= 0;
}

size_t ZSTD_gpuMfRemote_pipeWait(ZSTD_GpuMatchFinder* gpuMF, unsigned slot)
{
    ZSTD_GpuRemotePipe* const pipe = gpuMF->remotePipe;
    uint32_t const target = pipe->slotBatch[slot];
    if (target == 0) return 0;
    for (;;) {
        uint32_t const finished = __atomic_load_n(&pipe->shared->finished, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&pipe->shared->failed, __ATOMIC_ACQUIRE)) return ERROR(GPU_kernelLaunchFailed);
        if ((int32_t)(finished - target) >= 0) return 0;
        {   struct timespec const ts = { 0, 100 * 1000 * 1000 };
            if (syscall(SYS_futex, &pipe->shared->finished, FUTEX_WAIT, finished, &ts, NULL, 0) != 0
             && errno == ETIMEDOUT) {
                /* Is anyone there ? There is nothing to receive but an error, or the end. */
                char c;
                ssize_t const r = recv(pipe->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
                if (r >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
                    return ERROR(GPU_serverUnreachable);
        }   }
    }
}

size_t ZSTD_gpuMfRemote_pipeReset(ZSTD_GpuMatchFinder* gpuMF)
{
    return remote_send(gpuMF->remotePipe->fd, ZSRV_TAG_MF_RESET_PIPE, NULL, 0) ? ERROR(GPU_serverUnreachable) : 0;
}

size_t ZSTD_gpuMfRemote_pipeStartFrame(ZSTD_GpuMatchFinder* gpuMF)
{
    uint32_t const goOn = 1;
    return remote_send(gpuMF->remotePipe->fd, ZSRV_TAG_MF_RESET_PIPE, &goOn, sizeof(goOn)) ? ERROR(GPU_serverUnreachable) : 0;
}

static void remote_detach(ZSTD_GpuRemotePipe* pipe)
{
    if (pipe == g_lent) { pipe->orphan = 1; return; }
    munmap(pipe->map, pipe->mapSize);
    (void)remote_send(pipe->fd, ZSRV_TAG_MF_FREE, NULL, 0);   /* after that, it is another session's */
    close(pipe->fd);
    free(pipe);
}
unsigned ZSTD_gpuMfRemote_lendInput(ZSTD_GpuMatchFinder* gpuMF, void** bufs, unsigned maxNb, size_t size)
{
    ZSTD_GpuRemotePipe* const pipe = gpuMF ? gpuMF->remotePipe : NULL;
    unsigned u;
    if (pipe == NULL || g_lent != NULL || size > ZSTD_GPU_SHARED_INBUFSIZE || maxNb > pipe->nbInputBufs) return 0;
    for (u = 0; u < maxNb; u++) {
        bufs[u] = (char*)pipe->map + u * ZSTD_GPU_SHARED_INBUFSIZE;
        gpuMF->inBuf[u] = bufs[u];   /* page-locked, by the daemon */
        gpuMF->inBufLocked[u] = 1;
    }
    gpuMF->nbInBufs = maxNb;
    gpuMF->inBufSize = ZSTD_GPU_SHARED_INBUFSIZE;
    g_lent = pipe;
    return maxNb;
}

void ZSTD_gpuMfRemote_returnInput(void)
{
    ZSTD_GpuRemotePipe* const pipe = g_lent;
    g_lent = NULL;
    if (pipe && pipe->orphan) remote_detach(pipe);
}
#else
unsigned ZSTD_gpuMfRemote_lendInput(ZSTD_GpuMatchFinder* gpuMF, void** bufs, unsigned maxNb, size_t size) { (void)gpuMF; (void)bufs; (void)maxNb; (void)size; return 0; }
void ZSTD_gpuMfRemote_returnInput(void) { }
static int remote_attach(ZSTD_GpuMatchFinder* gpuMF, int fd) { (void)gpuMF; (void)fd; return 0; }
size_t ZSTD_gpuMfRemote_pipeSubmit(ZSTD_GpuMatchFinder* gpuMF, unsigned* seqBuf) { (void)gpuMF; (void)seqBuf; return ERROR(GPU_serverUnreachable); }
size_t ZSTD_gpuMfRemote_pipeWait(ZSTD_GpuMatchFinder* gpuMF, unsigned slot) { (void)gpuMF; (void)slot; return ERROR(GPU_serverUnreachable); }
int ZSTD_gpuMfRemote_pipeIsDone(const ZSTD_GpuMatchFinder* gpuMF, unsigned slot) { (void)gpuMF; (void)slot; return 0; }
size_t ZSTD_gpuMfRemote_pipeReset(ZSTD_GpuMatchFinder* gpuMF) { (void)gpuMF; return ERROR(GPU_serverUnreachable); }
size_t ZSTD_gpuMfRemote_pipeStartFrame(ZSTD_GpuMatchFinder* gpuMF) { (void)gpuMF; return ERROR(GPU_serverUnreachable); }
static void remote_detach(ZSTD_GpuRemotePipe* pipe) { free(pipe); }
#endif

void ZSTD_gpuMfRemote_forgetInput(ZSTD_GpuMatchFinder* gpuMF)
{
    if (gpuMF->remotePipe) gpuMF->nbInBufs = 0;
}

/* ---- the operations (see zstd_gpu_mf_remote.h) ---- */

size_t ZSTD_gpuMfRemote_create(ZSTD_GpuMatchFinder** outMF,
                               ZSTD_GpuCompressionParameters const* cParams,
                               size_t srcSizeHint)
{
    if (!outMF || !cParams) return ERROR(GPU_invalidParameter);
    *outMF = NULL;
    if (g_lent) return ERROR(GPU_cudaNotAvailable);   /* our own session would keep us waiting */
    {
        int const fd = remote_connect();
        size_t err;
        if (fd < 0) return ERROR(GPU_serverUnreachable);
        /* MF_CREATE : the params struct followed by the u64 srcSizeHint.
         * The daemon memcpy's sizeof(ZSTD_GpuCompressionParameters) bytes
         * out of the payload (six unsigned fields, no padding surprises),
         * and both sides pass the same srcSizeHint the in-process path
         * uses (ZSTD_BLOCKSIZE_MAX). */
        {
            unsigned char* const msg = remote_buf(&g_req, &g_reqCap,
                                                 sizeof(*cParams) + sizeof(uint64_t));
            uint64_t const hint = (uint64_t)srcSizeHint;
            if (!msg) { close(fd); return ERROR(GPU_allocationFailed); }
            memcpy(msg, cParams, sizeof(*cParams));
            memcpy(msg + sizeof(*cParams), &hint, sizeof(hint));
            err = remote_request(fd, ZSRV_TAG_MF_CREATE, msg,
                                 sizeof(*cParams) + sizeof(uint64_t));
        }
        if (ZSTD_isError(err)) { close(fd); return err; }
        /* G43 phase 3b : the OK payload (when present) is the daemon's
         * capability bitmask ; an older daemon replies with an empty OK and
         * the client keeps the inline path. */
        g_caps = 0;
        if (g_respLen >= sizeof(uint64_t)) memcpy(&g_caps, g_resp, sizeof(g_caps));
        remote_init_shm_gates();
        {
            ZSTD_GpuMatchFinder* const mf = (ZSTD_GpuMatchFinder*)calloc(1, sizeof(*mf));
            if (!mf) { close(fd); return ERROR(GPU_allocationFailed); }
            mf->remoteFd = fd;
            mf->params = *cParams;
            /* The daemon derives all pipeline geometry (radix plan, batch
             * sizing, device buffers, window) from params itself. The
             * client-side scalars below are mirrored from the local
             * ZSTD_createGpuMatchFinder so debugging output stays
             * meaningful ; none of them drives the remote path. No local
             * CUDA resource exists, so no G8 claim is taken. */
            mf->hashLog = cParams->hashLog;
            mf->minMatch = cParams->minMatch ? cParams->minMatch : 5;
            mf->mls = mf->minMatch;
            if (mf->mls < 4) mf->mls = 4;
            if (mf->mls > 8) mf->mls = 8;
            {
                size_t w = (cParams->windowLog > 0) ? ((size_t)1 << cParams->windowLog) : ZSTD_GPU_WINDOW_MAX;
                if (w > ZSTD_GPU_WINDOW_MAX) w = ZSTD_GPU_WINDOW_MAX;
                mf->windowSize = (unsigned)w;
            }
            mf->h_blockFd = -1;
            if (remote_attach(mf, fd) < 0) { free(mf); close(fd); return ERROR(GPU_serverUnreachable); }
            *outMF = mf;
        }
        return 0;
    }
}

size_t ZSTD_gpuMfRemote_chunkBegin(ZSTD_GpuMatchFinder* gpuMF,
                                   void const* src, size_t srcSize)
{
    if (!gpuMF || !src) return ERROR(GPU_invalidParameter);   /* mirrors the local ZSTD_gpuChunk_begin */
    if (gpuMF->remoteFd < 0) return ERROR(GPU_invalidParameter);
    if (srcSize > ZSRV_MAX_PAYLOAD) return ERROR(GPU_blockTooLarge);
    {
        long long code = 0;
        uint32_t replyTag;
#ifdef ZSRV_HAVE_MEMFD
        if (remote_shm_wanted((uint64_t)srcSize)) {
            /* G43 phase 3d : a registered feed-ring buffer is handed over
             * as-is : the daemon mmaps the reader's own pages. A chunk always
             * starts at offset 0 of its ring slot, so no CAP_SHM_OFF needed
             * here ; anything else (non-ring src, borrow gated off, lookup
             * miss) keeps the phase-3b copy path. */
            size_t ringOff = 0;
            int const ringFd = g_borrowOn ? ZSTD_gpuRing_lookup(src, (size_t)srcSize, &ringOff) : -1;
            if (ringFd >= 0 && ringOff == 0) {
                if (remote_send_shm_borrow(gpuMF->remoteFd, ZSRV_TAG_MF_CHUNK_BEGIN_SHM,
                                           ringFd, 0, (uint64_t)srcSize))
                    return ERROR(GPU_serverUnreachable);
                replyTag = remote_recv(gpuMF->remoteFd, &code);
                return remote_map_reply(replyTag, code);
            }
            if (remote_send_shm(gpuMF->remoteFd, ZSRV_TAG_MF_CHUNK_BEGIN_SHM,
                                src, (uint64_t)srcSize))
                return ERROR(GPU_serverUnreachable);
            replyTag = remote_recv(gpuMF->remoteFd, &code);
            return remote_map_reply(replyTag, code);
        }
#endif
        {
            unsigned char* const msg = remote_buf(&g_req, &g_reqCap, sizeof(uint64_t) + srcSize);
            uint64_t const n = (uint64_t)srcSize;
            size_t err;
            if (!msg) return ERROR(GPU_allocationFailed);
            memcpy(msg, &n, sizeof(n));
            if (srcSize) memcpy(msg + sizeof(n), src, srcSize);
            err = remote_request(gpuMF->remoteFd, ZSRV_TAG_MF_CHUNK_BEGIN, msg, sizeof(n) + srcSize);
            return err;
        }
    }
}

size_t ZSTD_gpuMfRemote_nextBlock(ZSTD_GpuMatchFinder* gpuMF,
                                  ZSTD_GpuSequence* dst, size_t dstCapacity)
{
    if (!gpuMF || !dst) return ERROR(GPU_invalidParameter);
    if (gpuMF->remoteFd < 0) return ERROR(GPU_invalidParameter);
    if (remote_send(gpuMF->remoteFd, ZSRV_TAG_MF_NEXT_BLOCK, NULL, 0))
        return ERROR(GPU_serverUnreachable);
    return remote_recv_seqs(gpuMF->remoteFd, dst, dstCapacity);
}

size_t ZSTD_gpuMfRemote_block(ZSTD_GpuMatchFinder* gpuMF,
                              ZSTD_GpuSequence* dst, size_t dstCapacity,
                              void const* src, size_t srcSize)
{
    if (!gpuMF || !src) return ERROR(GPU_invalidParameter);
    if (gpuMF->remoteFd < 0) return ERROR(GPU_invalidParameter);
    if (srcSize < 4) return 0;   /* mirrors the local ZSTD_compressBlock_gpu */
    if (srcSize > ZSRV_MAX_PAYLOAD) return ERROR(GPU_blockTooLarge);
    {
#ifdef ZSRV_HAVE_MEMFD
        if (remote_shm_wanted((uint64_t)srcSize)) {
            /* G43 phase 3d : sync-path blocks live INSIDE ring slots at a
             * non-zero offset ; borrowing needs the daemon's ZSRV_CAP_SHM_OFF
             * (16-byte payload). Offset 0 borrows against any SHM daemon ;
             * everything else keeps the copy path. */
            size_t ringOff = 0;
            int const ringFd = g_borrowOn ? ZSTD_gpuRing_lookup(src, (size_t)srcSize, &ringOff) : -1;
            if (ringFd >= 0 && (ringOff == 0 || (g_caps & ZSRV_CAP_SHM_OFF) != 0)) {
                if (remote_send_shm_borrow(gpuMF->remoteFd, ZSRV_TAG_MF_BLOCK_SHM,
                                           ringFd, ringOff, (uint64_t)srcSize))
                    return ERROR(GPU_serverUnreachable);
                return remote_recv_seqs(gpuMF->remoteFd, dst, dstCapacity);
            }
            if (remote_send_shm(gpuMF->remoteFd, ZSRV_TAG_MF_BLOCK_SHM,
                                src, (uint64_t)srcSize))
                return ERROR(GPU_serverUnreachable);
            return remote_recv_seqs(gpuMF->remoteFd, dst, dstCapacity);
        }
#endif
        {
            unsigned char* const msg = remote_buf(&g_req, &g_reqCap, sizeof(uint64_t) + srcSize);
            uint64_t const n = (uint64_t)srcSize;
            if (!msg) return ERROR(GPU_allocationFailed);
            memcpy(msg, &n, sizeof(n));
            memcpy(msg + sizeof(n), src, srcSize);
            if (remote_send(gpuMF->remoteFd, ZSRV_TAG_MF_BLOCK, msg, sizeof(n) + srcSize))
                return ERROR(GPU_serverUnreachable);
            return remote_recv_seqs(gpuMF->remoteFd, dst, dstCapacity);
        }
    }
}

size_t ZSTD_gpuMfRemote_reset(ZSTD_GpuMatchFinder* gpuMF)
{
    if (!gpuMF) return 0;   /* mirrors the local ZSTD_resetGpuMatchFinder */
    if (gpuMF->remoteFd < 0) return ERROR(GPU_invalidParameter);
    gpuMF->dictLoaded = 0;   /* G45 : a fresh frame may carry a new dict */
    return remote_request(gpuMF->remoteFd, ZSRV_TAG_MF_RESET, NULL, 0);
}

/*!
 * ZSTD_gpuMfRemote_loadDict() :
 * G45 : on-device dictionary residency (client side). The daemon caches
 * the content of the last MF_DICT it accepted, for the daemon's lifetime
 * (MF_CREATE's reuse-reset and MF_RESET deliberately do NOT clear it -
 * that is the residency). This process proves its dict content is
 * unchanged by comparing the injectable tail against its own cache (exact
 * memcmp) and then asks the daemon to re-inject from its cache instead of
 * transferring the bytes again : ZSRV_TAG_MF_DICT_REUSE. The CLI creates a
 * fresh CCtx - and thus a fresh session - per file, so with one dict file
 * and N inputs this is the normal path after the first file. Any daemon
 * answer other than OK (restart, another client's dict in the cache) is
 * ZSRV_ENODICT or a transfer error : fall back to the full MF_DICT send,
 * which refreshes both caches. One static cache, mirroring this file's
 * existing single-session statics (G8's one-MF model).
 */
static void*    g_dictCacheBuf  = NULL;
static size_t   g_dictCacheSize = 0;
static uint64_t g_dictCacheFpLo = 0;
static uint64_t g_dictCacheFpHi = 0;

size_t ZSTD_gpuMfRemote_loadDict(ZSTD_GpuMatchFinder* gpuMF, const void* dictSrc, size_t dictSize)
{
    if (!gpuMF) return 0;
    if (gpuMF->remoteFd < 0) return ERROR(GPU_invalidParameter);
    if (gpuMF->dictLoaded) return 0;
    if (dictSrc == NULL || dictSize == 0) { gpuMF->dictLoaded = 1; return 0; }
    if ((g_caps & ZSRV_CAP_DICT) == 0) {
        /* Pre-G45 daemon : the remote frames stay dict-unaware (today's
         * behaviour - valid frames, no dict matches) and the run is told
         * once why. Local --gpu frames WITH a dict would differ, so a
         * mixed old-daemon/new-library setup loses the daemon==local
         * identity for dict frames only ; both sides ship together. */
        static int noDictWarned = 0;
        if (!noDictWarned) {
            fprintf(stderr, "zstd: GPU server does not advertise ZSRV_CAP_DICT ; "
                            "remote frames will not use the dictionary.\n");
            noDictWarned = 1;
        }
        gpuMF->dictLoaded = 1;
        return 0;
    }
    {
        size_t const inject = (dictSize < (size_t)gpuMF->windowSize)
                            ? dictSize : (size_t)gpuMF->windowSize;
        const char* const tail = (const char*)dictSrc + (dictSize - inject);
        uint64_t fpLo = 0, fpHi = 0;
        {   uint64_t b = 0; size_t const n = inject < 8 ? inject : 8; memcpy(&b, tail, n); fpLo = b; }
        {   uint64_t b = 0; size_t const n = inject < 8 ? inject : 8;
            memcpy(&b, tail + inject - n, n); fpHi = b; }
        if (g_dictCacheBuf != NULL && g_dictCacheSize == inject
            && g_dictCacheFpLo == fpLo && g_dictCacheFpHi == fpHi
            && memcmp(g_dictCacheBuf, tail, inject) == 0) {
            /* The tail provably equals what we last sent and the daemon's
             * cache should hold it : ask for re-injection, no transfer. */
            uint64_t const req[3] = { (uint64_t)inject, fpLo, fpHi };
            if (remote_request(gpuMF->remoteFd, ZSRV_TAG_MF_DICT_REUSE, req, sizeof(req)) == 0) {
                gpuMF->dictLoaded = 1;
                return 0;
            }
            /* ZSRV_ENODICT / transport error : fall through to the full send. */
        }
        {
            char* const buf = (char*)malloc(inject + sizeof(uint64_t));
            uint64_t const sz = (uint64_t)inject;
            size_t err;
            if (buf == NULL) return ERROR(GPU_allocationFailed);
            memcpy(buf, &sz, sizeof(sz));
            memcpy(buf + sizeof(uint64_t), tail, inject);
            err = remote_request(gpuMF->remoteFd, ZSRV_TAG_MF_DICT, buf, inject + sizeof(uint64_t));
            free(buf);
            if (ZSTD_isError(err)) return err;
            /* Refresh the cache (a failed refresh is not fatal : the next
             * frame's memcmp just misses and it sends in full again). */
            {   void* const nb = realloc(g_dictCacheBuf, inject ? inject : 1);
                if (nb != NULL) {
                    if (inject) memcpy(nb, tail, inject);
                    g_dictCacheBuf  = nb;
                    g_dictCacheSize = inject;
                    g_dictCacheFpLo = fpLo;
                    g_dictCacheFpHi = fpHi;
                }
            }
            gpuMF->dictLoaded = 1;
            return 0;
        }
    }
}

void ZSTD_gpuMfRemote_release(ZSTD_GpuMatchFinder* gpuMF)
{
    if (!gpuMF) return;
    if (gpuMF->remotePipe) {
        remote_detach(gpuMF->remotePipe);
        gpuMF->remotePipe = NULL;
    }
    if (gpuMF->remoteFd >= 0) {
        /* Best effort : the reply is not read. The daemon releases the
         * match finder on disconnect as well, so a daemon that died
         * mid-session cannot leak it, and a failed MF_FREE is harmless. */
        (void)remote_send(gpuMF->remoteFd, ZSRV_TAG_MF_FREE, NULL, 0);
        close(gpuMF->remoteFd);
        gpuMF->remoteFd = -1;
    }
    free(gpuMF);
}
