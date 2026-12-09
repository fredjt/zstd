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
 * gpu_mf_probe - G43 Phase 2a verification tool (the CUDA-free client).
 *
 * Gets REAL match-finding service from the persistent daemon (zstd_gpu_server,
 * which hosts the actual GPU match finder) and dumps the sequences, for
 * comparison against the in-process reference (gpu_mf_local). This binary
 * links no CUDA at all : it cannot pay the context-init floor (G39), which is
 * the whole point of the persistent server.
 *
 * The driving mirrors gpu_mf_local exactly (same parameters, same MF call
 * sequence), so the two sequence dumps must be byte-identical : that is the
 * Phase 2a bit-identity proof at the match-finder level. With expected_dump
 * given, the comparison runs here and the exit status is 0 on PASS.
 *
 * usage : gpu_mf_probe <input> <dump> <chunk|sync> [expected_dump]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>

#include "gpu_server_proto.h"

/* G43 phase 3b : shared-memory chunk payloads (memfd over SCM_RIGHTS), the
 * same transport the library uses. The probe honours the same gates
 * (ZSRV_SHM, ZSRV_SHM_MIN) and only uses the path when the daemon advertised
 * ZSRV_CAP_SHM, so a probe run against an older daemon still works inline. */
#ifdef __linux__
# include <sys/syscall.h>
# ifdef SYS_memfd_create
#  define ZSRV_HAVE_MEMFD 1
#  ifndef MFD_CLOEXEC
#   define MFD_CLOEXEC 0x0001U
#  endif
# endif
#endif

static double gpu_mf_probe_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ---- minimal socket io ---- */

static int gpu_mf_probe_write_full(int fd, const void* data, size_t n)
{
    const unsigned char* p = (const unsigned char*)data;
    while (n > 0) {
        ssize_t const w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int gpu_mf_probe_read_full(int fd, void* buf, size_t n)
{
    unsigned char* p = (unsigned char*)buf;
    while (n > 0) {
        ssize_t const r = read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;   /* EOF */
        p += (size_t)r;
        n -= (size_t)r;
    }
    return 0;
}

static int gpu_mf_probe_send(int fd, uint32_t tag, const void* payload,
                             uint64_t length)
{
    zsrv_msg_t h;
    h.magic = ZSRV_MAGIC;
    h.version = ZSRV_PROTO_VERSION;
    h.tag = tag;
    h.reserved = 0;
    h.length = length;
    if (gpu_mf_probe_write_full(fd, &h, sizeof(h))) return -1;
    if (length > 0 && gpu_mf_probe_write_full(fd, payload, (size_t)length))
        return -1;
    return 0;
}

/* Read one response. Returns its tag, or 0 on error/EOF. On ZSRV_TAG_ERR the
 * i64 code is stored through *errCode. The payload (if any) is left in a
 * static buffer reachable via gpu_mf_probe_resp(). */
static unsigned char* g_respPayload = NULL;
static size_t         g_respCap = 0;
static size_t         g_respLen = 0;   /* G43 phase 3b : payload length of the last recv */

static uint32_t gpu_mf_probe_recv(int fd, long long* errCode)
{
    zsrv_msg_t h;
    if (gpu_mf_probe_read_full(fd, &h, sizeof(h))) return 0;
    if (h.magic != ZSRV_MAGIC || h.version != ZSRV_PROTO_VERSION) return 0;
    if (h.length > g_respCap) {
        free(g_respPayload);
        g_respPayload = (unsigned char*)malloc((size_t)h.length);
        if (!g_respPayload) return 0;
        g_respCap = (size_t)h.length;
    }
    g_respLen = 0;
    if (h.length > 0 &&
        gpu_mf_probe_read_full(fd, g_respPayload, (size_t)h.length))
        return 0;
    g_respLen = (size_t)h.length;
    if (errCode) *errCode = 0;
    /* PONG carries the warm-kernel result and ERR the error code in the
     * first 8 payload bytes; both are reported through the out-param. */
    if ((h.tag == ZSRV_TAG_ERR || h.tag == ZSRV_TAG_PONG) && h.length >= 8) {
        int64_t code;
        memcpy(&code, g_respPayload, 8);
        if (errCode) *errCode = (long long)code;
    }
    return h.tag;
}

static const unsigned char* gpu_mf_probe_resp(void) { return g_respPayload; }

/* G43 phase 3b : capability bitmask from the MF_CREATE OK reply (an older
 * daemon replies with an empty OK -> caps 0). */
static uint64_t g_caps = 0;

#ifdef ZSRV_HAVE_MEMFD
/* G43 phase 3b : use the shm path for a payload of this length ? Same gates
 * as the library transport (client env + daemon-advertised capability). */
static int gpu_mf_probe_shm_wanted(uint64_t length)
{
    char const* const e = getenv("ZSRV_SHM");
    uint64_t min = ZSRV_SHM_MIN_DEFAULT;
    char const* const m = getenv("ZSRV_SHM_MIN");
    if (e != NULL && e[0] == '0') return 0;
    if (m != NULL && m[0] != '\0') {
        char* end = NULL;
        unsigned long long const v = strtoull(m, &end, 10);
        if (end != m) min = (uint64_t)v;
    }
    return (g_caps & ZSRV_CAP_SHM) != 0 && length >= min;
}

/* One sendmsg : [header][u64 length] + the memfd over SCM_RIGHTS. */
static int gpu_mf_probe_send_shm(int fd, uint32_t tag, const void* data, uint64_t length)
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
    h.magic = ZSRV_MAGIC; h.version = ZSRV_PROTO_VERSION; h.tag = tag;
    h.length = sizeof(uint64_t);
    memset(&mh, 0, sizeof(mh));
    iov[0].iov_base = &h;      iov[0].iov_len = sizeof(h);
    iov[1].iov_base = (void*)&length; iov[1].iov_len = sizeof(length);
    mh.msg_iov = iov; mh.msg_iovlen = 2;
    mh.msg_control = cbuf; mh.msg_controllen = sizeof(cbuf);
    cm = CMSG_FIRSTHDR(&mh);
    cm->cmsg_level = SOL_SOCKET; cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &mfd, sizeof(mfd));
    w = sendmsg(fd, &mh, MSG_NOSIGNAL);
    close(mfd);
    if (w != (ssize_t)(sizeof(h) + sizeof(length))) return -1;
    return 0;
}
#endif

/* ---- dump comparison ---- */

static int gpu_mf_probe_cmp_u64(FILE* f, uint64_t* out)
{
    if (fread(out, sizeof(*out), 1, f) != 1)
        return feof(f) ? 0 : -1;   /* 0 = clean EOF, -1 = error */
    return 1;
}

/* Returns 0 on PASS, 1 on MISMATCH, -1 on read error. */
static int gpu_mf_probe_compare(const char* gotPath, const char* wantPath)
{
    FILE* const got  = fopen(gotPath, "rb");
    FILE* const want = fopen(wantPath, "rb");
    int result = -1;
    uint64_t nBlocks = 0;
    if (!got || !want) {
        fprintf(stderr, "gpu_mf_probe: cannot open dumps for comparison\n");
        goto done;
    }
    {
        uint64_t m1, m2, v1, v2;
        if (fread(&m1, 8, 1, got) != 1 || fread(&m2, 8, 1, want) != 1 ||
            fread(&v1, 8, 1, got) != 1 || fread(&v2, 8, 1, want) != 1) {
            fprintf(stderr, "gpu_mf_probe: dump header read failed\n");
            goto done;
        }
        if (m1 != m2 || v1 != v2) {
            fprintf(stderr, "gpu_mf_probe: MISMATCH: dump header "
                    "(%016llx/%llu vs %016llx/%llu)\n",
                    (unsigned long long)m1, (unsigned long long)v1,
                    (unsigned long long)m2, (unsigned long long)v2);
            result = 1;
            goto done;
        }
    }
    for (;;) {
        uint64_t n1 = 0, n2 = 0;
        int const r1 = gpu_mf_probe_cmp_u64(got, &n1);
        int const r2 = gpu_mf_probe_cmp_u64(want, &n2);
        if (r1 < 0 || r2 < 0) {
            fprintf(stderr, "gpu_mf_probe: dump read error at block %llu\n",
                    (unsigned long long)nBlocks);
            goto done;
        }
        if (r1 == 0 && r2 == 0) { result = 0; break; }   /* both at EOF : PASS */
        if (r1 == 0 || r2 == 0 || n1 != n2) {
            fprintf(stderr, "gpu_mf_probe: MISMATCH at block %llu : "
                    "%llu vs %llu sequences (or dump length)\n",
                    (unsigned long long)nBlocks,
                    (unsigned long long)n1, (unsigned long long)n2);
            result = 1;
            goto done;
        }
        {
            unsigned char *b1 = (unsigned char*)malloc(n1 ? (size_t)n1 * 12 : 1);
            unsigned char *b2 = (unsigned char*)malloc(n1 ? (size_t)n1 * 12 : 1);
            if (!b1 || !b2 ||
                fread(b1, 12, (size_t)n1, got) != n1 ||
                fread(b2, 12, (size_t)n1, want) != n1) {
                fprintf(stderr, "gpu_mf_probe: sequence read error at block %llu\n",
                        (unsigned long long)nBlocks);
                free(b1); free(b2);
                goto done;
            }
            if (memcmp(b1, b2, (size_t)n1 * 12) != 0) {
                size_t i;
                for (i = 0; i < n1; i++)
                    if (memcmp(b1 + i * 12, b2 + i * 12, 12) != 0) break;
                fprintf(stderr, "gpu_mf_probe: MISMATCH at block %llu, "
                        "sequence %llu : daemon (%u,%u,%u) vs local (%u,%u,%u)\n",
                        (unsigned long long)nBlocks, (unsigned long long)i,
                        ((uint32_t*)b1)[i*3+0], ((uint32_t*)b1)[i*3+1], ((uint32_t*)b1)[i*3+2],
                        ((uint32_t*)b2)[i*3+0], ((uint32_t*)b2)[i*3+1], ((uint32_t*)b2)[i*3+2]);
                free(b1); free(b2);
                result = 1;
                goto done;
            }
            free(b1); free(b2);
        }
        nBlocks++;
    }
done:
    if (got) fclose(got);
    if (want) fclose(want);
    if (result == 0)
        printf("gpu_mf_probe: PASS - daemon sequences bit-identical to the "
               "in-process reference (%llu blocks)\n",
               (unsigned long long)nBlocks);
    return result;
}

int main(int argc, char** argv)
{
    if (argc < 4 || argc > 5 ||
        (strcmp(argv[3], "chunk") != 0 && strcmp(argv[3], "sync") != 0)) {
        fprintf(stderr,
                "usage: %s <input> <dump> <chunk|sync> [expected_dump]\n"
                "  gets match-finding service from the persistent daemon "
                "(no local CUDA) and dumps the sequences.\n", argv[0]);
        return 2;
    }
    const char* const inputPath = argv[1];
    const char* const dumpPath  = argv[2];
    int const sync = (strcmp(argv[3], "sync") == 0);
    const char* const expectedPath = (argc == 5) ? argv[4] : NULL;

    char const* sockPath = getenv("ZSTD_GPU_SERVER_SOCK");
    if (sockPath == NULL || *sockPath == '\0')
        sockPath = ZSRV_SOCK_DEFAULT;

    /* Read the input. */
    FILE* const fin = fopen(inputPath, "rb");
    if (!fin) {
        fprintf(stderr, "gpu_mf_probe: cannot open %s\n", inputPath);
        return 1;
    }
    unsigned char* buf = NULL;
    size_t N = 0, cap = 0;
    for (;;) {
        if (N == cap) {
            cap = cap ? cap * 2 : (size_t)1 << 20;
            unsigned char* const nb = (unsigned char*)realloc(buf, cap);
            if (!nb) { free(buf); fclose(fin);
                       fprintf(stderr, "gpu_mf_probe: out of memory\n"); return 1; }
            buf = nb;
        }
        size_t const r = fread(buf + N, 1, cap - N, fin);
        N += r;
        if (r == 0) break;
    }
    fclose(fin);

    /* Connect. */
    double const t0 = gpu_mf_probe_now_ms();
    int const s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) { perror("gpu_mf_probe: socket"); free(buf); return 1; }
    {
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        strncpy(addr.sun_path, sockPath, sizeof(addr.sun_path) - 1);
        if (connect(s, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
            fprintf(stderr, "gpu_mf_probe: cannot connect to the daemon at %s "
                    "(start zstd_gpu_server first)\n", sockPath);
            close(s); free(buf);
            return 1;
        }
    }

    /* PING : proves the warm context serves (Phase 1 behaviour, now binary). */
    long long kernelResult = 0;
    if (gpu_mf_probe_send(s, ZSRV_TAG_PING, NULL, 0)) {
        fprintf(stderr, "gpu_mf_probe: PING send failed\n");
        close(s); free(buf); return 1;
    }
    uint32_t const tag = gpu_mf_probe_recv(s, &kernelResult);
    double const pingMs = gpu_mf_probe_now_ms() - t0;
    if (tag != ZSRV_TAG_PONG) {
        fprintf(stderr, "gpu_mf_probe: no PONG from the daemon\n");
        close(s); free(buf); return 1;
    }

    /* MF_CREATE with the protocol-default parameters. */
    {
        uint32_t params[6];
        uint64_t srcHint;
        unsigned char payload[6 * sizeof(uint32_t) + sizeof(uint64_t)];
        params[0] = ZSRV_DEF_HASHLOG;
        params[1] = ZSRV_DEF_CHAINLOG;
        params[2] = ZSRV_DEF_SEARCHLOG;
        params[3] = ZSRV_DEF_MINMATCH;
        params[4] = ZSRV_DEF_STRATEGY;
        params[5] = ZSRV_DEF_WINDOWLOG;
        srcHint = ZSRV_MF_SRC_SIZE_HINT;
        memcpy(payload, params, sizeof(params));
        memcpy(payload + sizeof(params), &srcHint, sizeof(srcHint));
        if (gpu_mf_probe_send(s, ZSRV_TAG_MF_CREATE, payload, sizeof(payload))) {
            fprintf(stderr, "gpu_mf_probe: MF_CREATE send failed\n");
            close(s); free(buf); return 1;
        }
        long long code = 0;
        uint32_t const t = gpu_mf_probe_recv(s, &code);
        if (t != ZSRV_TAG_OK) {
            fprintf(stderr, "gpu_mf_probe: MF_CREATE failed (code %lld)\n", code);
            close(s); free(buf); return 1;
        }
        /* G43 phase 3b : the OK payload (when present) is the daemon's
         * capability bitmask. */
        g_caps = 0;
        if (g_respLen >= sizeof(uint64_t)) memcpy(&g_caps, g_respPayload, sizeof(g_caps));
    }

    FILE* const dump = fopen(dumpPath, "wb");
    if (!dump) {
        perror("gpu_mf_probe: dump");
        close(s); free(buf); return 1;
    }
    {
        uint64_t const dm = ZSRV_DUMP_MAGIC;
        uint64_t const dv = ZSRV_DUMP_VERSION;
        fwrite(&dm, sizeof(dm), 1, dump);
        fwrite(&dv, sizeof(dv), 1, dump);
    }

    uint64_t totalSeqs = 0;
    uint64_t nBlocks = 0;
    int failed = 0;
    unsigned usedShm = 0;   /* G43 phase 3b : messages that rode the memfd path */
    double const t1 = gpu_mf_probe_now_ms();

    if (sync) {
        for (size_t off = 0; off < N;
             off += (size_t)ZSRV_MF_SRC_SIZE_HINT) {
            size_t const sz = (N - off < (size_t)ZSRV_MF_SRC_SIZE_HINT)
                            ? (N - off) : (size_t)ZSRV_MF_SRC_SIZE_HINT;
#ifdef ZSRV_HAVE_MEMFD
            if (gpu_mf_probe_shm_wanted((uint64_t)sz)) {
                if (gpu_mf_probe_send_shm(s, ZSRV_TAG_MF_BLOCK_SHM, buf + off, (uint64_t)sz)) {
                    fprintf(stderr, "gpu_mf_probe: MF_BLOCK_SHM send failed\n");
                    failed = 1; break;
                }
                usedShm++;
            } else
#endif
            {
                unsigned char* const msg = (unsigned char*)malloc(8 + sz);
                if (!msg) { failed = 1; break; }
                uint64_t const sz64 = (uint64_t)sz;
                memcpy(msg, &sz64, 8);
                memcpy(msg + 8, buf + off, sz);
                if (gpu_mf_probe_send(s, ZSRV_TAG_MF_BLOCK, msg, 8 + sz)) {
                    free(msg); failed = 1; break;
                }
                free(msg);
            }
            long long code = 0;
            uint32_t const t = gpu_mf_probe_recv(s, &code);
            if (t != ZSRV_TAG_SEQS) {
                fprintf(stderr, "gpu_mf_probe: MF_BLOCK %llu failed (code %lld)\n",
                        (unsigned long long)nBlocks, code);
                failed = 1; break;
            }
            uint64_t nb;
            memcpy(&nb, gpu_mf_probe_resp(), 8);
            if (fwrite(&nb, sizeof(nb), 1, dump) != 1 ||
                (nb > 0 && fwrite(gpu_mf_probe_resp() + 8, 12, (size_t)nb, dump) != nb)) {
                failed = 1; break;
            }
            totalSeqs += nb;
            nBlocks++;
        }
    } else {
        /* MF_CHUNK_BEGIN : the whole input in one message (the one-shot
         * frame-chunk shape; the streaming shape sends one per frame chunk).
         * G43 phase 3b : above the shm threshold the bytes ride in a memfd
         * passed over SCM_RIGHTS instead of the socket payload. */
        {
            int sentShm = 0;
            unsigned char* const msg = (unsigned char*)malloc(8 + N);
            if (!msg) { failed = 1; }
            else {
                uint64_t const n64 = (uint64_t)N;
#ifdef ZSRV_HAVE_MEMFD
                if (gpu_mf_probe_shm_wanted((uint64_t)N)) {
                    if (gpu_mf_probe_send_shm(s, ZSRV_TAG_MF_CHUNK_BEGIN_SHM, buf, (uint64_t)N)) {
                        fprintf(stderr, "gpu_mf_probe: MF_CHUNK_BEGIN_SHM send failed\n");
                        failed = 1;
                    } else sentShm = 1;
                } else
#endif
                {
                    memcpy(msg, &n64, 8);
                    if (N > 0) memcpy(msg + 8, buf, N);
                    if (gpu_mf_probe_send(s, ZSRV_TAG_MF_CHUNK_BEGIN, msg, 8 + N))
                        failed = 1;
                }
                free(msg);
                if (sentShm) usedShm++;
                if (!failed) {
                    long long code = 0;
                    uint32_t const t = gpu_mf_probe_recv(s, &code);
                    if (t != ZSRV_TAG_OK) {
                        fprintf(stderr, "gpu_mf_probe: MF_CHUNK_BEGIN failed "
                                "(code %lld)\n", code);
                        failed = 1;
                    }
                }
            }
        }
        if (!failed) {
            uint64_t const nB =
                (uint64_t)((N + (size_t)ZSRV_MF_SRC_SIZE_HINT - 1) /
                           (size_t)ZSRV_MF_SRC_SIZE_HINT);
            for (uint64_t b = 0; b < nB && !failed; b++) {
                if (gpu_mf_probe_send(s, ZSRV_TAG_MF_NEXT_BLOCK, NULL, 0)) {
                    failed = 1; break;
                }
                long long code = 0;
                uint32_t const t = gpu_mf_probe_recv(s, &code);
                if (t != ZSRV_TAG_SEQS) {
                    fprintf(stderr, "gpu_mf_probe: MF_NEXT_BLOCK %llu failed "
                            "(code %lld)\n", (unsigned long long)b, code);
                    failed = 1; break;
                }
                uint64_t nb;
                memcpy(&nb, gpu_mf_probe_resp(), 8);
                if (fwrite(&nb, sizeof(nb), 1, dump) != 1 ||
                    (nb > 0 && fwrite(gpu_mf_probe_resp() + 8, 12, (size_t)nb, dump) != nb)) {
                    failed = 1; break;
                }
                totalSeqs += nb;
                nBlocks++;
            }
        }
    }

    double const sessionMs = gpu_mf_probe_now_ms() - t1;

    /* MF_FREE releases the daemon's match finder for the next client. */
    if (!failed)
        (void)gpu_mf_probe_send(s, ZSRV_TAG_MF_FREE, NULL, 0);
    close(s);
    free(buf);
    fclose(dump);
    if (failed) return 1;

    printf("gpu_mf_probe: %s -> %s : %llu blocks, %llu sequences, "
           "daemon ping %.3f ms (kernel %lld), session %.1f ms (%s mode, "
           "%u shm messages), CUDA calls in this process: 0\n",
           inputPath, dumpPath,
           (unsigned long long)nBlocks, (unsigned long long)totalSeqs,
           pingMs, kernelResult, sessionMs, sync ? "sync" : "chunk", usedShm);

    if (expectedPath) {
        int const r = gpu_mf_probe_compare(dumpPath, expectedPath);
        if (r != 0) return r;
    }
    return 0;
}
