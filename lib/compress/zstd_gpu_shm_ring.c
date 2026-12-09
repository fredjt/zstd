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
 * zstd_gpu_shm_ring.c - G43 phase 3d : memfd-backed feed-ring buffers.
 *
 * The CLI's --gpu driver feeds compression from a ring of prefetch buffers
 * (programs/fileio.c, FIO_FeedPrefetcher). Phase 3b moved chunk payloads
 * off the socket by copying each chunk into a FRESH memfd and passing that
 * fd over SCM_RIGHTS - one 8 MB memcpy per chunk still on the critical
 * path. This module lets the ring allocate its buffers as memfd-backed
 * mappings and registers them here, so the remote transport
 * (zstd_gpu_mf_remote.c) can hand the daemon the ring's OWN pages :
 * the chunk then crosses to the daemon as a 32-byte message with an fd
 * attached, and the daemon mmaps what the reader thread already filled.
 * True end-to-end zero-copy for the daemon-served path.
 *
 * Design :
 * - ZSTD_gpuRing_alloc() creates one memfd per buffer (MFD_CLOEXEC),
 *   ftruncates it to cap, mmaps it PROT_READ|PROT_WRITE MAP_SHARED, and
 *   registers {base, len, fd}. The reader thread keeps fread()-ing into
 *   the mapping exactly like a malloc'd buffer ; the bytes land in the
 *   memfd's page cache, which the daemon sees through its own mapping of
 *   the same fd (the page cache is the single source of truth ; no msync
 *   needed for same-host visibility on Linux).
 * - ZSTD_gpuRing_lookup() maps a source pointer back to its memfd and the
 *   offset inside it, so the transport can borrow the fd. It is called
 *   once per chunk / block on the shm path only.
 * - ZSTD_gpuRing_release() unregisters + munmaps + closes one buffer.
 *
 * Threading : alloc / release / lookup are called from the thread that
 * drives compression (the CLI's main thread ; the ring's reader thread
 * never touches the registry), and the GPU path is single-threaded per
 * process anyway (G8 : one match finder). The table is therefore lock-free,
 * like the transport's static request/response buffers.
 *
 * Portability : memfd_create + SCM_RIGHTS are Linux-only. Everywhere else
 * the module compiles to stubs (alloc fails, lookup misses) and callers
 * keep their malloc / copy-path behaviour - same degradation shape as the
 * transport's ZSRV_HAVE_MEMFD gate. Declared in zstd.h with ZSTDLIB_API
 * (GPU POC, like ZSTD_CCtx_setGpuNextInput) so programs/ can link it in
 * every build, CUDA or not.
 */

/* glibc selects the prototypes (syscall, ftruncate, mmap, ...) from the
 * feature-test macros visible at the FIRST header inclusion, and the build
 * system compiles this file under -std=c99/-std=c11 (__STRICT_ANSI__),
 * where glibc hides them all. Ask for the full GNU surface before anything
 * is included ; harmless on the default gnu dialects and on non-Linux
 * targets (the macro is ignored, and the module compiles to stubs there
 * anyway). Guarded so an externally supplied -D_GNU_SOURCE wins. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
# define _GNU_SOURCE 1
#endif

#include "../zstd.h"

#if defined(__linux__)
# include <sys/syscall.h>
# ifdef SYS_memfd_create
#  define ZSRV_RING_MEMFD 1
#  ifndef MFD_CLOEXEC
#   define MFD_CLOEXEC 0x0001U
#  endif
# endif
#endif

#ifdef ZSRV_RING_MEMFD
# include <unistd.h>    /* close */
# include <sys/mman.h>  /* mmap, munmap, MAP_SHARED */
# include <errno.h>
#else
# include <stddef.h>
#endif

/* ---- the registry ---- */

#define ZSRV_RING_MAX 16   /* one CLI ring is <= 4 buffers (FIO_PF_MAXBUF) ;
                            * headroom for repeated start/stop cycles */

typedef struct {
    void*  base;
    size_t len;
    int    fd;
} zsrv_ring_entry_t;

static zsrv_ring_entry_t g_ring[ZSRV_RING_MAX];
static int               g_ringCount = 0;

#ifdef ZSRV_RING_MEMFD

int ZSTD_gpuRing_alloc(size_t cap, void** outBuf)
{
    int mfd;
    void* map;
    if (!outBuf || cap == 0) return -1;
    *outBuf = NULL;
    mfd = (int)syscall(SYS_memfd_create, "zstd-gpu-feed", MFD_CLOEXEC);
    if (mfd < 0) return -1;
    if (ftruncate(mfd, (off_t)cap) != 0) { close(mfd); return -1; }
    map = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    if (map == MAP_FAILED) { close(mfd); return -1; }
    if (g_ringCount < ZSRV_RING_MAX) {
        g_ring[g_ringCount].base = map;
        g_ring[g_ringCount].len  = cap;
        g_ring[g_ringCount].fd   = mfd;
        g_ringCount++;
    } else {
        /* table full : the buffer still works as a plain mapping, it just
         * cannot be looked up (the transport falls back to its copy path).
         * Do not leak the fd in that case - unmap and fail the alloc so
         * the caller mallocs instead. */
        munmap(map, cap);
        close(mfd);
        return -1;
    }
    *outBuf = map;
    return 0;
}

int ZSTD_gpuRing_release(void* buf)
{
    int j;
    if (!buf) return 0;
    for (j = 0; j < g_ringCount; j++) {
        if (g_ring[j].base == buf) {
            const size_t len = g_ring[j].len;
            const int fd = g_ring[j].fd;
            /* compact the table */
            g_ring[j] = g_ring[g_ringCount - 1];
            g_ringCount--;
            munmap(buf, len);
            close(fd);
            return 1;
        }
    }
    return 0;   /* not a ring buffer : the caller frees it itself */
}

int ZSTD_gpuRing_lookup(const void* ptr, size_t length, size_t* outOffset)
{
    int j;
    if (!ptr || !outOffset) return -1;
    for (j = 0; j < g_ringCount; j++) {
        const char* const base = (const char*)g_ring[j].base;
        const char* const p = (const char*)ptr;
        if ((const char*)ptr >= base &&
            p + length <= base + g_ring[j].len) {
            *outOffset = (size_t)(p - base);
            return g_ring[j].fd;
        }
    }
    return -1;
}

#else  /* !ZSRV_RING_MEMFD : stubs ; callers keep malloc / copy paths */

int ZSTD_gpuRing_alloc(size_t cap, void** outBuf)
{
    (void)cap; (void)outBuf;
    return -1;
}

int ZSTD_gpuRing_release(void* buf)
{
    (void)buf;
    return 0;
}

int ZSTD_gpuRing_lookup(const void* ptr, size_t length, size_t* outOffset)
{
    (void)ptr; (void)length; (void)outOffset;
    return -1;
}

#endif
