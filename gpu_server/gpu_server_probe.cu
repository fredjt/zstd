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
 * gpu_server_probe - G43 Phase 1 PoC client (context-init floor measurement).
 *
 * Measures the persistent-server benefit: a client that gets its GPU service
 * from a warm daemon (round-trip ~0) instead of paying the ~95 ms per-process
 * context-init floor (G39).
 *
 *   1. Connect to the daemon, send PING, read PONG. No local CUDA call. Time it.
 *   2. Then initialize a cold CUDA context in this process - exactly what a
 *      client without a daemon must pay. Time it.
 *   3. Print both and the saving.
 *
 * This probe links CUDA only to measure the cold-init baseline; a production
 * daemon-backed client (gpu_mf_probe) links no CUDA at all on the warm path.
 *
 * Protocol : binary framed messages (gpu_server_proto.h, G43 Phase 2a).
 * The socket path defaults to /tmp/zstd_gpu_server.sock; override it with
 * ZSTD_GPU_SERVER_SOCK. Pass --shutdown to ask a running daemon to exit.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <cuda_runtime.h>

#include "gpu_server_proto.h"

static double gpu_probe_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int gpu_probe_connect(char const* sock_path)
{
    int const s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    if (connect(s, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(s);
        return -1;
    }
    return s;
}

static int gpu_probe_send(int s, uint32_t tag)
{
    zsrv_msg_t h;
    h.magic = ZSRV_MAGIC;
    h.version = ZSRV_PROTO_VERSION;
    h.tag = tag;
    h.reserved = 0;
    h.length = 0;
    return write(s, &h, sizeof(h)) == (ssize_t)sizeof(h) ? 0 : -1;
}

int main(int argc, char** argv)
{
    char const* sock_path = getenv("ZSTD_GPU_SERVER_SOCK");
    if (sock_path == NULL || *sock_path == '\0')
        sock_path = ZSRV_SOCK_DEFAULT;

    if (argc > 1 && strcmp(argv[1], "--shutdown") == 0) {
        int const s = gpu_probe_connect(sock_path);
        if (s < 0) {
            fprintf(stderr, "gpu_server_probe: cannot connect to %s\n", sock_path);
            return 1;
        }
        if (gpu_probe_send(s, ZSRV_TAG_SHUTDOWN) == 0) {
            char resp[64];
            ssize_t const r = read(s, resp, sizeof(resp));
            (void)r;
        }
        close(s);
        printf("gpu_server_probe: shutdown requested\n");
        return 0;
    }

    /* (1) Warm path : connect to the daemon and get GPU service. No local CUDA. */
    double const t0 = gpu_probe_now_ms();
    int s = gpu_probe_connect(sock_path);
    if (s < 0) {
        fprintf(stderr,
                "gpu_server_probe: cannot connect to the daemon at %s "
                "(start zstd_gpu_server first)\n", sock_path);
        return 1;
    }
    long long kernelResult = -1;
    if (gpu_probe_send(s, ZSRV_TAG_PING) == 0) {
        zsrv_msg_t h;
        if (read(s, &h, sizeof(h)) == (ssize_t)sizeof(h) &&
            h.magic == ZSRV_MAGIC && h.tag == ZSRV_TAG_PONG && h.length >= 8) {
            unsigned char payload[8];
            if (read(s, payload, sizeof(payload)) == (ssize_t)sizeof(payload))
                memcpy(&kernelResult, payload, 8);
        }
    }
    close(s);
    double const t1 = gpu_probe_now_ms();

    if (kernelResult < 0) {
        fprintf(stderr, "gpu_server_probe: no valid PONG from the daemon\n");
        return 1;
    }
    printf("warm daemon round-trip      : %8.3f ms\n", t1 - t0);
    printf("daemon warm-kernel result   : %lld\n", kernelResult);

    /* (2) Cold path : initialize a CUDA context in THIS process - the floor a
     *     daemon-less client pays. This is the process's first CUDA call. */
    double const t2 = gpu_probe_now_ms();
    cudaError_t err = cudaFree(0);
    double const t3 = gpu_probe_now_ms();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_server_probe: cold cudaFree(0) failed: %s\n",
                cudaGetErrorString(err));
        return 1;
    }
    printf("cold context init           : %8.3f ms\n", t3 - t2);
    printf("context-init floor removed  : %8.3f ms\n", (t3 - t2) - (t1 - t0));
    return 0;
}
