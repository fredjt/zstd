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
 * gpu_server_probe - G43 Phase 1 PoC client.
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
 * daemon-backed client would not link CUDA at all on the warm path.
 *
 * The socket path defaults to /tmp/zstd_gpu_server.sock; override it with
 * ZSTD_GPU_SERVER_SOCK.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <cuda_runtime.h>

#define ZSTD_GPU_SERVER_SOCK_DEFAULT "/tmp/zstd_gpu_server.sock"

static double gpu_probe_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

int main(void)
{
    char const* sock_path = getenv("ZSTD_GPU_SERVER_SOCK");
    if (sock_path == NULL || *sock_path == '\0')
        sock_path = ZSTD_GPU_SERVER_SOCK_DEFAULT;

    /* (1) Warm path : connect to the daemon and get GPU service. No local CUDA. */
    double const t0 = gpu_probe_now_ms();
    int connected = 0;
    char resp[256];
    resp[0] = '\0';
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s >= 0) {
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
        if (connect(s, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
            connected = 1;
            char const ping[] = "PING\n";
            ssize_t w = write(s, ping, sizeof(ping) - 1);
            (void)w;
            ssize_t r = read(s, resp, sizeof(resp) - 1);
            if (r > 0) resp[r] = '\0';
        }
        close(s);
    }
    double const t1 = gpu_probe_now_ms();

    if (!connected) {
        fprintf(stderr,
                "gpu_server_probe: cannot connect to the daemon at %s "
                "(start zstd_gpu_server first)\n", sock_path);
        return 1;
    }
    printf("warm daemon round-trip      : %8.3f ms\n", t1 - t0);
    printf("daemon response             : %s", resp);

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
