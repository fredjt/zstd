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
 * zstd_gpu_server - persistent GPU server daemon (G43 Phase 1 PoC).
 *
 * Brings the CUDA context up once and keeps it warm, serving requests over a
 * Unix domain socket, so CUDA-free clients can get GPU service without paying
 * the ~95 ms per-process context-init floor (G39).
 *
 * Phase 1 scope: the context plus a trivial kernel, which proves a client can
 * get real GPU work done with no local CUDA. Phase 2 hosts the real match
 * finder (design and phasing: doc/gpu_poc_notes.md, section G43).
 *
 * Protocol (line-based, terminated by '\n'):
 *   client -> "PING\n"       daemon -> "PONG <device> <kernelResult>\n"
 *   client -> "SHUTDOWN\n"   daemon -> "BYE\n"   (the daemon then exits)
 *
 * The socket path defaults to /tmp/zstd_gpu_server.sock and can be overridden
 * with the ZSTD_GPU_SERVER_SOCK environment variable.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <cuda_runtime.h>

#define ZSTD_GPU_SERVER_SOCK_DEFAULT "/tmp/zstd_gpu_server.sock"

/* Trivial kernel : proves the warm context can execute GPU work. */
__global__ void zstd_gpu_server_warm_kernel(int* buf, int n, int value)
{
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = value;
}

/* Run the trivial kernel and return a value read back from the device, or -1.
 * Called once at startup (to warm the kernel module) and once per PING. */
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

/* Read one '\n'-terminated line. Returns its length, or -1 on error. */
static int gpu_server_read_line(int fd, char* out, size_t cap)
{
    size_t len = 0;
    while (len + 1 < cap) {
        char c;
        ssize_t r = read(fd, &c, 1);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;              /* EOF */
        if (c == '\n') break;
        out[len++] = c;
    }
    out[len] = '\0';
    return (int)len;
}

int main(void)
{
    char const* sock_path = getenv("ZSTD_GPU_SERVER_SOCK");
    if (sock_path == NULL || *sock_path == '\0')
        sock_path = ZSTD_GPU_SERVER_SOCK_DEFAULT;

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

    for (;;) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR) continue;
            perror("zstd-gpu-server: accept");
            break;
        }
        char req[128];
        int n = gpu_server_read_line(c, req, sizeof(req));
        if (n > 0) {
            if (strncmp(req, "PING", 4) == 0) {
                long long result = gpu_server_run_warm_kernel();
                char resp[256];
                int rn = snprintf(resp, sizeof(resp), "PONG %s %lld\n", prop.name, result);
                ssize_t w = write(c, resp, rn);
                (void)w;
            } else if (strncmp(req, "SHUTDOWN", 8) == 0) {
                char const* bye = "BYE\n";
                ssize_t w = write(c, bye, strlen(bye));
                (void)w;
                close(c);
                break;
            } else {
                char const* e = "ERR unknown request\n";
                ssize_t w = write(c, e, strlen(e));
                (void)w;
            }
        }
        close(c);
    }

    close(srv);
    unlink(sock_path);
    fprintf(stderr, "zstd-gpu-server: shut down\n");
    return 0;
}
