#!/bin/sh
# Build the G43 persistent-GPU-server daemon and its tools.
#
# Standalone : this is NOT part of the main lib/programs build. It hosts the
# real GPU match finder in a persistent daemon so CUDA-free clients can get
# GPU service without paying the per-process context-init floor (G39). See
# doc/gpu_poc_notes.md section G43. Requires nvcc.
#
# Outputs (in this directory):
#   zstd_gpu_server   the daemon (server + real MF + profiling stubs)
#   gpu_server_probe  Phase 1 context-init floor measurement
#   gpu_mf_local      drives the in-process MF, dumps sequences (reference)
#   gpu_mf_probe      CUDA-free client: drives the daemon's MF, dumps + compares
#
# NOTE : every lib path is quoted individually. The repo lives under a directory
# with a space ("Unsloth Studio"), so the -I arguments must each be a single
# quoted word - building them into one unquoted variable splits on the space.
#
# CMake alternative (same four binaries, opt-in) : configure the build tree
# with -DZSTD_BUILD_GPU_SERVER=ON ; see build/cmake/gpu_server/CMakeLists.txt.
set -e
cd "$(dirname "$0")"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
NVCC=${NVCC:-$CUDA_HOME/bin/nvcc}
if ! command -v "$NVCC" >/dev/null 2>&1; then
    echo "nvcc not found at $NVCC; set CUDA_HOME or NVCC." >&2
    exit 1
fi

# The real match finder lives in lib/compress ; include the lib headers.
LIB="$PWD/../lib"
MF_CUDA="$LIB/compress/zstd_cuda_matchfinder.cu"
ARCH=${ZSRV_CUDA_ARCH:-native}

echo "== daemon (server + real match finder + stubs) =="
# G43 phase 3c : one session thread per connection (pthread), so the daemon
# serves PING / SHUTDOWN / queued MF_CREATEs concurrently.
"$NVCC" -O2 -DZSTD_CUDA -arch="$ARCH" -Xcompiler -pthread \
    "-I$LIB" "-I$LIB/common" "-I$LIB/compress" \
    zstd_gpu_server.cu "$MF_CUDA" gpu_mf_stubs.c \
    -o zstd_gpu_server -lcudart -lpthread

echo "== gpu_server_probe (Phase 1 floor measurement) =="
"$NVCC" -O2 -arch="$ARCH" gpu_server_probe.cu -o gpu_server_probe -lcudart

echo "== gpu_mf_local (in-process reference) =="
"$NVCC" -O2 -DZSTD_CUDA -arch="$ARCH" \
    "-I$LIB" "-I$LIB/common" "-I$LIB/compress" \
    gpu_mf_local.c "$MF_CUDA" gpu_mf_stubs.c \
    -o gpu_mf_local -lcudart

echo "== gpu_mf_probe (CUDA-free client) =="
# Deliberately NO -DZSTD_CUDA and NO cudart : this binary must not be able to
# initialize a CUDA context, proving the client stays CUDA-free.
cc -O2 -I. -o gpu_mf_probe gpu_mf_probe.c

echo "built: zstd_gpu_server gpu_server_probe gpu_mf_local gpu_mf_probe"
