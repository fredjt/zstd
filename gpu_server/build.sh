#!/bin/sh
# Build the G43 Phase 1 persistent-GPU-server PoC.
#
# Standalone : this is NOT part of the main lib/programs build. It exists to
# prove the persistent-server mechanism (a CUDA-free client gets GPU service
# from a warm daemon) before Phase 2 hosts the real match finder. Requires
# nvcc. See doc/gpu_poc_notes.md section G43.
set -e
cd "$(dirname "$0")"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
NVCC=${NVCC:-$CUDA_HOME/bin/nvcc}
if ! command -v "$NVCC" >/dev/null 2>&1; then
    echo "nvcc not found at $NVCC; set CUDA_HOME or NVCC." >&2
    exit 1
fi
"$NVCC" -O2 -arch=native -o zstd_gpu_server zstd_gpu_server.cu -lcudart
"$NVCC" -O2 -arch=native -o gpu_server_probe  gpu_server_probe.cu  -lcudart
echo "built: zstd_gpu_server, gpu_server_probe"
