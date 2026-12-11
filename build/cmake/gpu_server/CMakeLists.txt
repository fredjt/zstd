# ################################################################
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under both the BSD-style license (found in the
# LICENSE file in the root directory of this source tree) and the GPLv2 (found
# in the COPYING file in the root directory of this source tree).
# ################################################################

# G43 : the persistent GPU server - opt-in via ZSTD_BUILD_GPU_SERVER.
#
# Standalone from libzstd : the daemon compiles the real match finder
# (lib/compress/zstd_cuda_matchfinder.cu) into itself and links the no-op
# transport stubs (gpu_mf_stubs.c), unreachable by construction - the same
# shape as gpu_server/build.sh, which stays the zero-CMake quick path.
# The three tools are built alongside : gpu_server_probe (Phase 1 floor
# measurement), gpu_mf_local (in-process reference dumps) and gpu_mf_probe
# (the CUDA-free daemon client - deliberately no cudart, it must never be
# able to initialize a context).
#
# Outputs, in this build directory : zstd_gpu_server, gpu_server_probe,
# gpu_mf_local, gpu_mf_probe.

if(NOT UNIX)
    message(WARNING "ZSTD_BUILD_GPU_SERVER=ON on a non-UNIX platform - the GPU server targets are skipped (POSIX sockets + pthreads)")
    return()
endif()

find_package(CUDAToolkit QUIET)
if(NOT CUDAToolkit_FOUND AND NOT CMAKE_CUDA_COMPILER)
    message(WARNING "ZSTD_BUILD_GPU_SERVER=ON but no CUDA toolkit/compiler found - the GPU server targets are skipped (gpu_server/build.sh remains available)")
    return()
endif()
enable_language(CUDA)
if(NOT CUDAToolkit_FOUND)
    find_package(CUDAToolkit REQUIRED)
endif()

# Same architecture default as the lib's GPU block, overridable on the
# cmake command line (-DCMAKE_CUDA_ARCHITECTURES=native for the local GPU).
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;120")
endif()

set(GPU_SERVER_DIR ${ZSTD_SOURCE_DIR}/gpu_server)
set(GPU_MF_CUDA ${LIBRARY_DIR}/compress/zstd_cuda_matchfinder.cu)

find_package(Threads REQUIRED)

# cudart : same resolution order as the lib's zstd_gpu_shared - build.sh
# links -lcudart, i.e. the shared runtime.
if(CUDA_cudart_LIBRARY)
    set(ZSRV_CUDART ${CUDA_cudart_LIBRARY})
elseif(CUDA_CUDART)
    set(ZSRV_CUDART ${CUDA_CUDART})
else()
    set(ZSRV_CUDART cudart)
endif()

# nvcc adds the CUDA include dir for .cu sources only ; the C sources of
# the CUDA targets pull <cuda_runtime.h> in under ZSTD_CUDA (directly or
# through the lib headers), so they need it explicitly - the same pattern
# zstd_gpu_shared uses in lib/CMakeLists.txt.
set(ZSRV_CUDA_INC "")
if(TARGET CUDA::cudart)
    get_target_property(ZSRV_CUDART_INC CUDA::cudart INTERFACE_INCLUDE_DIRECTORIES)
    if(ZSRV_CUDART_INC AND NOT ZSRV_CUDART_INC MATCHES "NOTFOUND")
        set(ZSRV_CUDA_INC ${ZSRV_CUDART_INC})
    endif()
endif()
if(NOT ZSRV_CUDA_INC)
    get_filename_component(ZSRV_CUDA_ROOT ${CMAKE_CUDA_COMPILER} DIRECTORY)
    get_filename_component(ZSRV_CUDA_ROOT ${ZSRV_CUDA_ROOT} DIRECTORY)
    set(ZSRV_CUDA_INC ${ZSRV_CUDA_ROOT}/include)
endif()

# The lib headers the daemon and the reference tool include.
set(ZSRV_LIB_INC ${LIBRARY_DIR} ${LIBRARY_DIR}/common ${LIBRARY_DIR}/compress)

# 1. the daemon : server + real match finder + no-op transport stubs
add_executable(zstd_gpu_server
    ${GPU_SERVER_DIR}/zstd_gpu_server.cu
    ${GPU_MF_CUDA}
    ${GPU_SERVER_DIR}/gpu_mf_stubs.c)
target_compile_definitions(zstd_gpu_server PRIVATE ZSTD_CUDA)
target_include_directories(zstd_gpu_server PRIVATE ${ZSRV_LIB_INC} ${ZSRV_CUDA_INC})
target_link_libraries(zstd_gpu_server PRIVATE ${ZSRV_CUDART} Threads::Threads)

# 2. Phase 1 : the context-init floor measurement tool
add_executable(gpu_server_probe ${GPU_SERVER_DIR}/gpu_server_probe.cu)
target_link_libraries(gpu_server_probe PRIVATE ${ZSRV_CUDART})

# 3. the in-process reference : drives the real MF, dumps sequences
add_executable(gpu_mf_local
    ${GPU_SERVER_DIR}/gpu_mf_local.c
    ${GPU_MF_CUDA}
    ${GPU_SERVER_DIR}/gpu_mf_stubs.c)
target_compile_definitions(gpu_mf_local PRIVATE ZSTD_CUDA)
target_include_directories(gpu_mf_local PRIVATE ${ZSRV_LIB_INC} ${ZSRV_CUDA_INC})
target_link_libraries(gpu_mf_local PRIVATE ${ZSRV_CUDART})

# 4. the CUDA-free daemon client : drives the daemon's MF, dumps + compares.
#    No cudart, no ZSTD_CUDA - by construction it cannot init a context.
add_executable(gpu_mf_probe ${GPU_SERVER_DIR}/gpu_mf_probe.c)
target_include_directories(gpu_mf_probe PRIVATE ${GPU_SERVER_DIR})
