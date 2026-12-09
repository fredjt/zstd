# ################################################################
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under both the BSD-style license (found in the
# LICENSE file in the root directory of this source tree) and the GPLv2 (found
# in the COPYING file in the root directory of this source tree).
# ################################################################

project(libzstd C) # ASM language is conditionally enabled where supported

cmake_policy(SET CMP0114 OLD)
set(CMAKE_INCLUDE_CURRENT_DIR TRUE)
option(ZSTD_BUILD_STATIC "BUILD STATIC LIBRARIES" ON)
option(ZSTD_BUILD_SHARED "BUILD SHARED LIBRARIES" ON)
option(ZSTD_BUILD_COMPRESSION "BUILD COMPRESSION MODULE" ON)
option(ZSTD_BUILD_DECOMPRESSION "BUILD DECOMPRESSION MODULE" ON)
option(ZSTD_BUILD_DICTBUILDER "BUILD DICTBUILDER MODULE" ON)
option(ZSTD_BUILD_DEPRECATED "BUILD DEPRECATED MODULE" OFF)

set(ZSTDLIB_VISIBLE "" CACHE STRING "Visibility for ZSTDLIB API")
set(ZSTDERRORLIB_VISIBLE "" CACHE STRING "Visibility for ZSTDERRORLIB_VISIBLE API")
set(ZDICTLIB_VISIBLE "" CACHE STRING "Visibility for ZDICTLIB_VISIBLE API")
set(ZSTDLIB_STATIC_API "" CACHE STRING "Visibility for ZSTDLIB_STATIC_API API")
set(ZDICTLIB_STATIC_API "" CACHE STRING "Visibility for ZDICTLIB_STATIC_API API")

set_property(CACHE ZSTDLIB_VISIBLE PROPERTY STRINGS "" "hidden" "default" "protected" "internal")
set_property(CACHE ZSTDERRORLIB_VISIBLE PROPERTY STRINGS "" "hidden" "default" "protected" "internal")
set_property(CACHE ZDICTLIB_VISIBLE PROPERTY STRINGS "" "hidden" "default" "protected" "internal")
set_property(CACHE ZSTDLIB_STATIC_API PROPERTY STRINGS "" "hidden" "default" "protected" "internal")
set_property(CACHE ZDICTLIB_STATIC_API PROPERTY STRINGS "" "hidden" "default" "protected" "internal")

if(NOT ZSTD_BUILD_SHARED AND NOT ZSTD_BUILD_STATIC)
    message(SEND_ERROR "You need to build at least one flavor of libzstd")
endif()

file(GLOB CommonSources ${LIBRARY_DIR}/common/*.c)
file(GLOB CompressSources ${LIBRARY_DIR}/compress/*.c)
list(FILTER CompressSources EXCLUDE REGEX "zstd_cuda_matchfinder_wrapper\\.c$")
list(FILTER CompressSources EXCLUDE REGEX "zstd_cuda_matchfinder\\.cu$")
# G43 phase 2b : the remote match-finder transport is GPU-build-only (it is
# compiled into zstd_gpu_shared below when ZSTD_BUILD_GPU is on).
list(FILTER CompressSources EXCLUDE REGEX "zstd_gpu_mf_remote\\.c$")
file(GLOB DecompressSources ${LIBRARY_DIR}/decompress/*.c)
if (MSVC)
    add_compile_options(-DZSTD_DISABLE_ASM)
else ()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "amd64.*|AMD64.*|x86_64.*|X86_64.*" AND ${ZSTD_HAS_NOEXECSTACK})
        enable_language(ASM)
        set(DecompressSources ${DecompressSources} ${LIBRARY_DIR}/decompress/huf_decompress_amd64.S)
	# Compile huf_decompress_amd64.S with CMAKE_C_FLAGS to support
	# Intel CET:
	# 1. Define ZSTD_CET_ENDBRANCH to endbr64 for IBT.
	# 2. Add IBT and SHSTK markers to huf_decompress_amd64.S.o.
	set(CMAKE_ASM_FLAGS "${CMAKE_C_FLAGS}")
    else()
        add_compile_options(-DZSTD_DISABLE_ASM)
    endif()
endif ()
file(GLOB DictBuilderSources ${LIBRARY_DIR}/dictBuilder/*.c)
file(GLOB DeprecatedSources ${LIBRARY_DIR}/deprecated/*.c)

# GPU (CUDA) support - optional
option(ZSTD_BUILD_GPU "BUILD GPU-ACCELERATED MATCH FINDER (CUDA)" OFF)
set(ZSTD_GPU_SOURCES "")
set(ZSTD_GPU_LINK_LIBS "")

if (ZSTD_BUILD_GPU)
    find_package(CUDAToolkit QUIET)
    if (CUDAToolkit_FOUND OR EXISTS "${CMAKE_CUDA_COMPILER}")
        enable_language(CUDA)
        if (NOT CUDAToolkit_FOUND)
            find_package(CUDAToolkit REQUIRED)
        endif()
        message(STATUS "CUDA found: ${CUDAToolkit_VERSION}")
        message(STATUS "Building with GPU-accelerated match finding (CUDA)")

        # Set the GPU link library variable for static lib
        set(ZSTD_GPU_LINK_LIBS zstd_gpu_shared)

        # Build GPU code as a separate shared library (static libs can't link against cudart)
        set(GPU_SOURCES
            ${LIBRARY_DIR}/compress/zstd_cuda_matchfinder_wrapper.c
            ${LIBRARY_DIR}/compress/zstd_cuda_matchfinder.cu
        )
        set_source_files_properties(${LIBRARY_DIR}/compress/zstd_cuda_matchfinder.cu PROPERTIES LANGUAGE CUDA)
        # Target architectures : default multi-arch list, overridable on the
        # cmake command line (the make path uses ZSTD_CUDA_ARCHS instead) :
        #   -DCMAKE_CUDA_ARCHITECTURES=61      pre-Volta (GTX 10 series) ;
        #                                      needs CUDA 12.x (13 dropped
        #                                      sm_61) and relies on the
        #                                      __CUDA_ARCH__ >= 700 gates in
        #                                      the G23 kernels
        #   -DCMAKE_CUDA_ARCHITECTURES=native  build for the local GPU only
        # 120 = consumer Blackwell (RTX 50 series) : without it the kernels
        # are absent from the binary and every launch fails on those GPUs.
        if (NOT CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;120")
        endif ()
        
        # Add wrapper to main library sources (not the .cu file)
        list(APPEND ZSTD_GPU_SOURCES ${LIBRARY_DIR}/compress/zstd_cuda_matchfinder_wrapper.c)
        
        # Build the CUDA runtime as a separate shared library.
        # error_private.c is compiled in as well : the .cu's host section uses
        # FORWARD_IF_ERROR, which references ERR_getErrorString at runtime.
        # G43 phase 2b : zstd_gpu_mf_remote.c (the daemon-hosted remote match
        # finder transport) is compiled in too. The .cu dispatches remote
        # contexts to it, and this target stays self-contained - the main
        # library hides its internal symbols (the reason error_private.c is
        # here), so the .cu's references to the transport must resolve inside
        # this target. The main library resolves the transport's symbols
        # through this target at runtime, like it already does for
        # ZSTD_createGpuMatchFinder.
        add_library(zstd_gpu_shared SHARED ${LIBRARY_DIR}/compress/zstd_cuda_matchfinder.cu
            ${LIBRARY_DIR}/compress/zstd_gpu_mf_remote.c
            ${LIBRARY_DIR}/common/error_private.c)
        target_include_directories(zstd_gpu_shared PUBLIC $<BUILD_INTERFACE:${LIBRARY_DIR}> $<BUILD_INTERFACE:${LIBRARY_DIR}/common>)
        target_compile_definitions(zstd_gpu_shared PUBLIC ZSTD_CUDA)
        # G43 phase 2b : the remote transport is a C file in this target and
        # includes zstd_cuda_matchfinder.h, which pulls <cuda_runtime.h> under
        # ZSTD_CUDA - nvcc adds the CUDA include dir for .cu sources only.
        if (TARGET CUDA::cudart)
            get_target_property(ZSTD_CUDART_INC CUDA::cudart INTERFACE_INCLUDE_DIRECTORIES)
            if (ZSTD_CUDART_INC AND NOT ZSTD_CUDART_INC MATCHES "NOTFOUND")
                target_include_directories(zstd_gpu_shared PRIVATE ${ZSTD_CUDART_INC})
            endif()
        else()
            get_filename_component(ZSTD_CUDA_ROOT ${CMAKE_CUDA_COMPILER} DIRECTORY)
            get_filename_component(ZSTD_CUDA_ROOT ${ZSTD_CUDA_ROOT} DIRECTORY)
            target_include_directories(zstd_gpu_shared PRIVATE ${ZSTD_CUDA_ROOT}/include)
        endif()
        # Use full path to cudart to avoid linker path issues on transitive deps
        if(CUDA_cudart_LIBRARY)
            set(CUDART_LIB ${CUDA_cudart_LIBRARY})
        elseif(CUDA_CUDART)
            set(CUDART_LIB ${CUDA_CUDART})
        else()
            set(CUDART_LIB cudart)
        endif()
        target_link_libraries(zstd_gpu_shared PUBLIC ${CUDART_LIB})
        set_target_properties(zstd_gpu_shared PROPERTIES POSITION_INDEPENDENT_CODE ON)
    else()
        message(STATUS "CUDA not found - GPU-accelerated match finding disabled")
        set(ZSTD_BUILD_GPU OFF)
    endif()
endif()

file(GLOB PublicHeaders ${LIBRARY_DIR}/*.h)
file(GLOB CommonHeaders ${LIBRARY_DIR}/common/*.h)
file(GLOB CompressHeaders ${LIBRARY_DIR}/compress/*.h)
file(GLOB DecompressHeaders ${LIBRARY_DIR}/decompress/*.h)
file(GLOB DictBuilderHeaders ${LIBRARY_DIR}/dictBuilder/*.h)
file(GLOB DeprecatedHeaders ${LIBRARY_DIR}/deprecated/*.h)

set(Sources ${CommonSources})
set(Headers ${PublicHeaders} ${CommonHeaders})
if (ZSTD_BUILD_COMPRESSION)
    set(Sources ${Sources} ${CompressSources})
    set(Headers ${Headers} ${CompressHeaders})
endif()
if (ZSTD_BUILD_DECOMPRESSION)
    set(Sources ${Sources} ${DecompressSources})
    set(Headers ${Headers} ${DecompressHeaders})
endif()
if (ZSTD_BUILD_DICTBUILDER)
    set(Sources ${Sources} ${DictBuilderSources})
    set(Headers ${Headers} ${DictBuilderHeaders})
endif()
if (ZSTD_BUILD_DEPRECATED)
    set(Sources ${Sources} ${DeprecatedSources})
    set(Headers ${Headers} ${DeprecatedHeaders})
endif()

# Add GPU match finder sources if enabled
if (ZSTD_BUILD_GPU AND ZSTD_GPU_SOURCES)
    set(Sources ${Sources} ${ZSTD_GPU_SOURCES})
endif()

if (ZSTD_LEGACY_SUPPORT)
    set(LIBRARY_LEGACY_DIR ${LIBRARY_DIR}/legacy)

    set(Sources ${Sources}
            ${LIBRARY_LEGACY_DIR}/zstd_v01.c
            ${LIBRARY_LEGACY_DIR}/zstd_v02.c
            ${LIBRARY_LEGACY_DIR}/zstd_v03.c
            ${LIBRARY_LEGACY_DIR}/zstd_v04.c
            ${LIBRARY_LEGACY_DIR}/zstd_v05.c
            ${LIBRARY_LEGACY_DIR}/zstd_v06.c
            ${LIBRARY_LEGACY_DIR}/zstd_v07.c)

    set(Headers ${Headers}
            ${LIBRARY_LEGACY_DIR}/zstd_legacy.h
            ${LIBRARY_LEGACY_DIR}/zstd_v01.h
            ${LIBRARY_LEGACY_DIR}/zstd_v02.h
            ${LIBRARY_LEGACY_DIR}/zstd_v03.h
            ${LIBRARY_LEGACY_DIR}/zstd_v04.h
            ${LIBRARY_LEGACY_DIR}/zstd_v05.h
            ${LIBRARY_LEGACY_DIR}/zstd_v06.h
            ${LIBRARY_LEGACY_DIR}/zstd_v07.h)
endif ()

if (MSVC AND NOT (CMAKE_C_COMPILER_ID STREQUAL "Clang"))
    set(MSVC_RESOURCE_DIR ${ZSTD_SOURCE_DIR}/build/VS2010/libzstd-dll)
    set(PlatformDependResources ${MSVC_RESOURCE_DIR}/libzstd-dll.rc)
else()
    set(PlatformDependResources)
endif ()

# Explicitly set the language to C for all files, including ASM files.
# Our assembly expects to be compiled by a C compiler, and is only enabled for
# __GNUC__ compatible compilers. Otherwise all the ASM code is disabled by
# macros.
if(NOT CMAKE_ASM_COMPILER STREQUAL CMAKE_C_COMPILER
   OR NOT "${CMAKE_ASM_COMPILER_ARG1}" STREQUAL "${CMAKE_C_COMPILER_ARG1}")
    # Exclude CUDA sources from the C language setting
    set(C_SOURCES ${Sources})
    if (ZSTD_BUILD_GPU AND ZSTD_GPU_SOURCES)
        list(REMOVE_ITEM C_SOURCES ${ZSTD_GPU_SOURCES})
    endif()
    set_source_files_properties(${C_SOURCES} PROPERTIES LANGUAGE C)
endif()

macro (add_definition target var)
    if (NOT ("${${var}}" STREQUAL ""))
        target_compile_definitions(${target} PUBLIC "${var}=__attribute__((visibility(\"${${var}}\")))")
    endif ()
endmacro ()

# Define directories containing the library's public headers
set(PUBLIC_INCLUDE_DIRS ${LIBRARY_DIR})
set(CMAKE_RC_FLAGS "${CMAKE_RC_FLAGS} /I \"${LIBRARY_DIR}\"")
# Split project to static and shared libraries build
if (ZSTD_BUILD_SHARED)
    add_library(libzstd_shared SHARED ${Sources} ${Headers} ${PlatformDependResources})
    target_include_directories(libzstd_shared PUBLIC $<BUILD_INTERFACE:${PUBLIC_INCLUDE_DIRS}>)
    if (ZSTD_BUILD_GPU AND ZSTD_GPU_SOURCES)
        target_compile_definitions(libzstd_shared PUBLIC ZSTD_CUDA)
        target_link_libraries(libzstd_shared PRIVATE zstd_gpu_shared)
        # Add CUDA include path for C files that include cuda_runtime.h
        if (DEFINED ENV{CUDA_ROOT})
            target_include_directories(libzstd_shared PUBLIC $<BUILD_INTERFACE:$ENV{CUDA_ROOT}/include>)
        elseif (EXISTS /usr/local/cuda/include)
            target_include_directories(libzstd_shared PUBLIC $<BUILD_INTERFACE:/usr/local/cuda/include>)
        elseif (EXISTS /opt/cuda/include)
            target_include_directories(libzstd_shared PUBLIC $<BUILD_INTERFACE:/opt/cuda/include>)
        endif()
    endif()
    if (ZSTD_MULTITHREAD_SUPPORT)
        target_compile_definitions(libzstd_shared PUBLIC ZSTD_MULTITHREAD)
        if (UNIX)
            target_link_libraries(libzstd_shared ${THREADS_LIBS})
        endif ()
    endif ()
    set_target_properties(libzstd_shared PROPERTIES C_VISIBILITY_PRESET hidden)
    add_definition(libzstd_shared ZSTDLIB_VISIBLE)
    add_definition(libzstd_shared ZSTDERRORLIB_VISIBLE)
    add_definition(libzstd_shared ZDICTLIB_VISIBLE)
    add_definition(libzstd_shared ZSTDLIB_STATIC_API)
    add_definition(libzstd_shared ZDICTLIB_STATIC_API)
endif ()
if (ZSTD_BUILD_STATIC)
    add_library(libzstd_static STATIC ${Sources} ${Headers})
    target_include_directories(libzstd_static PUBLIC $<BUILD_INTERFACE:${PUBLIC_INCLUDE_DIRS}>)
    if (ZSTD_BUILD_GPU AND ZSTD_GPU_SOURCES)
        target_compile_definitions(libzstd_static PUBLIC ZSTD_CUDA)
        target_link_libraries(libzstd_static PUBLIC ${ZSTD_GPU_LINK_LIBS})
        # Add CUDA include path for C files that include cuda_runtime.h
        if (DEFINED ENV{CUDA_ROOT})
            target_include_directories(libzstd_static PUBLIC $<BUILD_INTERFACE:$ENV{CUDA_ROOT}/include>)
        elseif (EXISTS /usr/local/cuda/include)
            target_include_directories(libzstd_static PUBLIC $<BUILD_INTERFACE:/usr/local/cuda/include>)
        elseif (EXISTS /opt/cuda/include)
            target_include_directories(libzstd_static PUBLIC $<BUILD_INTERFACE:/opt/cuda/include>)
        endif()
    endif()
    if (ZSTD_MULTITHREAD_SUPPORT)
        target_compile_definitions(libzstd_static PUBLIC ZSTD_MULTITHREAD)
        if (UNIX)
            target_link_libraries(libzstd_static ${THREADS_LIBS})
        endif ()
    endif ()
    add_definition(libzstd_static ZSTDLIB_VISIBLE)
    add_definition(libzstd_static ZSTDERRORLIB_VISIBLE)
    add_definition(libzstd_static ZDICTLIB_VISIBLE)
    add_definition(libzstd_static ZSTDLIB_STATIC_API)
    add_definition(libzstd_static ZDICTLIB_STATIC_API)
endif ()
if (ZSTD_BUILD_SHARED AND NOT ZSTD_BUILD_STATIC)
    if (NOT BUILD_SHARED_LIBS)
        message(WARNING "BUILD_SHARED_LIBS is OFF, but ZSTD_BUILD_SHARED is ON and ZSTD_BUILD_STATIC is OFF, which takes precedence, so libzstd is a shared library")
    endif ()
    add_library(libzstd INTERFACE)
    target_link_libraries(libzstd INTERFACE libzstd_shared)
endif ()
if (ZSTD_BUILD_STATIC AND NOT ZSTD_BUILD_SHARED)
    if (BUILD_SHARED_LIBS)
        message(WARNING "BUILD_SHARED_LIBS is ON, but ZSTD_BUILD_SHARED is OFF and ZSTD_BUILD_STATIC is ON, which takes precedence, is set so libzstd is a static library")
    endif ()
    add_library(libzstd INTERFACE)
    target_link_libraries(libzstd INTERFACE libzstd_static)
endif ()
if (ZSTD_BUILD_SHARED AND ZSTD_BUILD_STATIC)
    # If both ZSTD_BUILD_SHARED and ZSTD_BUILD_STATIC are set, which is the
    # default, fallback to using BUILD_SHARED_LIBS to determine whether to
    # set libzstd to static or shared.
    if (BUILD_SHARED_LIBS)
        add_library(libzstd INTERFACE)
        target_link_libraries(libzstd INTERFACE libzstd_shared)
    else ()
        add_library(libzstd INTERFACE)
        target_link_libraries(libzstd INTERFACE libzstd_static)
    endif ()
endif ()

# Add specific compile definitions for MSVC project
if (MSVC)
    if (ZSTD_BUILD_SHARED)
        set_property(TARGET libzstd_shared APPEND PROPERTY COMPILE_DEFINITIONS "ZSTD_DLL_EXPORT=1;ZSTD_HEAPMODE=0;_CONSOLE;_CRT_SECURE_NO_WARNINGS")
    endif ()
    if (ZSTD_BUILD_STATIC)
        set_property(TARGET libzstd_static APPEND PROPERTY COMPILE_DEFINITIONS "ZSTD_HEAPMODE=0;_CRT_SECURE_NO_WARNINGS")
    endif ()
endif ()

# With MSVC static library needs to be renamed to avoid conflict with import library
if (MSVC OR (WIN32 AND CMAKE_C_COMPILER_ID STREQUAL "Clang" AND NOT MINGW))
    set(STATIC_LIBRARY_BASE_NAME zstd_static)
else ()
    set(STATIC_LIBRARY_BASE_NAME zstd)
endif ()

# Define static and shared library names
if (ZSTD_BUILD_SHARED)
    set_target_properties(
            libzstd_shared
            PROPERTIES
            OUTPUT_NAME zstd
            VERSION ${ZSTD_FULL_VERSION}
            SOVERSION ${zstd_VERSION_MAJOR})

    if (ZSTD_FRAMEWORK)
        set_target_properties(
                libzstd_shared
                PROPERTIES
                FRAMEWORK TRUE
                FRAMEWORK_VERSION "${ZSTD_FULL_VERSION}"
                PRODUCT_BUNDLE_IDENTIFIER "github.com/facebook/zstd"
                XCODE_ATTRIBUTE_INSTALL_PATH "@rpath"
                PUBLIC_HEADER "${PublicHeaders}"
                OUTPUT_NAME "zstd"
                XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY ""
                XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO"
                XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED "NO"
                MACOSX_FRAMEWORK_IDENTIFIER "github.com/facebook/zstd"
                MACOSX_FRAMEWORK_BUNDLE_VERSION "${ZSTD_FULL_VERSION}"
                MACOSX_FRAMEWORK_SHORT_VERSION_STRING "${ZSTD_SHORT_VERSION}"
                MACOSX_RPATH TRUE
                RESOURCE ${PublicHeaders})
    endif ()
endif ()

if (ZSTD_BUILD_STATIC)
    set_target_properties(
            libzstd_static
            PROPERTIES
            POSITION_INDEPENDENT_CODE On
            OUTPUT_NAME ${STATIC_LIBRARY_BASE_NAME})

    if (ZSTD_FRAMEWORK)
        set_target_properties(
                libzstd_static
                PROPERTIES
                FRAMEWORK TRUE
                FRAMEWORK_VERSION "${ZSTD_FULL_VERSION}"
                PRODUCT_BUNDLE_IDENTIFIER "github.com/facebook/zstd/${STATIC_LIBRARY_BASE_NAME}"
                XCODE_ATTRIBUTE_INSTALL_PATH "@rpath"
                PUBLIC_HEADER "${PublicHeaders}"
                OUTPUT_NAME "${STATIC_LIBRARY_BASE_NAME}"
                XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY ""
                XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO"
                XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED "NO"
                MACOSX_FRAMEWORK_IDENTIFIER "github.com/facebook/zstd/${STATIC_LIBRARY_BASE_NAME}"
                MACOSX_FRAMEWORK_BUNDLE_VERSION "${ZSTD_FULL_VERSION}"
                MACOSX_FRAMEWORK_SHORT_VERSION_STRING "${ZSTD_SHORT_VERSION}"
                MACOSX_RPATH TRUE
                RESOURCE ${PublicHeaders})
    endif ()
endif ()

# pkg-config
include(JoinPaths) # can be replaced by cmake_path(APPEND) in CMake 3.20
set(PREFIX "${CMAKE_INSTALL_PREFIX}")
set(EXEC_PREFIX "\${prefix}")
join_paths(LIBDIR "\${exec_prefix}" "${CMAKE_INSTALL_LIBDIR}")
join_paths(INCLUDEDIR "\${prefix}" "${CMAKE_INSTALL_INCLUDEDIR}")
set(LIBS_PRIVATE "${THREADS_LIBS}")
set(VERSION "${zstd_VERSION}")

configure_file("${LIBRARY_DIR}/libzstd.pc.in" "${CMAKE_CURRENT_BINARY_DIR}/libzstd.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/libzstd.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")

# install target
install(FILES ${PublicHeaders} DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

# Install the GPU shared library
if (ZSTD_BUILD_GPU)
    install(TARGETS zstd_gpu_shared
        EXPORT "zstdExports"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()

foreach(target_suffix IN ITEMS "_shared" "_static" "")
    if(TARGET "libzstd${target_suffix}")
        install(TARGETS "libzstd${target_suffix}"
            EXPORT "zstdExports${target_suffix}"
            INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
            BUNDLE DESTINATION "${CMAKE_INSTALL_BINDIR}"
            FRAMEWORK DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT runtime OPTIONAL
            PUBLIC_HEADER DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
            )
    endif()
endforeach()

# uninstall target
if (NOT ZSTD_IS_SUBPROJECT AND NOT TARGET uninstall)
    configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake_uninstall.cmake.in"
            "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
            IMMEDIATE @ONLY)

    add_custom_target(uninstall
            COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake)
endif ()
