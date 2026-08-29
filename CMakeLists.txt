cmake_minimum_required(VERSION 3.14)

# =============================================================================
# Compiler selection: prefer clang (validated ~3% faster than gcc on QCS8550).
# Override with -DCMAKE_C_COMPILER/-DCMAKE_CXX_COMPILER or CC/CXX env vars.
# Must be set before project().
# =============================================================================
if(NOT DEFINED CMAKE_C_COMPILER AND "$ENV{CC}" STREQUAL "")
    find_program(VOXCPM_CLANG_C clang)
    if(VOXCPM_CLANG_C)
        set(CMAKE_C_COMPILER clang)
    endif()
endif()
if(NOT DEFINED CMAKE_CXX_COMPILER AND "$ENV{CXX}" STREQUAL "")
    find_program(VOXCPM_CLANG_CXX clang++)
    if(VOXCPM_CLANG_CXX)
        set(CMAKE_CXX_COMPILER clang++)
    endif()
endif()

project(voxcpm-ggml-cpu
    VERSION 0.1.0
    DESCRIPTION "VoxCPM TTS Inference Engine with GGML (CPU only)"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(Threads REQUIRED)

# =============================================================================
# GGML (CPU backend only)
# =============================================================================

set(GGML_DIR ${CMAKE_SOURCE_DIR}/third_party/ggml)
set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "ggml: use Vulkan" FORCE)
# gcc's -mcpu=native resolves to "generic" on Kryo cores (QCS8550), silently
# disabling dotprod/fp16 (~50% slower decode). Pin the arch explicitly by
# default; override with -DGGML_NATIVE=ON or -DGGML_CPU_ARM_ARCH=...
if(NOT DEFINED GGML_CPU_ARM_ARCH)
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING
        "ggml: ARM arch flags" FORCE)
    if(NOT DEFINED GGML_NATIVE)
        set(GGML_NATIVE OFF CACHE BOOL "ggml: optimize the build for the current system" FORCE)
    endif()
endif()

add_subdirectory(${GGML_DIR} ggml)

# =============================================================================
# VoxCPM Library
# =============================================================================

add_library(voxcpm STATIC
    third_party/miniaudio/miniaudio.c
    src/audio_io.cpp
    src/audio-vae.cpp
    src/backend.cpp
    src/components.cpp
    src/context.cpp
    src/fsq.cpp
    src/output.cpp
    src/localenc.cpp
    src/locdit.cpp
    src/minicpm.cpp
    src/state.cpp
    src/tokenizer.cpp
    src/unified_cfm.cpp
    src/voxcpm.cpp
    src/weight-store.cpp
)

target_include_directories(voxcpm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    PRIVATE
        ${GGML_DIR}/include
        ${GGML_DIR}/src
        ${CMAKE_SOURCE_DIR}/third_party/miniaudio
)

target_link_libraries(voxcpm
    PUBLIC
        ggml
        ggml-base
        Threads::Threads
)

target_compile_definitions(voxcpm
    PUBLIC
        VOXCPM_ENABLE_MP3=0
        VOXCPM_ENABLE_OPUS=0
    PRIVATE
        $<$<CONFIG:Debug>:VOXCPM_DEBUG>
)

# =============================================================================
# voxcpm_tts CLI
# =============================================================================

# Keep the historical output path ./build/examples/voxcpm_tts
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples)

add_executable(voxcpm_tts tts_offline.cpp)
target_link_libraries(voxcpm_tts PRIVATE voxcpm)
