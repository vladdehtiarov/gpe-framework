# ESP32-S3 benchmark, ESP-IDF. Build: idf.py set-target esp32s3 && idf.py build
cmake_minimum_required(VERSION 3.16)

# Git SHA of the tree the firmware is built from, written where bench.c finds it.
# GPE_GIT_SHA in the environment wins: a container build has no .git to ask.
if(DEFINED ENV{GPE_GIT_SHA})
    set(GPE_GIT_SHA "$ENV{GPE_GIT_SHA}")
else()
    execute_process(
        COMMAND git rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
        OUTPUT_VARIABLE GPE_GIT_SHA OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(
        COMMAND git status --porcelain
        WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
        OUTPUT_VARIABLE GPE_GIT_DIRTY OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(GPE_GIT_DIRTY)
        set(GPE_GIT_SHA "${GPE_GIT_SHA}-dirty")
    endif()
endif()
if(NOT GPE_GIT_SHA)
    set(GPE_GIT_SHA "unknown")
endif()
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/info)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/info/gpe_build_info.h "#define BENCH_GIT_SHA \"${GPE_GIT_SHA}\"\n")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(gpe_edge_bench)
