# Raspberry Pi Pico (RP2040) benchmark, Pico SDK.
#   export PICO_SDK_PATH=/path/to/pico-sdk
#   cmake -S . -B build -G Ninja && cmake --build build
cmake_minimum_required(VERSION 3.13)
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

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

project(gpe_edge_bench C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_FLAGS_RELEASE "-O2 -DNDEBUG")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
pico_sdk_init()

add_executable(gpe_edge_bench
    main.c
    ../common/bench.c
    ../../c/gpe_core.c
    ../../c/gpe_shap.c
    ../../c/gpe_axp.c)
target_include_directories(gpe_edge_bench PRIVATE
    ../common ../../c ../generated ${CMAKE_CURRENT_BINARY_DIR}/info)
# GPE_MAX_DEPTH sizes rules and stacks (16 covers depth <= 16). The counter is 32 bits wide
# (SysTick extended by its reload count in main.c), the default of BENCH_COUNTER_MASK.
target_compile_definitions(gpe_edge_bench PRIVATE
    GPE_MAX_DEPTH=16 PICO_STACK_SIZE=0x1000)
target_compile_options(gpe_edge_bench PRIVATE -Wall -Wextra)
target_link_libraries(gpe_edge_bench pico_stdlib)
# Output over USB; the UART is not used.
pico_enable_stdio_usb(gpe_edge_bench 1)
pico_enable_stdio_uart(gpe_edge_bench 0)
pico_add_extra_outputs(gpe_edge_bench)
