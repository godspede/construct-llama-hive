# SPDX-License-Identifier: Apache-2.0
# kv_arena_cli: M2 256k-512k dynamic KV arena engine.
# Defaults to the prebuilt CUDA llama.cpp tree used by relay-fa:
#   LLAMA_SRC=<scratch-root>/relay-fa/src
#   LLAMA_BUILD_DIR=<scratch-root>/relay-fa/build
# Set LLAMA_BUILD_DIR to an empty string to build llama.cpp from source via
# add_subdirectory instead of linking the prebuilt tree.
cmake_minimum_required(VERSION 3.20)
project(kv_arena_cli CXX C)

if(DEFINED ENV{LLAMA_SRC} AND NOT "$ENV{LLAMA_SRC}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{LLAMA_SRC}" _default_llama_src)
else()
    set(_default_llama_src "${CMAKE_CURRENT_SOURCE_DIR}/../../build/relay-fa/src")
endif()
set(LLAMA_SRC "${_default_llama_src}" CACHE PATH "llama.cpp source tree")

if(DEFINED ENV{LLAMA_BUILD_DIR} AND NOT "$ENV{LLAMA_BUILD_DIR}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{LLAMA_BUILD_DIR}" _default_llama_build_dir)
else()
    set(_default_llama_build_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../build/relay-fa/build")
endif()
set(LLAMA_BUILD_DIR "${_default_llama_build_dir}" CACHE PATH "prebuilt llama.cpp build directory")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(KV_ARENA_SOURCES kv_arena_cli.cpp)

if(LLAMA_BUILD_DIR STREQUAL "")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LLAMA_SRC}" llama.cpp)

    add_executable(kv_arena_cli ${KV_ARENA_SOURCES})
    target_include_directories(kv_arena_cli PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LLAMA_SRC}/src"
        "${LLAMA_SRC}/vendor")
    target_link_libraries(kv_arena_cli PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
else()
    file(TO_CMAKE_PATH "${LLAMA_BUILD_DIR}" _llama_build_dir)
    add_executable(kv_arena_cli ${KV_ARENA_SOURCES})
    target_include_directories(kv_arena_cli PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LLAMA_SRC}/src"
        "${LLAMA_SRC}/include"
        "${LLAMA_SRC}/ggml/include"
        "${LLAMA_SRC}/vendor")
    target_link_libraries(kv_arena_cli PRIVATE
        "${_llama_build_dir}/src/llama.lib"
        "${_llama_build_dir}/ggml/src/ggml.lib"
        "${_llama_build_dir}/ggml/src/ggml-base.lib"
        ${CMAKE_THREAD_LIBS_INIT})
    # The CUDA backend is loaded by ggml at runtime; ship it next to the exe.
    foreach(_dll llama.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll)
        if(EXISTS "${_llama_build_dir}/bin/${_dll}")
            add_custom_command(TARGET kv_arena_cli POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_llama_build_dir}/bin/${_dll}"
                    "$<TARGET_FILE_DIR:kv_arena_cli>/${_dll}")
        endif()
    endforeach()
endif()
