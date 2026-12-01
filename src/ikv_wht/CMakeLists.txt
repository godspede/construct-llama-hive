# SPDX-License-Identifier: Apache-2.0
# ikv_wht_cli: WHT-KV4 / WHT-2bit KV codec proof and page-scan benchmark.
# LLAMA_SRC=<scratch-root>/relay-fa/src and LLAMA_BUILD_DIR=<scratch-root>/relay-fa/build
# link the prebuilt llama.cpp tree; set LLAMA_BUILD_DIR="" to build it from source.
cmake_minimum_required(VERSION 3.20)
project(ikv_wht_cli CXX C)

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

set(IKV_WHT_SOURCES ikv_wht_cli.cpp)
if(GGML_CUDA)
    enable_language(CUDA)
    list(APPEND IKV_WHT_SOURCES wht_kernels.cu)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    add_compile_definitions(IKV_WHT_WITH_CUDA=1)
endif()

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

    add_executable(ikv_wht_cli ${IKV_WHT_SOURCES})
    target_include_directories(ikv_wht_cli PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LLAMA_SRC}/vendor")
    target_link_libraries(ikv_wht_cli PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
else()
    file(TO_CMAKE_PATH "${LLAMA_BUILD_DIR}" _llama_build_dir)
    add_executable(ikv_wht_cli ${IKV_WHT_SOURCES})
    target_include_directories(ikv_wht_cli PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LLAMA_SRC}/include"
        "${LLAMA_SRC}/ggml/include"
        "${LLAMA_SRC}/vendor"
        "${LLAMA_SRC}/common")
    target_link_libraries(ikv_wht_cli PRIVATE
        "${_llama_build_dir}/src/llama.lib"
        "${_llama_build_dir}/ggml/src/ggml.lib"
        "${_llama_build_dir}/ggml/src/ggml-base.lib"
        "${_llama_build_dir}/common/llama-common.lib"
        "${_llama_build_dir}/common/llama-common-base.lib"
        ${CMAKE_THREAD_LIBS_INIT})
    foreach(_dll llama.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll llama-common.dll)
        if(EXISTS "${_llama_build_dir}/bin/${_dll}")
            add_custom_command(TARGET ikv_wht_cli POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_llama_build_dir}/bin/${_dll}"
                    "$<TARGET_FILE_DIR:ikv_wht_cli>/${_dll}")
        endif()
    endforeach()
endif()
