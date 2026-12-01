# implant_cli: builds against the llama.cpp tree given by -DLLAMA_SRC=<dir> or env LLAMA_SRC.
# If -DLLAMA_BUILD_DIR=<dir> or env LLAMA_BUILD_DIR is set, links against that
# prebuilt llama.cpp tree instead of add_subdirectory.
# CPU:  build.cmd cpu     CUDA: build.cmd cuda      (override build dir via IMPLANT_BUILD_DIR)
cmake_minimum_required(VERSION 3.20)
project(implant_cli CXX C)

if(DEFINED ENV{LLAMA_SRC} AND NOT "$ENV{LLAMA_SRC}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{LLAMA_SRC}" _default_llama_src)
else()
    set(_default_llama_src "${CMAKE_CURRENT_SOURCE_DIR}/../../build/relay-fa/src")
endif()
set(LLAMA_SRC "${_default_llama_src}" CACHE PATH "llama.cpp source tree")

if(NOT DEFINED LLAMA_BUILD_DIR AND DEFINED ENV{LLAMA_BUILD_DIR} AND NOT "$ENV{LLAMA_BUILD_DIR}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{LLAMA_BUILD_DIR}" _default_llama_build_dir)
else()
    set(_default_llama_build_dir "")
endif()
set(LLAMA_BUILD_DIR "${_default_llama_build_dir}" CACHE PATH "prebuilt llama.cpp build directory")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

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

    add_executable(implant_cli implant_cli.cpp)
    target_include_directories(implant_cli PRIVATE "${LLAMA_SRC}/vendor")
    target_link_libraries(implant_cli PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
else()
    file(TO_CMAKE_PATH "${LLAMA_BUILD_DIR}" _llama_build_dir)
    add_executable(implant_cli implant_cli.cpp)
    target_include_directories(implant_cli PRIVATE
        "${LLAMA_SRC}/include"
        "${LLAMA_SRC}/ggml/include"
        "${LLAMA_SRC}/vendor"
        "${LLAMA_SRC}/common")
    target_link_libraries(implant_cli PRIVATE
        "${_llama_build_dir}/src/llama.lib"
        "${_llama_build_dir}/ggml/src/ggml.lib"
        "${_llama_build_dir}/ggml/src/ggml-base.lib"
        "${_llama_build_dir}/common/llama-common.lib"
        "${_llama_build_dir}/common/llama-common-base.lib"
        ${CMAKE_THREAD_LIBS_INIT})
    foreach(_dll llama.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll llama-common.dll)
        if(EXISTS "${_llama_build_dir}/bin/${_dll}")
            add_custom_command(TARGET implant_cli POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_llama_build_dir}/bin/${_dll}"
                    "$<TARGET_FILE_DIR:implant_cli>/${_dll}")
        endif()
    endforeach()
endif()
