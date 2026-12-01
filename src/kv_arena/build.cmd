@echo off
rem SPDX-License-Identifier: Apache-2.0
rem kv_arena_cli build.  Usage: build.cmd cpu | cuda
rem Env overrides:
rem   LLAMA_SRC          llama.cpp source tree (default: <scratch-root>\relay-fa\src)
rem   LLAMA_BUILD_DIR    prebuilt llama.cpp build dir (default: <scratch-root>\relay-fa\build)
rem   KV_ARENA_BUILD_DIR build output dir (default: <scratch-root>\kv_arena\build-<cpu|cuda>)
rem   KV_ARENA_TMP       temp dir (default: <scratch-root>\kv_arena\tmp)
setlocal
set KIND=%1
if "%KIND%"=="" set KIND=cpu
set OUTDIR=%KV_ARENA_BUILD_DIR%
if "%OUTDIR%"=="" set OUTDIR=%~dp0..\..\build\kv_arena\build-%KIND%
set LLAMA_DIR=%LLAMA_SRC%
if "%LLAMA_DIR%"=="" set LLAMA_DIR=%~dp0..\..\build\relay-fa\src
set LLAMA_DIR_CMAKE=%LLAMA_DIR:\=/%
set LLAMA_BUILD=%LLAMA_BUILD_DIR%
if "%LLAMA_BUILD%"=="" set LLAMA_BUILD=%~dp0..\..\build\relay-fa\build
set LLAMA_BUILD_CMAKE=%LLAMA_BUILD:\=/%
set TMPDIR=%KV_ARENA_TMP%
if "%TMPDIR%"=="" set TMPDIR=%~dp0..\..\build\kv_arena\tmp
if not exist "%TMPDIR%" mkdir "%TMPDIR%"
set TMP=%TMPDIR%
set TEMP=%TMPDIR%
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set SRC=%~dp0
set FLAGS=-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_SRC="%LLAMA_DIR_CMAKE%" -DLLAMA_BUILD_DIR="%LLAMA_BUILD_CMAKE%"
if "%KIND%"=="cuda" set FLAGS=%FLAGS% -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe"
if "%KIND%"=="cpu" set FLAGS=%FLAGS% -DGGML_CUDA=OFF
cmake -S "%SRC%." -B "%OUTDIR%" -G Ninja %FLAGS%
if errorlevel 1 goto :fail
cmake --build "%OUTDIR%" --target kv_arena_cli -j 1
:fail
set RC=%ERRORLEVEL%
echo KV_ARENA_BUILD_EXIT=%RC%
endlocal & exit /b %RC%
