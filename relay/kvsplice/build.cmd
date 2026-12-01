@echo off
rem kvsplice build.  Usage: build.cmd cpu | cuda
rem Env overrides:
rem   LLAMA_SRC          llama.cpp source tree (default: <scratch-root>\relay\src; e.g. <scratch-root>\relay-fa\src)
rem   LLAMA_BUILD_DIR    prebuilt llama.cpp build dir (optional; skips add_subdirectory)
rem   KVSPLICE_BUILD_DIR build output dir (default: <scratch-root>\relay\kvsplice-build-<cpu|cuda>)
setlocal
set KIND=%1
if "%KIND%"=="" set KIND=cpu
set OUTDIR=%KVSPLICE_BUILD_DIR%
if "%OUTDIR%"=="" set OUTDIR=%~dp0..\..\build\relay\kvsplice-build-%KIND%
set LLAMA_DIR=%LLAMA_SRC%
if "%LLAMA_DIR%"=="" set LLAMA_DIR=%~dp0..\..\build\relay\src
set LLAMA_DIR_CMAKE=%LLAMA_DIR:\=/%
if not exist "%OUTDIR%\tmp" mkdir "%OUTDIR%\tmp"
set TMP=%OUTDIR%\tmp
set TEMP=%OUTDIR%\tmp
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set SRC=%~dp0
set FLAGS=-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_SRC="%LLAMA_DIR_CMAKE%"
if not "%LLAMA_BUILD_DIR%"=="" set FLAGS=%FLAGS% -DLLAMA_BUILD_DIR="%LLAMA_BUILD_DIR:\=/%"
if "%KIND%"=="cuda" set FLAGS=%FLAGS% -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe"
if "%KIND%"=="cpu" set FLAGS=%FLAGS% -DGGML_CUDA=OFF
cmake -S "%SRC%." -B "%OUTDIR%" -G Ninja %FLAGS%
if errorlevel 1 goto :fail
cmake --build "%OUTDIR%" --target kvsplice -j 1
:fail
set RC=%ERRORLEVEL%
echo KVSPLICE_BUILD_EXIT=%RC%
endlocal & exit /b %RC%
