#!/bin/sh
# Use WASI SDK clang++ with a wasm32-wasi sysroot.
set -eu
cd "$(dirname "$0")"
"${WASI_SDK_PATH:?Set WASI_SDK_PATH}/bin/clang++" -mexec-model=reactor \
  -fno-exceptions -O3 -s -std=c++17 -msimd128 \
  -Wl,--export=prepare -Wl,--export=init -Wl,--export=run -Wl,--export=samples \
  -Wl,--export=first -Wl,--export=textbuf -Wl,--export=lexptr \
  -Wl,-z,stack-size=1048576 -o long.wasm main.cpp
