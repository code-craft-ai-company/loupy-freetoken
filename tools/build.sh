#!/usr/bin/env bash
# Build one native program: tools/build.sh [entry [output]], by default source/cli.lphc -> build/ft.
#
# This runs the two steps of `loup build` by hand. `loup build` hands the program's LLVM IR to loup-llbe, which does
# not vectorise; the kernels are plain loops that depend on it (docs/design.md, "Kernels"). ARCH=x86-64 builds for
# processors without AVX2.
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
entry="${1:-source/cli.lphc}"
output="${2:-build/ft}"
work="build/work/$(basename "$output")"
mkdir -p "$work" "$(dirname "$output")"
loup-llvm "$entry" "$work/program.ll" grant=fs,proc,net,entropy profile=release >"$work/log" 2>&1 || { cat "$work/log"; exit 1; }
loup-llvm --emit-companion "$work/runtime.c" >/dev/null
"${LOUP_CLANG:-clang}" -O3 "-march=${ARCH:-x86-64-v3}" -fno-builtin -w -no-pie -Wl,-z,noexecstack \
    -o "$output" "$work/program.ll" "$work/runtime.c" -lm
