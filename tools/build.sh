#!/usr/bin/env bash
# Build one native program: tools/build.sh [entry [output]], by default source/cli.lphc -> build/ft.
#
# This runs the two steps of `loup build` by hand. `loup build` hands the program's LLVM IR to loup-llbe, which does
# not vectorise; the loops outside of the assembly tiles depend on it (docs/design.md, "Kernels").
#
# ARCH is what the program may use: x86-64-v4 (AVX-512) or x86-64-v3 (AVX2), by default the best that this machine has.
# Give ARCH=x86-64-v3 for a program that also runs on others, and ARCH=x86-64 for processors without AVX2.
# The matrix tiles are not affected: they are chosen when the program starts.
#
# INCREMENTAL=1 is for work on the source: the bootstrap compiler makes an object for each module, and compiles only
# those that changed since the last time. It needs a build of Loup's main (README.md, Building).
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
entry="${1:-source/cli.lphc}"
output="${2:-build/ft}"
if [ -z "${ARCH:-}" ]; then
    ARCH=x86-64-v3
    if [ "$(grep -m1 ^flags /proc/cpuinfo | grep -owE 'avx512(f|bw|cd|dq|vl)' | sort -u | wc -l)" = 5 ]; then ARCH=x86-64-v4; fi
fi
# clang keeps to 256-bit vectors by default; the wide ones are half as fast again here
wide=()
if [ "$ARCH" = x86-64-v4 ]; then wide=(-Xclang -target-feature -Xclang -prefer-256-bit); fi
work="build/work/$(basename "$output")"
mkdir -p "$work" "$(dirname "$output")"
if [ "${INCREMENTAL:-0}" = 1 ]; then
    # The compiler takes no options for clang, so this stands in for it. The cache notices when it changes.
    tool="$PWD/build/work/clang-$ARCH"
    printf '#!/bin/sh\nexec "%s" "$@" -O3 -march=%s %s -fno-builtin -w\n' "${LOUP_CLANG:-clang}" "$ARCH" "${wide[*]}" \
        >"$tool"
    chmod +x "$tool"
    LOUP_CLANG="$tool" loup-bootstrap build --target native --backend llvm --lto off --separate \
        -o "$output" "$entry" >"$work/log" 2>&1 || { cat "$work/log"; exit 1; }
    grep -a 'units' "$work/log" || true
    exit
fi
loup-llvm "$entry" "$work/program.ll" grant=fs,proc,net,entropy profile=release >"$work/log" 2>&1 || { cat "$work/log"; exit 1; }
loup-llvm --emit-companion "$work/runtime.c" >/dev/null
"${LOUP_CLANG:-clang}" -O3 "-march=$ARCH" "${wide[@]}" -fno-builtin -w -no-pie -Wl,-z,noexecstack \
    -o "$output" "$work/program.ll" "$work/runtime.c" -lm
