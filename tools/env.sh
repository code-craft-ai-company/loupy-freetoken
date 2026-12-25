# Source this file: `. tools/env.sh`
# Puts the pinned Loup toolchain on PATH and the source tree on LOUPPATH.
_LFT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
LOUP_HOME="${LOUP_HOME:-$HOME/.loup}"
_lft_want="$(sed -n 's/^version: //p' "$_LFT_ROOT/tools/toolchain-pin.txt")"
if ! grep -qx "version: $_lft_want" "$LOUP_HOME/BUILDINFO.txt" 2>/dev/null; then
    echo "tools/env.sh: Loup $_lft_want is not installed in $LOUP_HOME (see README.md, Building)" >&2
    return 1 2>/dev/null || exit 1
fi
export PATH="$LOUP_HOME/bin:$PATH"
export LOUPPATH="$_LFT_ROOT/source${LOUPPATH:+:$LOUPPATH}"
unset _lft_want
