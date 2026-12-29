# Source this file: `. tools/env.sh`
# Puts the Loup toolchain in $LOUP_HOME on PATH and the source tree on LOUPPATH.
_LFT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
LOUP_HOME="${LOUP_HOME:-$HOME/.loup}"
# a release says its version in BUILDINFO.txt; one that was built from source only by itself
_lft_found="$(sed -n 's/^version: //p' "$LOUP_HOME/BUILDINFO.txt" 2>/dev/null || true)"
[ -n "$_lft_found" ] || _lft_found="$("$LOUP_HOME/bin/loup" --version 2>/dev/null | sed -n 's/^loup \([0-9][^ ]*\).*/\1/p' || true)"
if [ -z "$_lft_found" ] || ! grep -qxF "version: $_lft_found" "$_LFT_ROOT/tools/toolchain-pin.txt"; then
    echo "tools/env.sh: found Loup ${_lft_found:-nowhere} in $LOUP_HOME, which is not in tools/toolchain-pin.txt" \
        "(see README.md, Building)" >&2
    unset _lft_found
    return 1 2>/dev/null || exit 1
fi
export PATH="$LOUP_HOME/bin:$PATH"
export LOUPPATH="$_LFT_ROOT/source${LOUPPATH:+:$LOUPPATH}"
unset _lft_found
