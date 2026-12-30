#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec proot-distro login debian --bind "$HOME/blood-seed:/seed" --bind "$PWD:/src" --work-dir /src -- env BLOOD_CC="$PREFIX/bin/clang" BLOOD_JOBS=1 /seed/blood "$@"
