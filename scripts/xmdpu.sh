#!/bin/bash
# xmdpu.sh <cache-dir>: OpenIPC/openxiongmai at the commit openxiongmai.txt
# pins, in <cache-dir>/openxiongmai; prints the compiler's directory
# (tools/xmdpu).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
read -r url ref < <(grep -v '^#' "$src/openxiongmai.txt")
oxm=$1/openxiongmai
mkdir -p "$1"
[ -d "$oxm/.git" ] || git clone -q "$url" "$oxm"
# by the commit itself, which GitHub serves whatever branch holds it
git -C "$oxm" fetch -q origin "$ref"
git -C "$oxm" checkout -q --detach "$ref"
echo "$oxm/tools/xmdpu"
