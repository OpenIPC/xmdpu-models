#!/bin/bash
# build.sh [out-dir]
#
# The whole build, the same here and in .github/workflows/release.yml:
#   1. download the pinned weights and images (sources.txt), check their hashes
#   2. export each model in models.txt to head-less ONNX (export.py, this host's
#      Python with requirements-export.txt installed)
#   3. fetch the compiler, OpenIPC/openxiongmai's tools/xmdpu, at the commit
#      openxiongmai.txt pins, and compile each model to <name>.dpu on the
#      calibration pictures (requirements-compile.txt)
#   4. check each against FP32 on the eval pictures, with the compiler's
#      simulator, which is bit-exact with the XM530V200 (eval.md)
#   5. SHA256SUMS
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "${1:-$src/out}")
cache=$src/.cache
mkdir -p "$cache" "$out/onnx" "$out/images/cal" "$out/images/eval"

bash "$src/scripts/fetch.sh" "$src/sources.txt" "$cache"
[ -d "$cache/coco128" ] || unzip -qo -d "$cache" "$cache/coco128.zip"
grep -v '^#' "$src/images.txt" | while read -r set id _; do
	[ -n "$set" ] && cp "$cache/coco128/images/train2017/$id.jpg" "$out/images/$set/"
done

grep -v '^#' "$src/models.txt" | while read -r name weights h w keep _groups _flags; do
	[ -n "$name" ] && python3 "$src/scripts/export.py" "$cache/$weights" "$h" "$w" \
		"$keep" "$out/onnx/$name.onnx"
done

xmdpu=$(bash "$src/scripts/xmdpu.sh" "$cache")

echo "| model | picture | output cosine against FP32 | FP32 | int8 | |" > "$out/eval.md"
echo "|---|---|---|---|---|---|" >> "$out/eval.md"
grep -v '^#' "$src/models.txt" | while read -r name _weights _h _w _keep _groups flags; do
	[ -n "$name" ] || continue
	args=()
	for f in ${flags//,/ }; do args+=("$f"); done
	python3 "$xmdpu/compile.py" "$out/onnx/$name.onnx" "$out/images/cal" \
		"$out/$name.dpu" "${args[@]}"
	python3 "$xmdpu/evaluate.py" "$out/onnx/$name.onnx" "$out/$name.dpu" \
		"$out/images/eval" --md "$name" >> "$out/eval.md"
done
cat "$out/eval.md"

cd "$out" && sha256sum ./*.dpu | sed 's# \./# #' > SHA256SUMS && cat SHA256SUMS
