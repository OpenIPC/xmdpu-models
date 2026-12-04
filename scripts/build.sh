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
#   5. the licence-plate networks, built and checked the same way (lpr.sh,
#      lpr_eval.md)
#   6. SHA256SUMS
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "${1:-$src/out}")
cache=$src/.cache
mkdir -p "$cache" "$out/onnx"

bash "$src/scripts/fetch.sh" "$src/sources.txt" "$cache"
# The pictures, from the archive just checked, every build: an extraction
# or picture directory left from an earlier one is never trusted.
pics=$(mktemp -d "$cache/coco128.XXXXXX")
# gone however the build ends, a failed gate included
trap 'rm -rf "${pics:?}"' EXIT
unzip -qo -d "$pics" "$cache/coco128.zip"
rm -rf "${out:?}/images"
mkdir -p "$out/images/cal" "$out/images/eval"
grep -v '^#' "$src/images.txt" | while read -r set id _; do
	if [ -n "$set" ]; then
		cp "$pics/coco128/images/train2017/$id.jpg" "$out/images/$set/"
	fi
done

grep -v '^#' "$src/models.txt" | while read -r name weights h w keep _groups _flags; do
	if [ -n "$name" ]; then
		python3 "$src/scripts/export.py" "$cache/$weights" "$h" "$w" \
			"$keep" "$out/onnx/$name.onnx"
	fi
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

# The licence-plate networks, calibrated on plates pasted into coco128.
bash "$src/scripts/lpr.sh" "$xmdpu" "$out" "$cache" "$pics/coco128/images/train2017"

cd "$out" && sha256sum ./*.dpu lpr_stn_head.bin lpr_dec.bin | sed 's# \./# #' > SHA256SUMS && cat SHA256SUMS
