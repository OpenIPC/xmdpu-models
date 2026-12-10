#!/bin/bash
# lpr.sh <xmdpu-dir> <out> <cache> <coco-images>: the licence-plate model
# majestic reads plates with, a named set (lpr_set.py) -- lpr-world-v2.json,
# its manifest, naming lpr-world-v2-stn.dpu with lpr-world-v2-stn_head.bin,
# lpr-world-v2-rec.dpu, the decoder it runs on the CPU
# (lpr-world-v2-dec.bin), its country head (lpr-world-v2-region.bin) and the
# spotter lpr-spotter-v13b.dpu -- from lpr-world-v2-onnx in sources.txt, the
# same networks OpenIPC/sgsnpu-models, svpnpu-models and nvtnpu-models
# compile for their NPUs; called by build.sh. Built under working names
# (lpr_rec.dpu, ...), handed back under the set's at the end.
#
# The STN is split (stn_split.py: its head runs in float on the CPU) and the
# recognizer rewritten into what the accelerator computes (rec_dpu.py: whole,
# each of its streams two outputs, joined by the camera). They are calibrated
# on synthetic plates pasted into COCO128 pictures (lpr_cal.py), not on
# photographs of real ones, and checked against FP32 on a second synthetic
# set (lpr_eval.md, which fails the build).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
xmdpu=$(readlink -f "$1") out=$(readlink -f "$2") cache=$(readlink -f "$3") coco=$(readlink -f "$4")
mkdir -p "$out/onnx"
tar -xzf "$cache/lpr-world-v2-onnx.tar.gz" -C "$out/onnx"
python3 "$src/scripts/lpr_set.py" in "$out"
# The recognizer's convolutions take their weights through Identity nodes;
# folding them changes no arithmetic, and the rewrites after expect it.
for m in lpr_spotter lpr_stn lpr_rec; do
	python3 -c "import onnx, onnxsim, sys; s, ok = onnxsim.simplify(onnx.load(sys.argv[1])); assert ok; onnx.save(s, sys.argv[1])" \
		"$out/onnx/$m.onnx"
done
python3 "$src/scripts/stn_split.py" "$out/onnx/lpr_stn.onnx" "$out/onnx/lpr_stn_convs.onnx" \
	"$out/lpr_stn_head.bin"
python3 "$src/scripts/rec_dpu.py" "$out/onnx/lpr_rec.onnx" "$out/onnx/lpr_rec_dpu.onnx"

unzip -qo -j -d "$cache" "$cache/dejavu-fonts-ttf-2.37.zip" \
	'dejavu-fonts-ttf-2.37/ttf/DejaVuSansCondensed-Bold.ttf'
font=$cache/DejaVuSansCondensed-Bold.ttf
rm -rf "${out:?}/lpr"
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/cal" 300 1
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/eval" 300 2
# The spotter takes pixels as they are, the camera's planes B, G, R; the STN
# and the recognizer (p - 128) / 128, their crops' planes Y, U, V in order.
python3 "$xmdpu/compile.py" "$out/onnx/lpr_spotter.onnx" "$out/lpr/cal/spot" \
	"$out/lpr_spotter.dpu" --input-norm 0,1
python3 "$xmdpu/compile.py" "$out/onnx/lpr_stn_convs.onnx" "$out/lpr/cal/stn" \
	"$out/lpr_stn.dpu" --input-norm 128,128 --input-order rgb
python3 "$xmdpu/compile.py" "$out/onnx/lpr_rec_dpu.onnx" "$out/lpr/cal/rec" \
	"$out/lpr_rec.dpu" --input-norm 128,128 --input-order rgb
python3 "$src/scripts/lpr_eval.py" "$xmdpu" "$out"
python3 "$src/scripts/lpr_set.py" out "$out" .dpu
