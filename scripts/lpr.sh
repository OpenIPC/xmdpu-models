#!/bin/bash
# lpr.sh <xmdpu-dir> <out> <cache> <coco-images>: the licence-plate networks
# majestic reads plates with -- lpr_spotter, lpr_stn (with lpr_stn_head.bin)
# and lpr_rec -- and the decoder it runs on the CPU (lpr_dec.bin), from
# lpr-onnx in sources.txt, the same networks OpenIPC/sgsnpu-models,
# svpnpu-models and xmnpu-models compile for their NPUs; called by build.sh.
#
# The STN is split (stn_split.py: its head runs in float on the CPU) and the
# recognizer rewritten into what the accelerator computes (rec_dpu.py: one
# half, run on each). They are calibrated on synthetic plates pasted into
# COCO128 pictures (lpr_cal.py), not on photographs of real ones, and checked
# against FP32 on a second synthetic set (lpr_eval.md, which fails the build).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
xmdpu=$(readlink -f "$1") out=$(readlink -f "$2") cache=$(readlink -f "$3") coco=$(readlink -f "$4")
mkdir -p "$out/onnx"
tar -xzf "$cache/lpr-onnx-v1.tar.gz" -C "$out/onnx"
mv -f "$out/onnx/lpr_dec.bin" "$out/lpr_dec.bin"
# The recognizer's convolutions take their weights through Identity nodes;
# folding them changes no arithmetic, and the rewrites after expect it.
for m in lpr_spotter lpr_stn lpr_rec; do
	python3 -c "import onnx, onnxsim, sys; s, ok = onnxsim.simplify(onnx.load(sys.argv[1])); assert ok; onnx.save(s, sys.argv[1])" \
		"$out/onnx/$m.onnx"
done
python3 "$src/scripts/stn_split.py" "$out/onnx/lpr_stn.onnx" "$out/onnx/lpr_stn_convs.onnx" \
	"$out/lpr_stn_head.bin"
python3 "$src/scripts/rec_dpu.py" "$out/onnx/lpr_rec.onnx" "$out/onnx/lpr_rec_half.onnx"

unzip -qo -j -d "$cache" "$cache/dejavu-fonts-ttf-2.37.zip" \
	'dejavu-fonts-ttf-2.37/ttf/DejaVuSansCondensed-Bold.ttf'
font=$cache/DejaVuSansCondensed-Bold.ttf
rm -rf "${out:?}/lpr"
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/cal" 300 1
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/eval" 300 2
# The recognizer runs on each 32-row half: its calibration pictures are those.
python3 - "$out/lpr/cal/rec" "$out/lpr/cal/rec_half" <<'P'
import glob, os, sys
import numpy as np
os.makedirs(sys.argv[2], exist_ok=True)
for f in sorted(glob.glob(sys.argv[1] + "/*.npy")):
    a = np.load(f)
    for i in (0, 1):
        np.save("%s/%s_%d.npy" % (sys.argv[2], os.path.basename(f)[:-4], i),
                np.ascontiguousarray(a[32 * i:32 * (i + 1)]))
P

# The spotter takes pixels as they are, the camera's planes B, G, R; the STN
# and the recognizer (p - 128) / 128, their crops' planes Y, U, V in order.
python3 "$xmdpu/compile.py" "$out/onnx/lpr_spotter.onnx" "$out/lpr/cal/spot" \
	"$out/lpr_spotter.dpu" --input-norm 0,1
python3 "$xmdpu/compile.py" "$out/onnx/lpr_stn_convs.onnx" "$out/lpr/cal/stn" \
	"$out/lpr_stn.dpu" --input-norm 128,128 --input-order rgb
python3 "$xmdpu/compile.py" "$out/onnx/lpr_rec_half.onnx" "$out/lpr/cal/rec_half" \
	"$out/lpr_rec.dpu" --input-norm 128,128 --input-order rgb
python3 "$src/scripts/lpr_eval.py" "$xmdpu" "$out"
