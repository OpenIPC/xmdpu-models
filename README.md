# xmdpu-models

Object detectors compiled for the CNN accelerator of Xiongmai's XM530V200
(the V200 series' `/dev/nn`, the vendor's "xmdpu"), for majestic's object
detection on OpenIPC firmware.

| model | input | classes | one inference on an XM530V200 |
|---|---|---|---|
| `yolov8n.dpu` | 640x384, planes B, G, R | person, bicycle, car, motorcycle, bus, truck, cat, dog | 188 ms (145 on the accelerator) |

`yolov8n` is OpenIPC/xmnpu-models' LeakyReLU fine-tune of Ultralytics' COCO
YOLOv8n, cut to the eight classes (release `yolov8n-lrelu-c8-v1`; 45.6 COCO
val2017 mAP50-95 over them, stock 46.1). Exported without its decode/NMS head
(`scripts/export.py`, xmnpu-models'): six int8 outputs, a 64-channel DFL box
map and a class map per stride (8, 16, 32), each at a power-of-two scale
with its rows padded to 16 bytes. Decoding is the consumer's job --
majestic's object detection on OpenIPC firmware.

## Licence plates

| file | input | what |
|---|---|---|
| `lpr_spotter.dpu` | 416x256, planes B, G, R | finds plates as oriented boxes (stride 8 and 16) |
| `lpr_stn.dpu`, `lpr_stn_head.bin` | 130x70, planes Y, U, V | the 20 control points that straighten a plate |
| `lpr_rec.dpu` | 128x32, planes Y, U, V | half of the recognizer: features and their attention projection |
| `lpr_dec.bin` | | the attention decoder, float32, run on the CPU |

For majestic's licence-plate reading (its `lpr` settings), the networks
OpenIPC/sgsnpu-models, svpnpu-models and xmnpu-models compile for their NPUs
(`lpr-onnx-v1.tar.gz` in `sources.txt`), calibrated on synthetic plates
(`scripts/lpr_cal.py`, `scripts/lpr.py`, xmnpu-models') and checked against
FP32 by `scripts/lpr_eval.py`, whose gate fails the build (`lpr_eval.md`).
The accelerator's kernels and strides are square and a layer takes at most
768 channels, so two networks are rewritten, each checked in FP32 against
the original by the script that makes it:

- **The STN is split** (`scripts/stn_split.py`): its convolutions are
  `lpr_stn.dpu`; the average over their maps and the two fully connected
  layers after it are `lpr_stn_head.bin`, which majestic runs in float.
- **The recognizer** (`scripts/rec_dpu.py`) is one half of itself, run by
  majestic on each 32-row half; its stride-(2, 1) layers run at stride 1
  and a slice keeps the even rows; its 1x13 convolutions are 1x1
  convolutions over thirteen moved copies of their input, in groups of 768
  channels, added; its 4x1 average runs on the CPU.

Against FP32 on 300 synthetic plates the spotter finds 181 of the 193 FP32
finds, and the recognizer reads the same text on 97 of the 103 FP32 reads
right. On an XM530V200 the three networks take 126 ms a look.

## How these are built

Xiongmai never published a compiler for this accelerator. These are built
with OpenIPC/openxiongmai's `tools/xmdpu`, at the commit `openxiongmai.txt`
pins: an ONNX to XMV1 (`.dpu`) compiler, with a simulator that computes
what the chip does bit for bit (checked on an XM530V200 layer by layer and
on whole models). The `.dpu` runs on openxiongmai's runtime
(`libraries/libxmv200`), which is what majestic links; the vendor's runtime
is not a target.

## What the accelerator does and does not

From `tools/xmdpu`'s probes on the chip:

- Convolutions 1x1 and 3x3, stride 1 or 2, depthwise ones too, up to 768
  channels in and out; adds (without a ReLU), 2x2 and 3x3 max pools;
  LeakyReLU as a lookup table the layer applies, which a YOLOv8 with
  LeakyReLU needs (SiLU would take a pass of its own).
- Kernels and strides are square: a stride (2, 1), a 1x13 or a 5x5 kernel
  hung it or left it computing wrong.
- Its accumulator saturates at 16 bits, which bounds each layer's weight
  scale. Scales are powers of two, per tensor: one shift per layer.
- SPPF's 5x5 max pools, the 2x nearest upsamples, and the slices, padding
  and average the plate recognizer needs are not the accelerator's; the
  runtime runs them on the CPU (`nn.c`'s own op codes). A concat costs
  nothing: its inputs are written side by side.

## Quantisation

Post-training, on the 24 calibration pictures in `images.txt` (coco128).
Each tensor's fixed point is the one with the least squared error on them;
each layer's weights likewise, within the accumulator's bound; biases are
corrected for the mean error the rounded weights add. The class maps get
fixed point 3 (`models.txt`): only logits near the threshold matter.

`eval.md` (each release) is the int8 model, simulated, against FP32 on the
8 eval pictures: every output's cosine similarity and whether every
detection at 0.5 or above on either side is matched on the other. On COCO
val2017, grouped as majestic groups them, the balanced preset's F1:

| | FP32 | int8 |
|---|---|---|
| human | 0.717 | 0.711 |
| vehicle | 0.592 | 0.574 |
| animal | 0.730 | 0.722 |

## Building

```
pip install -c constraints.txt -r requirements-export.txt -r requirements-compile.txt
bash scripts/build.sh out
```

downloads the pinned weights and pictures (`sources.txt`, `images.txt`),
exports, fetches the compiler, compiles and checks, into `out/`. No camera
and no vendor software is needed.

A release is built by the `release` workflow, by hand: build, then each
model's int8 detections on all of COCO val2017 in the simulator, in eight
shards (`scripts/sim_dets.py`), the presets' operating points from them
(`scripts/operating_points.py` -> `<model>.json`, which majestic reads
beside the model) and each model's `"model"` block (`manifests.json`,
`scripts/manifest.py`), then the release with `SHA256SUMS`.

## On the camera

The models are larger than an 8 MB flash has to spare, so they go on the SD
card: `yolov8n.dpu` with its `.json`, named by majestic's
`objectDetect.npuModel` (without one majestic runs the vendor's person
detector, which the firmware carries); the plate files in one directory,
named by `lpr.modelDir`.

## Licence

AGPL-3.0 (`LICENSE`). The weights come from Ultralytics' YOLOv8, AGPL-3.0.
