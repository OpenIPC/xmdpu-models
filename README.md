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

Xiongmai never published a compiler for this accelerator. These are built
with OpenIPC/openxiongmai's `tools/xmdpu`, at the commit `openxiongmai.txt`
pins: an ONNX to XMV1 (`.dpu`) compiler, with a simulator that computes
what the chip does bit for bit (checked on an XM530V200 layer by layer and
on whole models). The `.dpu` runs on openxiongmai's runtime
(`libraries/libxmv200`), which is what majestic links; the vendor's runtime
is not a target.

## What the accelerator does and does not

From `tools/xmdpu`'s probes on the chip:

- Convolutions 1x1 and 3x3, stride 1 or 2, up to 512 channels,
  adds, 2x2 and 3x3 max pools; LeakyReLU as a lookup table the layer
  applies, which a YOLOv8 with LeakyReLU needs (SiLU would take a pass of
  its own).
- Its accumulator saturates at 16 bits, which bounds each layer's weight
  scale. Scales are powers of two, per tensor: one shift per layer.
- SPPF's 5x5 max pools and the 2x nearest upsamples are not the
  accelerator's; the runtime runs them on the CPU (`nn.c`'s own op codes).
  A concat costs nothing: its inputs are written side by side.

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

The models are 3 MB, more than an 8 MB flash has to spare, so they go on
the SD card with their `.json`, and majestic's `objectDetect.npuModel`
names the `.dpu`. Without one majestic runs the vendor's person detector,
which the firmware carries.

## Licence

AGPL-3.0 (`LICENSE`). The weights come from Ultralytics' YOLOv8, AGPL-3.0.
