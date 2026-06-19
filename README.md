# Blue Hexagon / Red Triangle Detector

Two complementary detectors for finding **blue hexagons** and **red triangles**
(and nothing else):

| Approach | File | Training? | Best when |
|---|---|---|---|
| **Classical CV** | `classical_detector.py` | none | clean, well-lit, separated shapes; very light/fast |
| **Deep learning (YOLO)** | `train.py` + `detect_yolo.py` | yes | messy real-world footage: occlusion, perspective, motion blur, odd lighting |

Many teams run **both** and fuse the outputs (classical as a fast prefilter,
YOLO to confirm and to catch the hard cases classical misses).

---

## 1. Quickstart — Classical (works immediately, no training)

```bash
pip install opencv-python numpy

python classical_detector.py --image your_image.jpg          # show result
python classical_detector.py --video clip.mp4 --save out.mp4  # process a video
python classical_detector.py --webcam 0                       # live camera
python classical_detector.py --image your_image.jpg --tune    # live HSV sliders
```

**How it works:** HSV color thresholding (blue + red, where red wraps the hue
circle) → morphological cleanup → contour → `approxPolyDP` vertex count
(3 = triangle, 6 = hexagon) → solidity/convexity filters to reject junk.

**Tuning for your real markers:** lighting changes the HSV values you need.
Run with `--tune` on a representative photo, drag the sliders until only your
targets light up, then paste the printed values into the constants at the top
of `classical_detector.py` (`BLUE_LOW`, `BLUE_HIGH`, `RED_*`).

**Known weakness:** two same-color shapes that overlap can merge into one
contour whose vertex count is wrong (e.g. two blue squares → false "hexagon").
That's where YOLO wins.

---

## 2. Quickstart — YOLO (deep learning)

```bash
pip install ultralytics

# Step 1: generate the synthetic training set (no manual labeling needed)
python generate_dataset.py --train 900 --val 150

# Step 2: train (downloads pretrained yolov8n.pt automatically on a normal machine)
python train.py --epochs 100 --imgsz 640              # CPU ok but slow
python train.py --epochs 100 --imgsz 640 --device 0   # GPU (much faster)

# Step 3: run inference with the trained weights
python detect_yolo.py --weights runs/detect/shapes/weights/best.pt --image img.jpg
python detect_yolo.py --weights runs/detect/shapes/weights/best.pt --video clip.mp4 --save out.mp4
python detect_yolo.py --weights runs/detect/shapes/weights/best.pt --webcam 0
```

### Why synthetic data?
Blue hexagons and red triangles are solid-color regular polygons, so we can
**draw** them at known positions and write **perfect YOLO labels
automatically** — zero manual annotation. The generator adds:

- **Domain randomization:** random backgrounds, scale, full rotation, color
  jitter, lighting, blur, sensor noise — so the model generalizes to real
  footage.
- **Distractor shapes with no label:** green hexagons, blue triangles, red
  squares, pentagons, etc. This is the important part — it forces the network
  to learn *blue **AND** hexagon together*, not "anything blue" or "any
  triangle."

### Important training detail
`train.py` sets `hsv_h=0.0` to **disable hue augmentation**. YOLO's default hue
jitter would turn blue→purple and red→orange, destroying the exact color signal
this task depends on. Saturation/brightness jitter stay on; rotation is set to
full 180° because the shapes can appear at any angle.

---

## 3. Deploying on the drone hardware

**Jetson Orin Nano** — export to TensorRT for a large speedup:
```bash
yolo export model=runs/detect/shapes/weights/best.pt format=engine half=True
python detect_yolo.py --weights runs/detect/shapes/weights/best.engine --source 0
```

**Raspberry Pi 5** — export to NCNN:
```bash
yolo export model=runs/detect/shapes/weights/best.pt format=ncnn
python detect_yolo.py --weights runs/detect/shapes/weights/best_ncnn_model --source 0
```

**GStreamer / SIYI HM30 ground station** — read the H.264 stream straight into
OpenCV and feed frames to the model:
```python
import cv2
from ultralytics import YOLO
model = YOLO("best.engine")   # or best.pt / best_ncnn_model

gst = ("udpsrc port=5600 ! application/x-rtp,encoding-name=H264 ! rtph264depay ! "
       "h264parse ! avdec_h264 ! videoconvert ! appsink")        # adjust to your pipeline
cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model(frame, conf=0.35, verbose=False)[0]
    for b in res.boxes:
        cls = model.names[int(b.cls)]
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        # -> hand off (cls, bbox center) to your mission logic
```

---

## 4. Adapting to other shapes / colors

Everything keys off two places:

- **Shapes:** in `generate_dataset.py`, `regular_polygon(center, radius,
  n_sides, angle)` draws any regular polygon. Change `n_sides` (4 = square,
  5 = pentagon, ...) and the target colors (`BLUE`, `RED`), and update the
  distractor list so the new targets aren't accidentally drawn as distractors.
- **Class names:** in `dataset.yaml` and the `CLASS_*` constants.

For the classical detector, change the `want_vertices` value passed to
`find_shapes` (4 for squares, etc.) and the HSV ranges.

> Note: if this is for TEKNOFEST Mission 2, the 2026 rulebook targets are two
> **colored squares**, not hexagon/triangle — so you'd set `n_sides=4` and the
> two colors you need, and use `want_vertices=4` in the classical path.

---

## 5. Files

```
generate_dataset.py   synthetic dataset generator (auto YOLO labels)
train.py              YOLO training (sensible color-safe augmentation defaults)
detect_yolo.py        YOLO inference: image / video / webcam / RTSP / GStreamer
classical_detector.py no-training HSV + polygon detector (+ live HSV tuner)
dataset.yaml          YOLO dataset config (class names + paths)
models/               demo weights from a short CPU run (see note below)
examples/             sample outputs from both detectors
```

### About the included demo weights
`models/blue_hex_red_tri_DEMO.pt` came from a short **from-scratch CPU** run
(the build sandbox couldn't download pretrained weights). It reaches ~0.60
mAP50 — good enough to verify the inference plumbing, but it still
double-boxes and occasionally calls a blue pentagon a hexagon. **Retrain on
your machine** with pretrained `yolov8n.pt` + GPU + the full 900-image set for
100 epochs and these issues disappear. Use the demo weights only to confirm
`detect_yolo.py` runs end to end.
```bash
python detect_yolo.py --weights models/blue_hex_red_tri_DEMO.pt --image examples/test.jpg --imgsz 320
```
