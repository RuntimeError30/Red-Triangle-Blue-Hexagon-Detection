"""
Train YOLO to detect blue hexagons and red triangles.

Usage:
    # 1) generate data first:
    python generate_dataset.py --train 900 --val 150
    # 2) train:
    python train.py                       # defaults: yolov8n, 100 epochs, 640px
    python train.py --model yolov8s.pt --epochs 150 --imgsz 640
    python train.py --device 0            # use GPU 0 if available

Output weights land in:  runs/detect/<name>/weights/best.pt
Use that with detect_yolo.py.

Model choice for a drone / Jetson / Pi:
    yolov8n  -> fastest, smallest. Best for Raspberry Pi 5 / Jetson Orin Nano.
    yolov8s  -> a bit slower, more accurate. Fine on Orin Nano with TensorRT.
    For deployment, export to TensorRT (Jetson) or NCNN/ONNX (Pi):
        model.export(format='engine')   # TensorRT  (Jetson)
        model.export(format='ncnn')     # NCNN      (Raspberry Pi)
        model.export(format='onnx')     # portable
"""

import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt", help="base weights")
    ap.add_argument("--data", default="dataset.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="'cpu', '0', '0,1', etc.")
    ap.add_argument("--name", default="shapes")
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        name=a.name,
        patience=30,          # early-stop if no val improvement
        # --- augmentation: shapes are colour-critical, so DISABLE hue shift ---
        hsv_h=0.0,            # NO hue augmentation (would turn blue->purple etc.)
        hsv_s=0.3,            # mild saturation jitter ok
        hsv_v=0.4,            # value/brightness jitter ok
        degrees=180,          # full rotation (shapes can appear at any angle)
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        mosaic=1.0,
        plots=True,
    )
    metrics = model.val()
    print("\nValidation mAP50-95:", metrics.box.map)
    print("Validation mAP50   :", metrics.box.map50)
    print("Best weights at: runs/detect/%s/weights/best.pt" % a.name)


if __name__ == "__main__":
    main()
