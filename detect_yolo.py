"""
Run a trained YOLO model to detect blue hexagons and red triangles.

Usage:
    python detect_yolo.py --weights runs/detect/shapes/weights/best.pt --image img.jpg
    python detect_yolo.py --weights best.pt --video clip.mp4 --save out.mp4
    python detect_yolo.py --weights best.pt --webcam 0
    python detect_yolo.py --weights best.pt --source "rtsp://..."        # network stream
    python detect_yolo.py --weights best.pt --source <GStreamer pipeline>  # see note

For a drone ground station receiving H.264 over SIYI HM30 via GStreamer, you
can either:
  (a) point --source at the appdsink/UDP that GStreamer exposes, or
  (b) read frames yourself with cv2.VideoCapture(<gst pipeline>, cv2.CAP_GSTREAMER)
      and call model(frame) per frame (the loop below shows the pattern).

Deploy tips:
  * Jetson Orin Nano: export to TensorRT for a big speedup
        yolo export model=best.pt format=engine half=True
        then --weights best.engine
  * Raspberry Pi 5: export to NCNN
        yolo export model=best.pt format=ncnn
        then --weights best_ncnn_model
"""

import argparse
import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--video")
    g.add_argument("--webcam", type=int)
    g.add_argument("--source", help="RTSP/UDP/GStreamer source string")
    ap.add_argument("--save", help="output path")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    model = YOLO(a.weights)

    # Single image -------------------------------------------------------
    if a.image:
        res = model(a.image, conf=a.conf, imgsz=a.imgsz)[0]
        annotated = res.plot()
        for b in res.boxes:
            cls = model.names[int(b.cls)]
            xyxy = b.xyxy[0].tolist()
            print(f"{cls:14s} conf={float(b.conf):.2f}  box={[round(v) for v in xyxy]}")
        if a.save:
            cv2.imwrite(a.save, annotated); print("saved", a.save)
        if a.show:
            cv2.imshow("yolo", annotated); cv2.waitKey(0); cv2.destroyAllWindows()
        return

    # Video / webcam / stream -------------------------------------------
    src = a.video or a.webcam or a.source
    cap = cv2.VideoCapture(src)
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model(frame, conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
        annotated = res.plot()
        if a.save:
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         30, (w, h))
            writer.write(annotated)
        if a.show:
            cv2.imshow("yolo", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release(); print("saved", a.save)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
