"""
Classical (no-training) detector for BLUE HEXAGON and RED TRIANGLE.

How it works:
    1. Convert to HSV and threshold for blue / red (red wraps the hue circle,
       so it needs two ranges).
    2. Clean the masks with morphology.
    3. Find contours, approximate each to a polygon (cv2.approxPolyDP).
    4. Count vertices: 3 -> triangle, 6 -> hexagon.
    5. Reject junk with area / solidity / convexity filters.

Strengths : zero training, runs anywhere, instant, very light on a Pi/Jetson.
Weakness  : sensitive to lighting & HSV thresholds; struggles with heavy
            perspective skew, motion blur, or partial occlusion. For those,
            use the trained YOLO model (detect_yolo.py). Many teams run BOTH
            and fuse the results.

Usage:
    python classical_detector.py --image path/to/img.jpg
    python classical_detector.py --video path/to/clip.mp4
    python classical_detector.py --webcam 0
    python classical_detector.py --image img.jpg --tune     # live HSV sliders
"""

import argparse
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# HSV ranges (OpenCV H is 0-179). Tune these for YOUR lighting/markers.
# ---------------------------------------------------------------------------
BLUE_LOW = np.array([95, 80, 50])
BLUE_HIGH = np.array([135, 255, 255])

# Red is split across the 0/180 wrap-around.
RED_LOW_1 = np.array([0, 90, 50])
RED_HIGH_1 = np.array([10, 255, 255])
RED_LOW_2 = np.array([168, 90, 50])
RED_HIGH_2 = np.array([180, 255, 255])

MIN_AREA = 700          # ignore specks (px^2 at processing resolution)
MIN_SOLIDITY = 0.85     # contour_area / convex_hull_area  (filled, convex shapes)
APPROX_EPS = 0.035      # polygon approximation tolerance (fraction of perimeter)

COLORS = {"blue_hexagon": (0, 255, 0), "red_triangle": (0, 255, 255)}


def color_mask(hsv, which):
    if which == "blue":
        m = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    else:  # red
        m = cv2.inRange(hsv, RED_LOW_1, RED_HIGH_1) | cv2.inRange(hsv, RED_LOW_2, RED_HIGH_2)
    # morphology: close holes, drop noise
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return m


def find_shapes(mask, want_vertices, label):
    """Return list of (label, (x,y,w,h), confidence) for shapes with N vertices."""
    out = []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue
        solidity = area / hull_area
        if solidity < MIN_SOLIDITY:           # holes / concave blobs -> reject
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, APPROX_EPS * peri, True)
        n = len(approx)

        # Allow the true count +/-1 to tolerate noise on one corner.
        if want_vertices == 3 and n not in (3, 4):
            continue
        if want_vertices == 6 and n not in (5, 6, 7):
            continue

        # confidence proxy: how convex + how close the vertex count is to target
        vtx_score = 1.0 - abs(n - want_vertices) / want_vertices
        conf = float(np.clip(0.5 * solidity + 0.5 * vtx_score, 0, 1))

        x, y, w, h = cv2.boundingRect(approx)
        out.append((label, (x, y, w, h), conf, approx))
    return out


def detect(frame):
    """Run detection on a BGR frame. Returns list of detections."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dets = []
    dets += find_shapes(color_mask(hsv, "blue"), 6, "blue_hexagon")
    dets += find_shapes(color_mask(hsv, "red"), 3, "red_triangle")
    return dets


def draw(frame, dets):
    for label, (x, y, w, h), conf, approx in dets:
        col = COLORS[label]
        cv2.polylines(frame, [approx], True, col, 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), col, 1)
        txt = f"{label} {conf:.2f}"
        cv2.putText(frame, txt, (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return frame


# ---------------------------------------------------------------------------
# Optional: interactive HSV tuner (super handy for matching your real markers)
# ---------------------------------------------------------------------------
def tune(image_path):
    img = cv2.imread(image_path)
    cv2.namedWindow("tune")
    for n, v in [("bH_lo", 95), ("bH_hi", 135), ("rH1_hi", 10), ("rH2_lo", 168),
                 ("S_lo", 80), ("V_lo", 50)]:
        cv2.createTrackbar(n, "tune", v, 180, lambda x: None)
    while True:
        bH_lo = cv2.getTrackbarPos("bH_lo", "tune")
        bH_hi = cv2.getTrackbarPos("bH_hi", "tune")
        rH1_hi = cv2.getTrackbarPos("rH1_hi", "tune")
        rH2_lo = cv2.getTrackbarPos("rH2_lo", "tune")
        S_lo = cv2.getTrackbarPos("S_lo", "tune")
        V_lo = cv2.getTrackbarPos("V_lo", "tune")
        global BLUE_LOW, BLUE_HIGH, RED_HIGH_1, RED_LOW_2
        BLUE_LOW = np.array([bH_lo, S_lo, V_lo]); BLUE_HIGH = np.array([bH_hi, 255, 255])
        RED_HIGH_1 = np.array([rH1_hi, 255, 255]); RED_LOW_2 = np.array([rH2_lo, S_lo, V_lo])
        out = draw(img.copy(), detect(img))
        cv2.imshow("tune", out)
        if cv2.waitKey(30) & 0xFF == 27:  # ESC
            break
    cv2.destroyAllWindows()
    print(f"BLUE_LOW={BLUE_LOW.tolist()} BLUE_HIGH={BLUE_HIGH.tolist()}")
    print(f"RED ranges -> H1_hi={rH1_hi}, H2_lo={rH2_lo}, S_lo={S_lo}, V_lo={V_lo}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--video")
    g.add_argument("--webcam", type=int)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--save", help="output path (image or video)")
    a = ap.parse_args()

    if a.image and a.tune:
        tune(a.image); return

    if a.image:
        img = cv2.imread(a.image)
        out = draw(img.copy(), detect(img))
        if a.save:
            cv2.imwrite(a.save, out); print("saved", a.save)
        else:
            cv2.imshow("detect", out); cv2.waitKey(0); cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(a.video if a.video else a.webcam)
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = draw(frame, detect(frame))
        if a.save:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         30, (w, h))
            writer.write(out)
        else:
            cv2.imshow("detect", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release(); print("saved", a.save)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
