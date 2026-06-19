"""
Synthetic dataset generator for YOLO.

Classes:
    0 -> blue_hexagon
    1 -> red_triangle

Why synthetic? Blue hexagons and red triangles are simple solid-colour
polygons, so we can DRAW them at known positions and write perfect YOLO
labels automatically -- no manual annotation. We add heavy domain
randomization (rotation, scale, colour jitter, lighting, blur, noise) plus
DISTRACTOR shapes (e.g. green hexagons, blue triangles, red hexagons) that
get NO label. That forces the network to learn the *combination* of colour
AND shape rather than latching onto "anything blue" or "any triangle".

Output (Ultralytics layout):
    dataset/
        images/train/*.jpg      labels/train/*.txt
        images/val/*.jpg        labels/val/*.txt
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
IMG_SIZE = 640
OUT = Path("dataset")
CLASS_BLUE_HEX = 0
CLASS_RED_TRI = 1

# ----------------------------------------------------------------------------
# Shape drawing -- returns the polygon points so we can compute the bbox
# ----------------------------------------------------------------------------
def regular_polygon(center, radius, n_sides, angle):
    cx, cy = center
    pts = []
    for i in range(n_sides):
        theta = angle + i * (2 * np.pi / n_sides)
        pts.append([cx + radius * np.cos(theta), cy + radius * np.sin(theta)])
    return np.array(pts, dtype=np.float32)


def jitter_color(base_bgr, spread=22):
    """Add small per-channel variation to a base colour (simulates print/lighting)."""
    return tuple(int(np.clip(c + random.randint(-spread, spread), 0, 255)) for c in base_bgr)


# Base colours in BGR. Targets first, then distractor palette.
BLUE = (235, 70, 30)     # strong blue
RED = (40, 40, 220)      # strong red
DISTRACTOR_COLORS = {
    "green":  (60, 200, 60),
    "yellow": (40, 220, 230),
    "orange": (30, 130, 240),
    "purple": (200, 50, 120),
    "blue":   BLUE,        # blue, but used on NON-hexagon shapes
    "red":    RED,         # red, but used on NON-triangle shapes
    "cyan":   (220, 220, 40),
}


def draw_filled_poly(img, pts, color):
    cv2.fillPoly(img, [pts.astype(np.int32)], color)
    # subtle outline for realism / edge contrast
    cv2.polylines(img, [pts.astype(np.int32)], True,
                  tuple(int(c * 0.6) for c in color), thickness=random.randint(1, 3))


def bbox_from_pts(pts, w, h):
    """Axis-aligned YOLO bbox (normalized center x,y,w,h), clipped to image."""
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 2 or bh <= 2:
        return None
    cx, cy = x0 + bw / 2, y0 + bh / 2
    return (cx / w, cy / h, bw / w, bh / h)


# ----------------------------------------------------------------------------
# Background generators
# ----------------------------------------------------------------------------
def random_background(size):
    mode = random.choice(["solid", "gradient", "noise", "blobs"])
    if mode == "solid":
        bg = np.full((size, size, 3), random.randint(0, 255), np.uint8)
        bg[:] = [random.randint(0, 255) for _ in range(3)]
    elif mode == "gradient":
        c1 = np.array([random.randint(0, 255) for _ in range(3)], np.float32)
        c2 = np.array([random.randint(0, 255) for _ in range(3)], np.float32)
        t = np.linspace(0, 1, size).reshape(1, size, 1)
        row = (c1 * (1 - t) + c2 * t).astype(np.uint8)
        bg = np.repeat(row, size, axis=0)
        if random.random() < 0.5:
            bg = bg.transpose(1, 0, 2).copy()
    elif mode == "noise":
        bg = np.random.randint(0, 255, (size, size, 3), np.uint8)
        bg = cv2.GaussianBlur(bg, (0, 0), random.uniform(2, 9))
    else:  # blobs -- soft coloured patches, vaguely outdoor/ground-like
        bg = np.full((size, size, 3), 0, np.uint8)
        bg[:] = [random.randint(40, 180) for _ in range(3)]
        for _ in range(random.randint(4, 12)):
            cv2.circle(bg,
                       (random.randint(0, size), random.randint(0, size)),
                       random.randint(30, 200),
                       [random.randint(0, 255) for _ in range(3)],
                       -1)
        bg = cv2.GaussianBlur(bg, (0, 0), random.uniform(8, 25))
    return bg


# ----------------------------------------------------------------------------
# Post-process (applied to whole image for realism)
# ----------------------------------------------------------------------------
def augment(img):
    # brightness / contrast (simulates lighting)
    alpha = random.uniform(0.7, 1.3)   # contrast
    beta = random.uniform(-28, 28)     # brightness
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    # occasional motion-ish blur (drone movement)
    if random.random() < 0.35:
        k = random.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)
    # sensor noise
    if random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(3, 14), img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


# ----------------------------------------------------------------------------
# One image
# ----------------------------------------------------------------------------
def make_image(size=IMG_SIZE):
    img = random_background(size)
    labels = []

    # --- target shapes: 1-3 blue hexagons + 1-3 red triangles (sometimes zero)
    n_hex = random.choices([0, 1, 2, 3], weights=[1, 5, 3, 1])[0]
    n_tri = random.choices([0, 1, 2, 3], weights=[1, 5, 3, 1])[0]

    placements = []  # (kind, center, radius, angle)
    for _ in range(n_hex):
        placements.append(("hex", None, None, None))
    for _ in range(n_tri):
        placements.append(("tri", None, None, None))
    random.shuffle(placements)

    for kind, *_ in placements:
        r = random.randint(28, 130)
        cx = random.randint(r // 2, size - r // 2)
        cy = random.randint(r // 2, size - r // 2)
        ang = random.uniform(0, 2 * np.pi)
        if kind == "hex":
            pts = regular_polygon((cx, cy), r, 6, ang)
            draw_filled_poly(img, pts, jitter_color(BLUE))
            bb = bbox_from_pts(pts, size, size)
            if bb:
                labels.append((CLASS_BLUE_HEX, *bb))
        else:
            pts = regular_polygon((cx, cy), r, 3, ang)
            draw_filled_poly(img, pts, jitter_color(RED))
            bb = bbox_from_pts(pts, size, size)
            if bb:
                labels.append((CLASS_RED_TRI, *bb))

    # --- DISTRACTORS (no labels): wrong colour+shape combos, incl. the
    #     tricky cases of blue triangles and red hexagons.
    for _ in range(random.randint(2, 7)):
        r = random.randint(24, 120)
        cx = random.randint(r // 2, size - r // 2)
        cy = random.randint(r // 2, size - r // 2)
        ang = random.uniform(0, 2 * np.pi)
        n_sides = random.choice([3, 4, 5, 6, 6, 8])  # squares, pentagons, etc.

        # Pick a colour, but never (blue+hex) or (red+triangle) -> those are targets
        while True:
            cname = random.choice(list(DISTRACTOR_COLORS.keys()))
            if cname == "blue" and n_sides == 6:
                continue
            if cname == "red" and n_sides == 3:
                continue
            break
        pts = regular_polygon((cx, cy), r, n_sides, ang)
        draw_filled_poly(img, pts, jitter_color(DISTRACTOR_COLORS[cname]))

    img = augment(img)
    return img, labels


# ----------------------------------------------------------------------------
# Dataset build
# ----------------------------------------------------------------------------
def build(n_train=900, n_val=150, seed=0):
    random.seed(seed)
    np.random.seed(seed)
    for split, n in [("train", n_train), ("val", n_val)]:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, labels = make_image()
            stem = f"{split}_{i:05d}"
            cv2.imwrite(str(OUT / "images" / split / f"{stem}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, random.randint(70, 95)])
            with open(OUT / "labels" / split / f"{stem}.txt", "w") as f:
                for cls, cx, cy, bw, bh in labels:
                    f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        print(f"  {split}: {n} images")
    print(f"Dataset written to {OUT.resolve()}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=900)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("Generating synthetic dataset...")
    build(a.train, a.val, a.seed)
