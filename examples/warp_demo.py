"""Apply a stored Scale-Optimal Warp (SOW) to a camera image and, optionally, detect on the warped canvas.

Examples
--------
Warp a KITTI frame and save the 640 x 224 canvas:
    python examples/warp_demo.py path/to/000123.png

Detect with SOW-trained weights and draw the boxes back on the camera image:
    python examples/warp_demo.py path/to/000123.png --weights path/to/sow_best.pt

The warp files in warps/ hold several warps: "optimal" is SOW, "optimal_y" is SOW on the rows only, "kde" is the
density (FOVEA-style) warp, "uniform" is the uniform stretch, and "optimal_960" (KITTI only) is SOW at 960 x 320.
Weights must come from a detector trained on images warped with the same warp (see the notebooks).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sow"))
from sepwarp import SepWarp  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="camera image (any size; the warp is defined on normalised coordinates)")
    ap.add_argument("--warps", default=str(ROOT / "warps" / "kitti_warps.json"), help="warp file (JSON)")
    ap.add_argument("--name", default="optimal", help="warp inside the file (default: optimal = SOW)")
    ap.add_argument("--weights", default=None, help="Ultralytics weights trained on SOW-warped images (optional)")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold for drawing")
    ap.add_argument("--out", default="sow_demo", help="output file prefix")
    a = ap.parse_args()

    warps = json.loads(Path(a.warps).read_text())
    w = SepWarp.from_json(warps[a.name])
    im = cv2.imread(a.image)
    if im is None:
        sys.exit(f"cannot read {a.image}")
    H, W = im.shape[:2]
    canvas = w.apply(im)  # out_h x out_w x 3, uint8
    cv2.imwrite(f"{a.out}_canvas.jpg", canvas)
    print(f"camera {W}x{H} -> canvas {w.out_w}x{w.out_h}; saved {a.out}_canvas.jpg")
    print(f"magnification (canvas px per camera px): columns {w.mag_x(np.linspace(0, 1, 1000), W).min():.2f}-"
          f"{w.mag_x(np.linspace(0, 1, 1000), W).max():.2f}, rows {w.mag_y(np.linspace(0, 1, 1000), H).min():.2f}-"
          f"{w.mag_y(np.linspace(0, 1, 1000), H).max():.2f}")
    if not a.weights:
        return

    from ultralytics import YOLO

    r = YOLO(a.weights).predict(canvas, imgsz=max(w.out_w, w.out_h), conf=a.conf, verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu().numpy()
    boxes = w.boxes_to_source(xyxy, W, H)  # exact inverse of the warp: canvas boxes -> camera boxes
    vis = im.copy()
    for (x1, y1, x2, y2), c, k in zip(boxes, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
        cv2.putText(vis, f"{r.names[k]} {c:.2f}", (int(x1), max(int(y1) - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 200, 255), 1)
    cv2.imwrite(f"{a.out}_detections.jpg", vis)
    print(f"{len(boxes)} detections mapped back to the camera image; saved {a.out}_detections.jpg")


if __name__ == "__main__":
    main()
