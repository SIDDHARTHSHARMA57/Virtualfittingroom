"""
Calibrate the webcam (intrinsics + lens distortion) with a printed checkerboard.

  python scripts/calibrate_camera.py --list
  python scripts/calibrate_camera.py --camera win_hp_hd_camera --width 640 --height 480 --cols 9 --rows 6 --square 0.025
(phones too: each camera gets its own config/cameras/<key>.json)

--cols/--rows = INNER corners (a 10x7-square board has 9x6 inner corners); --square = square size in m.
Close the dashboard first (it holds the camera). Hold the board at different distances / angles /
image corners; SPACE captures a view when the corners are found (green), C calibrates (>= 12 views),
Q quits. Writes config/camera_intrinsics.json, which the tracking service and the Blender camera use.
Calibrate on the RAW (un-mirrored) frames; the service mirrors cx itself.
"""
import os
import json
import argparse

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "config", "camera_intrinsics.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=0.025)
    ap.add_argument("--camera", default="", help="camera key from the dashboard list (e.g. win_hp_hd_camera, "
                                                  "wifi_192_168_1_23_4747): saves to config/cameras/<key>.json")
    ap.add_argument("--list", action="store_true", help="list camera keys and exit")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, ROOT)
    from src.camera import camera_manager as cm
    from src.camera.sources import open_reader, orient
    cams = cm.discover_all()
    if a.list:
        for c in cams:
            print(f"{c.key:40s} [{c.connection}] {c.label}")
        return
    spec = next((c for c in cams if c.key == a.camera), None) if a.camera else None
    if a.camera and spec is None:
        raise SystemExit(f"Unknown camera key '{a.camera}'. Use --list.")
    if spec is None:
        spec = cams[0] if cams else None
    if spec is None:
        raise SystemExit("No camera found")
    spec.width, spec.height = a.width, a.height
    cap = open_reader(spec)
    if cap is None:
        raise SystemExit(f"Cannot open '{spec.label}' (is the dashboard still running?)")
    print(f"Calibrating '{spec.label}' ({spec.key})")

    pattern = (a.cols, a.rows)
    obj = np.zeros((a.cols * a.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = orient(frame, spec)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, pattern, corners, found)
        cv2.putText(view, f"views {len(obj_pts)}  SPACE=capture  C=calibrate  Q=quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("VFR camera calibration", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") and found:
            obj_pts.append(obj)
            img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
        elif k == ord("c") and len(obj_pts) >= 12:
            break
        elif k == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return
    cap.release()
    cv2.destroyAllWindows()

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    res = {"width": size[0], "height": size[1], "fx": float(K[0, 0]), "fy": float(K[1, 1]),
           "cx": float(K[0, 2]), "cy": float(K[1, 2]), "dist": dist.ravel().tolist(),
           "rms_px": float(rms), "views": len(obj_pts),
           "hfov_deg": float(np.degrees(2 * np.arctan(size[0] / (2 * K[0, 0]))))}
    cm.save_profile(spec.key, **res)            # this camera's own calibration
    out = cm.profile_path(spec.key)
    if not spec.is_phone and spec.kind == "local":  # keep the legacy file in sync for the built-in webcam
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"Saved {out}  (rms {rms:.2f} px; < 0.5 px is good, > 1 px: recapture)")


if __name__ == "__main__":
    main()
