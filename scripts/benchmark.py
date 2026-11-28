"""
Measured performance of the tracking pipeline (camera -> person detection -> MediaPipe -> SMPL-X)
under a processing profile, optionally restricted to N CPU cores to imitate weaker hardware.

  python scripts/benchmark.py --profile balanced --duration 60
  python scripts/benchmark.py --profile low --cores 2 --width 320 --height 240 --source <photo/video/URL>
  python scripts/benchmark.py --source camera:win_hp_hd_camera      (a camera key, see calibrate_camera.py --list)

--source: "camera" (first camera found), "camera:<key>", an http MJPEG URL (phone), or a photo/video
file (a photo is looped with small jitter: repeatable, but easier than a real moving person).
Writes outputs/benchmarks/<timestamp>_<profile>.json and prints a table row.
Cloth/Blender rendering is NOT part of this run (Blender reports its own e2e_ms and cloth step time).
ponytail: --cores restricts the CPU only; it does not reproduce a slower clock, less RAM or a weaker GPU.
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.camera import camera_manager as cm          # noqa: E402
from src.camera.sources import CameraSpec            # noqa: E402
from src.camera.service import TrackingService       # noqa: E402
from src.camera.person_tracker import LOCKED         # noqa: E402


def make_spec(src: str, w: int, h: int, fps: int) -> CameraSpec:
    if src.startswith("camera"):
        cams = cm.discover_local()
        key = src.split(":", 1)[1] if ":" in src else None
        spec = next((c for c in cams if key is None or c.key == key), None)
        if spec is None:
            raise SystemExit(f"camera '{key}' not found")
    elif src.startswith("http"):
        spec = CameraSpec(key="bench_url", label=src, kind="network", device=src, connection="Wi-Fi phone", is_phone=True)
    else:
        spec = CameraSpec(key="bench_file", label=os.path.basename(src), kind="file", device=src, connection="File")
    spec.width, spec.height, spec.fps = w, h, fps
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="balanced", choices=["low", "balanced", "high", "auto"])
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--warmup", type=float, default=10)
    ap.add_argument("--source", default="camera")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cores", type=int, default=0, help="restrict to the first N logical CPUs")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    proc = psutil.Process()
    if a.cores:
        proc.cpu_affinity(list(range(a.cores)))
        import torch
        torch.set_num_threads(a.cores)
    spec = make_spec(a.source, a.width, a.height, a.fps)
    m = os.path.join(ROOT, "models")
    svc = TrackingService(os.path.join(m, "pose_landmarker_full.task"), os.path.join(m, "hand_landmarker.task"),
                          os.path.join(m, "face_landmarker.task"), camera_spec=spec, profile=a.profile,
                          stream_to_blender=False)
    if not svc.start_service():
        raise SystemExit(svc.status_message)

    # capture -> solved pose latency: watch for each new solved pose and compare with its capture time
    lat, fits, stop = [], [0], threading.Event()

    def watch():
        last = None
        while not stop.is_set():
            p = svc._smplx_params
            if p is not None and p is not last:
                last = p
                if p.get("capture_ts") and measuring.is_set():
                    lat.append((time.time() - p["capture_ts"]) * 1000)
                    fits[0] += 1
            time.sleep(0.002)
    measuring = threading.Event()
    threading.Thread(target=watch, daemon=True).start()

    time.sleep(a.warmup)                         # model load, cold solve, person lock
    cam0 = svc.camera.get_stats()["total_frames"]
    inf0 = svc.monitor.total_inferred_frames
    proc.cpu_percent()
    measuring.set()
    t0 = time.time()
    samples = {"tracking_fps": [], "capture_fps": [], "cpu": [], "rss_mb": [], "locked": [], "valid_joints": []}
    while time.time() - t0 < a.duration:
        time.sleep(1.0)
        _, _, _, _, s, _ = svc.get_ui_snapshot()
        samples["tracking_fps"].append(s["inference_fps"])
        samples["capture_fps"].append(s["capture_fps"])
        samples["cpu"].append(proc.cpu_percent() / psutil.cpu_count())   # % of the whole machine
        samples["rss_mb"].append(proc.memory_info().rss / 2**20)
        samples["locked"].append(s["selection"]["state"] == LOCKED or not s["selection"]["enabled"])
        samples["valid_joints"].append(s["smplx_valid_joints"])
    dt = time.time() - t0
    stop.set()
    cam_frames = svc.camera.get_stats()["total_frames"] - cam0
    inferred = svc.monitor.total_inferred_frames - inf0
    knobs, prof = svc.governor.knobs(), dict(mode=svc.governor.mode, rung=svc.governor.rung, last=svc.governor.last_change)
    svc.stop_service()

    L = np.array(lat) if lat else np.array([np.nan])
    res = {
        "label": a.label, "profile": prof, "knobs": knobs, "source": spec.label, "connection": spec.connection,
        "resolution": f"{svc.width}x{svc.height}", "cores": a.cores or psutil.cpu_count(), "duration_s": round(dt, 1),
        "machine": f"{psutil.cpu_count(logical=False)}C/{psutil.cpu_count()}T, {psutil.virtual_memory().total / 2**30:.0f} GB, no GPU used",
        "camera_fps": round(cam_frames / dt, 1),
        "tracking_fps": round(inferred / dt, 1),
        "tracking_fps_min": round(min(samples["tracking_fps"]), 1),
        "fit_hz": round(fits[0] / dt, 1),
        "capture_to_pose_ms": {"median": round(float(np.nanmedian(L)), 0), "p95": round(float(np.nanpercentile(L, 95)), 0)},
        "frames_skipped_pct": round(100 * (1 - inferred / max(1, cam_frames)), 1),
        "cpu_pct_machine": round(float(np.mean(samples["cpu"])), 0),
        "ram_peak_mb": round(max(samples["rss_mb"])),
        "ram_growth_mb": round(samples["rss_mb"][-1] - samples["rss_mb"][0]),
        "person_locked_pct": round(100 * float(np.mean(samples["locked"])), 0),
        "valid_joints_median": int(np.median(samples["valid_joints"])),
        "gpu": "N/A (CPU-only build)",
    }
    out_dir = os.path.join(ROOT, "outputs", "benchmarks")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{a.profile}_{a.cores or 'all'}c_{svc.width}x{svc.height}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"\n| {a.label or a.profile} | {res['cores']} | {res['resolution']} | {res['camera_fps']} | {res['tracking_fps']} "
          f"(min {res['tracking_fps_min']}) | {res['fit_hz']} | {res['capture_to_pose_ms']['median']:.0f} / "
          f"{res['capture_to_pose_ms']['p95']:.0f} | {res['cpu_pct_machine']:.0f}% | {res['ram_peak_mb']} | "
          f"{res['person_locked_pct']:.0f}% |")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
