"""
Camera sources behind one interface: every source yields BGR frames through `open_reader(spec)`,
so tracking, retargeting and rendering never care where frames come from.

kinds
  local    a camera the OS exposes (built-in/USB webcam, Windows Phone Link "Connected Camera",
           Linux V4L2 device incl. a v4l2loopback fed by scrcpy from a USB phone)
  network  a phone streaming MJPEG over Wi-Fi (IP Webcam, DroidCam, ...): read with a minimal
           multipart parser that always returns the NEWEST complete JPEG (no buffering latency)
  file     a video file or a still image looped with small jitter (repeatable tests/benchmarks)
"""
import os
import sys
import time
import threading
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class CameraSpec:
    key: str                      # stable id, also names the calibration profile (config/cameras/<key>.json)
    label: str                    # human readable
    kind: str = "local"           # local | network | file
    index: Optional[int] = None   # local: OpenCV device index (Windows) ...
    device: str = ""              # local: /dev/videoN (Linux); network: URL; file: path
    connection: str = "Built-in/USB"  # Built-in/USB, USB (phone), Wi-Fi (phone), Phone Link, File
    is_phone: bool = False
    width: int = 640
    height: int = 480
    fps: int = 30
    rotate: int = 0               # 0/90/180/270 clockwise (phones held in portrait)
    mirror: bool = True           # flip horizontally for the mirror view (front camera apps may pre-mirror)
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return CameraSpec(**{k: v for k, v in d.items() if k in CameraSpec.__dataclass_fields__})


class _CvReader:
    def __init__(self, cap):
        self.cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self.cap.read()

    def release(self):
        self.cap.release()


def _open_local(spec: CameraSpec):
    if sys.platform.startswith("win"):
        # Media Foundation for hardware + Windows 11 Connected Camera (Phone Link); DirectShow for
        # registered virtual cameras (DroidCam client, OBS) which Media Foundation cannot see.
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if spec.extra.get("backend") == "dshow" else (cv2.CAP_MSMF, cv2.CAP_DSHOW)
        target = spec.index if spec.index is not None else 0
    else:
        backends = (cv2.CAP_V4L2, cv2.CAP_ANY)
        target = spec.device or (spec.index if spec.index is not None else 0)
    for be in backends:
        cap = cv2.VideoCapture(target, be)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, spec.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, spec.height)
            cap.set(cv2.CAP_PROP_FPS, spec.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return _CvReader(cap)
        cap.release()
    return None


class MjpegReader:
    """HTTP multipart MJPEG client (stdlib only). A background thread keeps only the newest frame,
    so a slow consumer never sees old, buffered frames (Wi-Fi latency stays network latency)."""

    def __init__(self, url: str, timeout: float = 3.0):
        self.url, self.timeout = url, timeout
        self._frame, self._new = None, False
        self._lock = threading.Lock()
        self._alive = True
        self._error: Optional[str] = None
        self._resp = urllib.request.urlopen(url, timeout=timeout)   # raises if unreachable
        threading.Thread(target=self._pump, name="VFR-MJPEG", daemon=True).start()

    def _pump(self):
        buf = b""
        try:
            while self._alive:
                chunk = self._resp.read(16384)
                if not chunk:
                    raise ConnectionError("stream ended")
                buf += chunk
                end = buf.rfind(b"\xff\xd9")
                if end < 0:
                    if len(buf) > 8_000_000:
                        buf = b""
                    continue
                start = buf.rfind(b"\xff\xd8", 0, end)
                if start >= 0:
                    img = cv2.imdecode(np.frombuffer(buf[start:end + 2], np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        with self._lock:
                            self._frame, self._new = img, True
                buf = buf[end + 2:]
        except Exception as exc:
            self._error = str(exc)
            self._alive = False

    def read(self):
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            with self._lock:
                if self._new:
                    self._new = False
                    return True, self._frame
            if not self._alive:
                return False, None
            time.sleep(0.003)
        return False, None

    def release(self):
        self._alive = False
        try:
            self._resp.close()
        except Exception:
            pass


class FileReader:
    """Video file (looped) or a still image repeated with small random shifts/noise, paced to fps."""

    def __init__(self, path: str, fps: int, width: int, height: int):
        self.fps, self.size = max(1, fps), (width, height)
        self.cap = None
        self.img = None
        if os.path.splitext(path)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            img = cv2.imread(path)
            if img is None:
                raise IOError(f"cannot read image {path}")
            h, w = img.shape[:2]
            s = min(width / w, height / h)
            canvas = np.full((height, width, 3), 128, np.uint8)
            r = cv2.resize(img, (int(w * s), int(h * s)))
            y0, x0 = (height - r.shape[0]) // 2, (width - r.shape[1]) // 2
            canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
            self.img = canvas
        else:
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                raise IOError(f"cannot open video {path}")
        self._next = time.time()
        self._rng = np.random.default_rng(0)
        self._k = 0

    def read(self):
        now = time.time()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + 1.0 / self.fps, time.time() - 0.5)
        if self.img is not None:
            self._k += 1
            dx, dy = int(6 * np.sin(self._k / 9)), int(4 * np.sin(self._k / 13))
            f = np.roll(np.roll(self.img, dx, 1), dy, 0)
            f = np.clip(f.astype(np.int16) + self._rng.integers(-4, 5, f.shape), 0, 255).astype(np.uint8)
            return True, f
        ok, f = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        return ok, (cv2.resize(f, self.size) if ok else None)

    def release(self):
        if self.cap is not None:
            self.cap.release()


def open_reader(spec: CameraSpec):
    """Returns a reader with read() -> (ok, BGR frame) and release(), or None if it cannot open."""
    try:
        if spec.kind == "network":
            return MjpegReader(spec.device)
        if spec.kind == "file":
            return FileReader(spec.device, spec.fps, spec.width, spec.height)
        return _open_local(spec)
    except Exception:
        return None


ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def orient(frame: np.ndarray, spec: CameraSpec) -> np.ndarray:
    r = ROTATIONS.get(spec.rotate % 360)
    return cv2.rotate(frame, r) if r is not None else frame


def assess_quality(frame: np.ndarray, fps: float) -> dict:
    """Tracking suitability from what the camera actually delivers. Reasons are reported so the
    system can say WHY a camera is not good enough instead of producing unreliable measurements."""
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (320, 240))
    brightness = float(small.mean())
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    gf = g.astype(np.float32)                           # full resolution: downscaling would hide noise
    resid = gf - cv2.GaussianBlur(gf, (5, 5), 0)
    noise = float(1.4826 * np.median(np.abs(resid)))   # robust: edges are sparse, sensor noise is everywhere
    issues = []
    if min(w, h) < 360:
        issues.append(f"low resolution {w}x{h}: body measurements unreliable")
    if fps and fps < 15:
        issues.append(f"{fps:.0f} fps < 15: fast movements will lag/blur")
    if brightness < 50:
        issues.append("too dark")
    elif brightness > 215:
        issues.append("overexposed")
    if sharp < 40:
        issues.append("blurry / out of focus")
    if noise > 8:       # ~ per-channel sensor noise sigma 13/255 (grey averaging + blur residual ~0.6x)
        issues.append("noisy image")
    rating = "good" if not issues else ("poor" if len(issues) >= 2 or min(w, h) < 300 or (fps and fps < 10) else "fair")
    return {"resolution": f"{w}x{h}", "fps": round(fps or 0, 1), "brightness": round(brightness),
            "sharpness": round(sharp), "noise": round(noise, 1), "rating": rating, "issues": issues}
