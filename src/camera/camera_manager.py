"""
Camera discovery, phone connection helpers and per-camera profiles (calibration + orientation).

Windows
  * Local cameras are probed through Media Foundation (the API that exposes Windows 11
    "Connected Camera" / Phone Link phone cameras). Device names come from PnP (Camera/Image class).
  * phone_link_status(): checks Windows build (Connected Camera needs Windows 11), whether Phone Link
    is installed, and whether a phone camera is currently exposed - with setup steps if not.
Linux
  * Local cameras come from /sys/class/video4linux (real device names).
  * USB phone: `scrcpy --video-source=camera --v4l2-sink=/dev/videoN` (Android 12+, scrcpy >= 2.2,
    v4l2loopback). The phone camera becomes a normal V4L2 device (low CPU, no app on the phone).
  * Wi-Fi phone (both OSes): any MJPEG camera app (IP Webcam :8080/video, DroidCam :4747/video) -
    found by scanning the computer's own local /24 networks; or entered by address.
Profiles: config/cameras/<key>.json -> intrinsics (scripts/calibrate_camera.py --camera KEY), rotate,
mirror. Nothing (IP, device id) is hardcoded; user-added network cameras are saved in config/cameras.json.
"""
import concurrent.futures as cf
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import List, Optional

import cv2

from src.camera.sources import CameraSpec, open_reader, assess_quality, orient

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROFILE_DIR = os.path.join(ROOT, "config", "cameras")
SAVED_PATH = os.path.join(ROOT, "config", "cameras.json")
PHONE_WORDS = ("phone", "connected camera", "virtual camera", "droidcam", "iriun", "camo", "epoccam",
               "rear camera", "front camera", "scrcpy", "android", "pixel", "galaxy", "redmi", "oneplus")
WIFI_PORTS = {8080: "/video", 4747: "/video"}   # IP Webcam, DroidCam (common MJPEG phone apps)
IS_WIN = sys.platform.startswith("win")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48] or "camera"


# ---------------- discovery ----------------
def _windows_camera_names() -> List[str]:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue | "
                              "Select-Object -ExpandProperty FriendlyName"],
                             capture_output=True, text=True, timeout=8)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()]
    except Exception:
        return []


def _linux_devices() -> List[tuple]:
    devs = []
    base = "/sys/class/video4linux"
    for d in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        try:
            name = open(os.path.join(base, d, "name")).read().strip()
            idx = int(open(os.path.join(base, d, "index")).read().strip())
        except (OSError, ValueError):
            continue
        if idx == 0:  # metadata nodes have index 1
            devs.append((f"/dev/{d}", name))
    return devs


def probe(spec: CameraSpec, frames: int = 8) -> Optional[dict]:
    """Open a source briefly: does it deliver frames, at what size and rate, how good are they?"""
    r = open_reader(spec)
    if r is None:
        return None
    try:
        got, t0, last = 0, None, None
        deadline = time.time() + 4.0
        while got < frames and time.time() < deadline:
            ok, f = r.read()
            if ok and f is not None:
                if t0 is None:
                    t0 = time.time()
                got += 1
                last = f
        if last is None:
            return None
        fps = (got - 1) / (time.time() - t0) if got > 1 and time.time() > t0 else 0.0
        last = orient(last, spec)
        return {"frame": last, **assess_quality(last, fps)}
    finally:
        r.release()


PHONE_TYPES = {"DroidCam", "Iriun Webcam", "Camo", "EpocCam", "Phone Link", "USB phone (scrcpy)", "Wi-Fi phone"}


def camera_type(name: str) -> str:
    """What kind of camera a device name is - shown in the camera list."""
    n = name.lower()
    for key, label in (("droidcam", "DroidCam"), ("iriun", "Iriun Webcam"), ("camo", "Camo"),
                       ("epoccam", "EpocCam"), ("obs", "OBS Virtual Camera"), ("scrcpy", "USB phone (scrcpy)"),
                       ("loopback", "USB phone (scrcpy)"), ("dummy", "USB phone (scrcpy)")):
        if key in n:
            return label
    if any(w in n for w in ("connected camera", "windows virtual camera", "rear camera", "front camera", "phone",
                            "pixel", "galaxy", "redmi", "oneplus", "android")):
        return "Phone Link"
    if any(w in n for w in ("integrated", "built-in", "facetime", "hd camera", "hd webcam", "hp ", "lenovo", "dell")):
        return "Built-in camera"
    return "USB camera"


def _windows_dshow_virtual_names() -> List[str]:
    """DirectShow-only virtual cameras (DroidCam client, OBS, Iriun...) are registered filters, not PnP devices."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-ChildItem 'Registry::HKEY_CLASSES_ROOT\\CLSID\\{860BB310-5D01-11D0-BD3B-00A0C911CE86}"
                              "\\Instance' -ErrorAction SilentlyContinue | % { (Get-ItemProperty $_.PSPath).FriendlyName }"],
                             capture_output=True, text=True, timeout=8)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()]
    except Exception:
        return []


def _openable(index: int, backend: int) -> bool:
    cap = cv2.VideoCapture(index, backend)
    ok = cap.isOpened()
    cap.release()
    return ok


def discover_local(max_index: int = 6) -> List[CameraSpec]:
    specs = []
    if IS_WIN:
        # Hardware + Phone Link cameras: Media Foundation, named from PnP. IR sensors (Windows Hello)
        # are PnP cameras but not RGB video sources, so they are left out of the name list.
        hw = [n for n in _windows_camera_names() if not re.search(r"\bIR\b|infrared", n, re.I)]
        msmf = [i for i in range(max_index) if _openable(i, cv2.CAP_MSMF)]
        for k, i in enumerate(msmf):
            name = hw[k] if k < len(hw) else f"Camera {i}"
            t = camera_type(name)
            specs.append(CameraSpec(key=f"win_{slug(name)}", label=name, kind="local", index=i, connection=t,
                                    is_phone=t in PHONE_TYPES, extra={"backend": "msmf"}))
        # DirectShow enumerates hardware first, then registered virtual cameras (DroidCam, OBS, ...)
        virt = _windows_dshow_virtual_names()
        dshow = [i for i in range(max_index) if _openable(i, cv2.CAP_DSHOW)]
        for i in dshow:
            j = i - len(msmf)
            if 0 <= j < len(virt):
                t = camera_type(virt[j])
                specs.append(CameraSpec(key=f"win_{slug(virt[j])}", label=virt[j], kind="local", index=i,
                                        connection=t, is_phone=t in PHONE_TYPES, extra={"backend": "dshow"}))
    else:
        for dev, name in _linux_devices():
            t = camera_type(name)
            specs.append(CameraSpec(key=f"v4l2_{slug(name)}_{dev.rsplit('video', 1)[-1]}", label=name, kind="local",
                                    device=dev, index=int(dev.rsplit("video", 1)[-1]), connection=t,
                                    is_phone=t in PHONE_TYPES))
    return [apply_profile(s) for s in specs]


def load_saved() -> List[CameraSpec]:
    if not os.path.isfile(SAVED_PATH):
        return []
    try:
        return [apply_profile(CameraSpec.from_dict(d)) for d in json.load(open(SAVED_PATH, encoding="utf-8-sig"))]
    except (OSError, ValueError, TypeError):
        return []


def save_source(spec: CameraSpec):
    saved = [s for s in load_saved() if s.key != spec.key] + [spec]
    os.makedirs(os.path.dirname(SAVED_PATH), exist_ok=True)
    with open(SAVED_PATH, "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in saved], f, indent=2)


def discover_all() -> List[CameraSpec]:
    return discover_local() + load_saved()


# ---------------- per-camera profile ----------------
def profile_path(key: str) -> str:
    return os.path.join(PROFILE_DIR, f"{key}.json")


def load_profile(key: str) -> dict:
    p = profile_path(key)
    if os.path.isfile(p):
        try:
            return json.load(open(p, encoding="utf-8-sig"))
        except ValueError:
            pass
    return {}


def save_profile(key: str, **fields):
    prof = load_profile(key)
    prof.update(fields)
    os.makedirs(PROFILE_DIR, exist_ok=True)
    with open(profile_path(key), "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2)
    return prof


def apply_profile(spec: CameraSpec) -> CameraSpec:
    p = load_profile(spec.key)
    for k in ("rotate", "mirror", "width", "height", "fps"):
        if k in p:
            setattr(spec, k, p[k])
    return spec


# ---------------- phones ----------------
def phone_link_status() -> dict:
    """Windows Connected Camera (Phone Link) availability, checked - never assumed."""
    if not IS_WIN:
        return {"available": False, "reason": "Phone Link is Windows-only; use USB (scrcpy) or Wi-Fi on Linux"}
    build = sys.getwindowsversion().build
    steps = ["Windows Settings > Bluetooth & devices > Mobile devices > Manage devices",
             "Turn on 'Allow this PC to access your mobile devices' and add your Android phone (Link to Windows app)",
             "Enable 'Use as a connected camera' for the phone, then press Refresh in VTryOn"]
    if build < 22000:
        return {"available": False, "reason": f"Windows build {build}: Connected Camera needs Windows 11", "steps": []}
    try:
        has_app = bool(subprocess.run(["powershell", "-NoProfile", "-Command",
                                       "(Get-AppxPackage -Name Microsoft.YourPhone).Name"],
                                      capture_output=True, text=True, timeout=8).stdout.strip())
    except Exception:
        has_app = False
    phones = [n for n in _windows_camera_names() if any(w in n.lower() for w in PHONE_WORDS)]
    if phones:
        return {"available": True, "reason": f"phone camera exposed: {', '.join(phones)}", "steps": []}
    return {"available": False, "phone_link_installed": has_app,
            "reason": "No phone camera is exposed to Windows yet" + ("" if has_app else " (Phone Link not installed)"),
            "steps": steps}


class UsbPhoneBridge:
    """Linux: stream an Android phone camera over USB into a v4l2loopback device with scrcpy."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.device = ""

    @staticmethod
    def check() -> dict:
        missing = [t for t in ("adb", "scrcpy") if shutil.which(t) is None]
        loop = [d for d, n in _linux_devices() if "loopback" in n.lower() or "dummy" in n.lower()]
        info = {"missing_tools": missing, "loopback_devices": loop, "phones": []}
        if "adb" not in missing:
            out = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=5).stdout
            info["phones"] = [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]
        info["steps"] = []
        if missing:
            info["steps"].append(f"Install: sudo apt install {' '.join(missing)} (scrcpy >= 2.2)")
        if not loop:
            info["steps"].append("sudo modprobe v4l2loopback exclusive_caps=1 card_label='VTryOn Phone'")
        if not info["phones"]:
            info["steps"].append("Enable USB debugging on the phone, connect USB, accept the prompt")
        info["ready"] = not info["steps"]
        return info

    def start(self, width=640, height=480, fps=30, facing="back") -> CameraSpec:
        info = self.check()
        if not info["ready"]:
            raise RuntimeError("; ".join(info["steps"]))
        self.device = info["loopback_devices"][0]
        self.proc = subprocess.Popen(
            ["scrcpy", "--video-source=camera", f"--camera-facing={facing}", f"--camera-size={width}x{height}",
             f"--camera-fps={fps}", "--no-audio", "--no-video-playback", f"--v4l2-sink={self.device}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2.0)
        if self.proc.poll() is not None:
            raise RuntimeError("scrcpy exited (Android 12+ needed for camera mirroring)")
        return apply_profile(CameraSpec(key="usb_phone", label=f"Phone {facing} camera (USB)", kind="local",
                                        device=self.device, index=int(self.device.rsplit("video", 1)[-1]),
                                        connection="USB phone (scrcpy)", is_phone=True, width=width, height=height,
                                        fps=fps, mirror=facing == "back"))

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.alive():
            self.proc.terminate()


def _local_networks() -> List[ipaddress.IPv4Network]:
    addrs = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addrs.add(info[4][0])
    except OSError:
        pass
    try:  # the address used for outbound traffic (no packet is sent for UDP connect)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        addrs.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    nets = {ipaddress.ip_network(f"{a}/24", strict=False) for a in addrs
            if not a.startswith(("127.", "169.254."))}
    return sorted(nets, key=str)


def scan_wifi_phones(timeout: float = 0.35, extra_hosts: Optional[List[str]] = None) -> List[str]:
    """Find MJPEG phone camera apps on this computer's local networks (no hardcoded addresses)."""
    hosts = [str(h) for net in _local_networks() for h in net.hosts()] + list(extra_hosts or [])

    def check(host_port):
        host, port = host_port
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return f"http://{host}:{port}{WIFI_PORTS.get(port, '/video')}"
        except OSError:
            return None
    jobs = [(h, p) for h in hosts for p in WIFI_PORTS]
    with cf.ThreadPoolExecutor(128) as ex:
        return [u for u in ex.map(check, jobs) if u]


def wifi_spec(address: str) -> CameraSpec:
    """'192.168.1.7', '192.168.1.7:4747' or a full URL -> network CameraSpec."""
    url = address if "://" in address else f"http://{address}"
    host = url.split("://", 1)[1].split("/", 1)[0]
    if ":" not in host:
        url = url.replace(host, host + ":8080", 1)
    if url.rstrip("/").count("/") < 3:
        url = url.rstrip("/") + "/video"
    app = "DroidCam" if host.endswith(":4747") else "IP Webcam" if host.endswith(":8080") else "phone"
    return apply_profile(CameraSpec(key=f"wifi_{slug(host)}", label=f"{app} over Wi-Fi ({host})", kind="network",
                                    device=url, connection="Wi-Fi phone", is_phone=True))
