"""
Acceptance tests for the switchable camera system (spec section 16) + performance governor (section 15).

Hardware-free: a looped person photo stands in for the computer camera and a local HTTP MJPEG
server stands in for a phone over Wi-Fi (DroidCam / IP Webcam speak the same protocol).
Not covered here (needs hardware): Phone Link, DroidCam Windows client, scrcpy USB on Linux.

  python -m unittest tests.test_camera_switching -v
Person photo: $VFR_TEST_PERSON, else the CatVTON demo photo (integration tests skip if absent).
"""
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.camera import camera_manager as cm                       # noqa: E402
from src.camera.sources import CameraSpec, FileReader, assess_quality  # noqa: E402
from src.camera.performance import Governor, PROFILES, LADDER       # noqa: E402

PERSON = os.environ.get("VFR_TEST_PERSON", r"E:\ChetnaVerse\Products\TryOn\CatVTON\resource\demo\example\person\men\model_5.png")
MODELS = os.path.join(ROOT, "models")


class FakePhone:
    """MJPEG-over-HTTP server like DroidCam/IP Webcam. stop()/start() simulate Wi-Fi loss/return."""

    def __init__(self, image, width=640, height=360, fps=15):
        self.reader = FileReader(image, fps, width, height)
        self.port = None
        self.httpd = None

    def start(self):
        phone = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while phone.httpd is self.server:
                        _, f = phone.reader.read()
                        jpg = cv2.imencode(".jpg", f)[1].tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except OSError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port or 0), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        h, self.httpd = self.httpd, None
        h.shutdown()
        h.server_close()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/video"


class PacketSink:
    """Stands in for Blender's TCP receiver: the connection must survive a camera switch."""

    def __init__(self):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.packets, self.connections = [], 0
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            self.connections += 1
            threading.Thread(target=self._read, args=(c,), daemon=True).start()

    def _read(self, c):
        buf = b""
        while True:
            d = c.recv(65536)
            if not d:
                return
            buf += d
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                try:
                    self.packets.append(json.loads(ln))
                except ValueError:
                    pass


def wait(cond, timeout, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


class TestGovernor(unittest.TestCase):
    def test_profiles_and_fixed_modes(self):
        self.assertEqual(PROFILES["low"]["pose_model"], "lite")
        self.assertLess(PROFILES["low"]["cloth_hz"], PROFILES["high"]["cloth_hz"])
        g = Governor("balanced")
        self.assertFalse(g.observe(1.0, now=0) or g.observe(1.0, now=10))   # fixed profile never moves

    def test_ladder_order_and_hysteresis(self):
        g = Governor("auto", target_fps=15, window_s=5)
        t, changes = 0.0, []
        while g.rung < len(LADDER) - 1 and t < 200:          # sustained 5 fps -> walk down the ladder
            t += 0.5
            if g.observe(5.0, now=t):
                changes.append((t, g.rung))
        self.assertEqual(g.rung, len(LADDER) - 1)
        self.assertEqual([r for _, r in changes], list(range(1, len(LADDER))))   # one rung at a time
        self.assertEqual(g.knobs()["pose_model"], "full")      # body tracking itself never degraded
        self.assertGreaterEqual(g.knobs()["fit_iters"], 5)
        self.assertLess(g.knobs()["cloth_substeps"], PROFILES["balanced"]["cloth_substeps"])  # cloth first
        rung = g.rung
        for k in range(20):                                    # borderline (14-20 fps): no oscillation
            t += 0.5
            g.observe(14.0 if k % 2 else 19.0, now=t)
        self.assertEqual(g.rung, rung)
        t0 = t
        while g.rung == rung and t - t0 < 60:                  # fast again: restore only after a while
            t += 0.5
            g.observe(30.0, now=t)
        self.assertEqual(g.rung, rung - 1)
        self.assertGreaterEqual(t - t0, 2 * 5)


class TestQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        base = cv2.resize(rng.integers(40, 220, (6, 8, 3), np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        cls.good = cv2.GaussianBlur(base, (3, 3), 0)    # large clean shapes with sharp borders

    def test_good(self):
        self.assertEqual(assess_quality(self.good, 30)["rating"], "good")

    def test_problems_are_named(self):
        q = assess_quality((self.good * 0.1).astype(np.uint8), 30)
        self.assertIn("too dark", q["issues"])
        q = assess_quality(cv2.resize(self.good, (320, 240)), 30)
        self.assertEqual(q["rating"], "poor")
        self.assertTrue(any("low resolution" in i for i in q["issues"]))
        noisy = np.clip(self.good.astype(int) + np.random.default_rng(2).normal(0, 30, self.good.shape), 0, 255).astype(np.uint8)
        self.assertIn("noisy image", assess_quality(noisy, 30)["issues"])
        q = assess_quality(self.good, 8)
        self.assertEqual(q["rating"], "poor")


class TestCameraTypes(unittest.TestCase):
    def test_names(self):
        for name, kind in [("DroidCam Source 3", "DroidCam"), ("Pixel 7 Rear Camera", "Phone Link"),
                           ("OBS Virtual Camera", "OBS Virtual Camera"), ("HP HD Camera", "Built-in camera"),
                           ("Logitech C270 USB", "USB camera"), ("Iriun Webcam", "Iriun Webcam")]:
            self.assertEqual(cm.camera_type(name), kind, name)

    def test_wifi_spec(self):
        s = cm.wifi_spec("192.168.1.23:4747")
        self.assertEqual((s.kind, s.is_phone), ("network", True))
        self.assertTrue(s.device.endswith(":4747/video"))


@unittest.skipUnless(os.path.isfile(PERSON), f"person photo not found ({PERSON})")
class TestSwitching(unittest.TestCase):
    """Live service: switch computer camera <-> Wi-Fi phone without restart, per-camera calibration,
    disconnect alert + fallback offer, reconnect, auto-fallback at most once per cooldown."""

    @classmethod
    def setUpClass(cls):
        from src.camera.service import TrackingService
        cls.tmp = tempfile.TemporaryDirectory()
        cls._profile_dir, cm.PROFILE_DIR = cm.PROFILE_DIR, cls.tmp.name   # never touch real profiles
        cls.phone = FakePhone(PERSON).start()
        cls.sink = PacketSink()
        cls.cam_a = CameraSpec(key="test_pc_cam", label="Test PC camera", kind="file", device=PERSON,
                               connection="Built-in camera", width=640, height=480, fps=20)
        cls.cam_b = CameraSpec(key="test_wifi_phone", label="Test Wi-Fi phone", kind="network", device=cls.phone.url,
                               connection="Wi-Fi phone", is_phone=True, width=640, height=360, fps=15)
        # the phone has its own calibration (made-up numbers at 1280x720 -> must scale to 640x360)
        cm.save_profile(cls.cam_b.key, width=1280, height=720, fx=1000.0, fy=1000.0, cx=640.0, cy=360.0)
        cls.svc = TrackingService(os.path.join(MODELS, "pose_landmarker_full.task"),
                                  os.path.join(MODELS, "hand_landmarker.task"),
                                  os.path.join(MODELS, "face_landmarker.task"),
                                  camera_spec=cls.cam_a, port=cls.sink.port, profile="balanced")
        cls.svc.fallback_candidates = [cls.cam_a, cls.cam_b]
        assert cls.svc.start_service(), cls.svc.status_message

    @classmethod
    def tearDownClass(cls):
        cls.svc.stop_service()
        if cls.phone.httpd:
            cls.phone.stop()
        cm.PROFILE_DIR = cls._profile_dir
        cls.tmp.cleanup()

    def tracked_since(self, t0):
        p = self.svc._smplx_params
        return bool(p and p.get("capture_ts") and p["capture_ts"] > t0)

    def test_switch_sequence(self):
        s = self.svc
        worker = s._worker_thread
        self.assertTrue(wait(lambda: self.tracked_since(0), 90), "no tracking on the computer camera")
        self.assertFalse(s.intrinsics["calibrated"])           # computer camera: 60 deg guess
        s.smplx_engine.betas[0, 0] = 1.234                     # stands in for a calibrated body shape
        n_conn = self.sink.connections

        # 1. computer camera -> phone, no restart
        t0 = time.time()
        ok, msg = s.switch_camera(self.cam_b)
        self.assertTrue(ok, msg)
        self.assertIs(s._worker_thread, worker)
        self.assertTrue(worker.is_alive())
        self.assertEqual((s.width, s.height), (640, 360))
        self.assertTrue(s.intrinsics["calibrated"])            # phone's own calibration, scaled
        self.assertAlmostEqual(s.intrinsics["fx"], 500.0, places=1)
        self.assertTrue(wait(lambda: self.tracked_since(t0), 60), "tracking did not resume on the phone")
        print(f"\n  tracking resumed {s._smplx_params['capture_ts'] - t0:.1f} s after switch")
        self.assertAlmostEqual(float(s.smplx_engine.betas[0, 0]), 1.234, places=3)   # body shape kept
        self.assertEqual(s._smplx_params["camera"]["h"], 360)
        self.assertEqual(self.sink.connections, n_conn)        # Blender link (and its garment) untouched
        new_pose = lambda: [p["smplx"] for p in self.sink.packets[-50:] if (p.get("smplx") or {}).get("capture_ts", 0) > t0]
        self.assertTrue(wait(new_pose, 10))                    # Blender keeps receiving, now the phone's poses
        self.assertIn("cloth_hz", new_pose()[-1]["quality"])

        # 2. a camera that cannot open: the current one keeps running
        bad = CameraSpec(key="bad", label="Bad phone", kind="network", device="http://127.0.0.1:1/video")
        ok, msg = s.switch_camera(bad)
        self.assertFalse(ok)
        self.assertEqual(s.camera_spec.key, self.cam_b.key)

        # 3. phone Wi-Fi drops: alert + fallback offered, no automatic switch (auto_fallback off)
        self.phone.stop()
        self.assertTrue(wait(lambda: "disconnected" in s.camera_alert, 10), s.camera_alert)
        self.assertIn(self.cam_a.label, s.camera_alert)
        time.sleep(2)
        self.assertEqual(s.camera_spec.key, self.cam_b.key)

        # 4. phone comes back on the same address: reconnects by itself
        self.phone.start()
        self.assertTrue(wait(lambda: "reconnected" in s.camera_alert, 20), s.camera_alert)
        t1 = time.time()
        self.assertTrue(wait(lambda: self.tracked_since(t1), 60))

        # 5. auto-fallback: one switch, then the cooldown blocks ping-pong
        switches = []
        orig = s.switch_camera
        s.switch_camera = lambda spec: (switches.append(spec.key), orig(spec))[1]
        s.auto_fallback, s.fallback_cooldown_s = True, 60
        self.phone.stop()
        self.assertTrue(wait(lambda: s.camera_spec.key == self.cam_a.key, 15), s.camera_alert)

        class Dead:
            spec = s.camera_spec
            def get_stats(self):
                return {"frame_age_s": 9.0, "capture_fps": 0.0}
        for _ in range(50):
            s._check_camera_health(Dead())
        self.assertEqual(switches, [self.cam_a.key])
        s.switch_camera, s.auto_fallback = orig, False
        t2 = time.time()
        self.assertTrue(wait(lambda: self.tracked_since(t2), 60), "no tracking after auto-fallback")

        # 6. profile change at runtime (worker applies it)
        s.set_profile("low")
        self.assertTrue(wait(lambda: s.smplx_engine.iters == PROFILES["low"]["fit_iters"], 10))
        self.assertTrue(s.tracker.pose_model_path.endswith("pose_landmarker_lite.task"))
        s.set_profile("balanced")
        self.assertTrue(wait(lambda: s.tracker.pose_model_path.endswith("pose_landmarker_full.task"), 10))


if __name__ == "__main__":
    unittest.main(verbosity=2)
