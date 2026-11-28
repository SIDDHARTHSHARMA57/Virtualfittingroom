"""
Tracking Service Worker with Anatomical Regions and Live SMPL-X Motion Retargeting.
Runs camera capture, MediaPipe inference, anatomical contour extraction,
and live SMPL-X parametric 3D body motion retargeting asynchronously.
"""
import os
import time
import socket
import logging
import threading
from typing import Optional, Dict, Any, Tuple
import cv2
import numpy as np

from src.camera.capture import ThreadedCamera
from src.camera.tracking import UnifiedTracker
from src.camera.anatomy import AnatomicalBodyModel
from src.camera.smplx_fitter import SMPLXFittingEngine
from src.camera.protocol import serialize_packet
from src.camera.monitor import PerformanceMonitor
from src.camera.frame_share import FrameWriter
from src.camera.person_tracker import PersonDetector, PersonSelector, mask_person, LOCKED, IDLE
from src.camera.sources import CameraSpec
from src.camera.camera_manager import load_profile
from src.camera.performance import Governor

logger = logging.getLogger(__name__)

INTRINSICS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "config", "camera_intrinsics.json")
DEFAULT_HFOV_DEG = 60.0  # typical webcam; replace by running scripts/calibrate_camera.py


def load_intrinsics(width: int, height: int, mirrored: bool = True, path: str = INTRINSICS_PATH,
                    camera_key: Optional[str] = None, allow_legacy: bool = True) -> Dict[str, float]:
    """Pinhole intrinsics for the image MediaPipe sees, scaled to the capture resolution.
    Each camera has its own profile (config/cameras/<camera_key>.json, written by
    scripts/calibrate_camera.py --camera KEY): two cameras never share a calibration. The old global
    config/camera_intrinsics.json is only used for the built-in webcam (allow_legacy). Uncalibrated:
    the profile's "hfov_deg" or DEFAULT_HFOV_DEG. mirrored=True flips cx (tracking runs on the
    flipped frame)."""
    import json
    K, c = None, None
    if camera_key:
        prof = load_profile(camera_key)
        if "fx" in prof:
            c = prof
    if c is None and allow_legacy and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                c = json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning(f"Ignoring bad {path}: {exc}")
    if c is not None:
        try:
            sx, sy = width / c["width"], height / c["height"]
            K = {"fx": c["fx"] * sx, "fy": c["fy"] * sy, "cx": c["cx"] * sx, "cy": c["cy"] * sy, "calibrated": True}
        except (KeyError, TypeError, ZeroDivisionError) as exc:
            logger.warning(f"Ignoring bad calibration for {camera_key}: {exc}")
    if K is None:
        hfov = load_profile(camera_key).get("hfov_deg", DEFAULT_HFOV_DEG) if camera_key else DEFAULT_HFOV_DEG
        f = (width / 2) / np.tan(np.radians(hfov) / 2)
        K = {"fx": f, "fy": f, "cx": width / 2, "cy": height / 2, "calibrated": False}
    if mirrored:
        K["cx"] = width - K["cx"]
    K.update({"w": width, "h": height})
    return {k: (round(float(v), 3) if not isinstance(v, bool) else v) for k, v in K.items()}

class TrackingService:
    def __init__(
        self,
        pose_model_path: str,
        hand_model_path: str,
        face_model_path: str,
        smplx_model_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models"),
        device_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        fourcc: str = "MJPG",
        host: str = "127.0.0.1",
        port: int = 8766,
        stream_to_blender: bool = True,
        camera_spec: Optional[CameraSpec] = None,
        profile: str = "balanced",
    ):
        # The single place frames come from: any camera kind (webcam, phone USB/Phone Link/Wi-Fi, file)
        self.camera_spec = camera_spec or CameraSpec(
            key=f"local_{device_id}", label=f"Camera {device_id}", index=device_id,
            device=f"/dev/video{device_id}", width=width, height=height, fps=fps)
        self.governor = Governor(profile)
        self.camera_alert = ""          # disconnection / low-fps / quality messages for the UI
        self.fallback_candidates = []   # other usable cameras to offer when the active one fails
        self.auto_fallback = False      # switch automatically (at most once per cooldown) when the camera dies
        self.fallback_cooldown_s = 60.0
        self._last_auto_switch = 0.0
        self._lowfps_since = None
        self._switch_lock = threading.Lock()
        self._keep_shape_once = False
        self._knobs_dirty = False
        self._camera_switched = False
        self._frame_i = 0
        self._last_people = []
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.host = host
        self.port = port
        self.stream_to_blender = stream_to_blender

        # Model paths
        self.pose_model_path = pose_model_path
        self.hand_model_path = hand_model_path
        self.face_model_path = face_model_path
        self.smplx_model_dir = smplx_model_dir

        # Core subsystems
        self.camera: Optional[ThreadedCamera] = None
        self.tracker: Optional[UnifiedTracker] = None
        self.anatomy_model = AnatomicalBodyModel()
        self.smplx_engine: Optional[SMPLXFittingEngine] = None
        self.monitor = PerformanceMonitor()

        # Threading state
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Latest UI snapshots
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_tracking: Dict[str, Any] = {}
        self._latest_anatomy: Dict[str, Any] = {}
        self._latest_smplx_verts: Optional[np.ndarray] = None
        self._smplx_latency_ms: float = 0.0
        self._smplx_is_live: bool = False
        self._smplx_valid_joints: int = 0
        self._smplx_hands: int = 0
        self._smplx_params: Optional[Dict[str, list]] = None  # latest solved pose, streamed to Blender
        self.frame_writer: Optional[FrameWriter] = None
        self.person_detector: Optional[PersonDetector] = None
        self.selector: Optional[PersonSelector] = None
        self.auto_select_single = True   # with exactly one person in view, select them automatically
        self._latest_selection = None
        self._last_target = None
        self.intrinsics: Optional[Dict[str, float]] = None
        self._fit_cv = threading.Condition()
        self._fit_input: Optional[Dict[str, Any]] = None
        self._fit_thread: Optional[threading.Thread] = None
        self._feed_thread: Optional[threading.Thread] = None

        # Feature flags
        self.enable_hands = True
        self.enable_face = True
        self.enable_smoothing = True
        self.enable_smplx = True

        # Network
        self.sock: Optional[socket.socket] = None
        self._last_sock_attempt = 0.0
        self.status_message = "Idle"
        self.camera_busy = False

    def start_service(self) -> bool:
        if self._running:
            return True

        self.status_message = "Starting camera..."
        self.camera_busy = False

        self.camera = ThreadedCamera(spec=self.camera_spec, stale_threshold_s=0.5)
        if not self.camera.start():
            self.status_message = f"Error: cannot open '{self.camera_spec.label}' (busy or disconnected)"
            self.camera_busy = True
            logger.error(self.status_message)
            return False
        first = self._wait_first_frame(self.camera)
        if first is not None:
            self.height, self.width = first.shape[:2]   # actual size after the camera's orientation

        self.status_message = "Loading tracking models..."
        self.tracker = UnifiedTracker(
            pose_model_path=self.pose_model_path,
            hand_model_path=self.hand_model_path,
            face_model_path=self.face_model_path,
            enable_pose=True,
            enable_hands=self.enable_hands,
            enable_face=self.enable_face,
            enable_smoothing=self.enable_smoothing,
        )

        # Initialize SMPL-X parametric motion engine
        self.intrinsics = self._intrinsics_for(self.camera_spec)
        self.smplx_engine = SMPLXFittingEngine(model_dir=self.smplx_model_dir, intrinsics=self.intrinsics)
        self._apply_knobs()

        # Multi-person detection + single-person lock (falls back to MediaPipe-only tracking)
        self.selector = PersonSelector(auto_select_single=self.auto_select_single)
        yolo = os.path.join(self.smplx_model_dir, "yolo11n-seg.pt")  # silhouettes -> precise masking
        if not os.path.isfile(yolo):
            yolo = os.path.join(self.smplx_model_dir, "yolo11n.pt")       # boxes only
        try:
            self.person_detector = PersonDetector(yolo) if os.path.isfile(yolo) else None
        except Exception as exc:  # ultralytics/lap missing
            self.person_detector = None
            logger.warning(f"Person detection disabled ({exc}); tracking the most prominent person")
        if self.person_detector is None:
            logger.warning("No models/yolo11n.pt: multi-person selection disabled")
        self._last_target = None

        # Live camera frames for Blender's background (same capture; no second camera stream)
        try:
            self.frame_writer = FrameWriter()
        except Exception as exc:
            self.frame_writer = None
            logger.warning(f"Camera frame sharing disabled: {exc}")

        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, name="VFR-ServiceWorker", daemon=True)
        self._worker_thread.start()
        self._fit_thread = threading.Thread(target=self._fit_loop, name="VFR-SMPLXFit", daemon=True)
        self._fit_thread.start()
        self._feed_thread = threading.Thread(target=self._feed_loop, name="VFR-CameraFeed", daemon=True)
        self._feed_thread.start()
        self.status_message = "Running"
        logger.info("Tracking service with live SMPL-X motion retargeting started.")
        return True

    def _worker_loop(self):
        while self._running:
            if self.camera is None or self.tracker is None:
                time.sleep(0.01)
                continue

            self.tracker.enable_hands = self.enable_hands
            self.tracker.enable_face = self.enable_face

            if self._camera_switched:
                self._camera_switched = False
                self._after_switch()
            cam = self.camera
            self._check_camera_health(cam)
            frame, frame_time, is_stale = cam.get_latest_frame()
            if frame is None or frame_time == getattr(self, "_last_frame_time", None):  # never re-process a frame
                time.sleep(0.005)
                continue
            self._last_frame_time = frame_time

            now = time.time()
            frame_age = now - frame_time
            mirrored = cv2.flip(frame, 1) if cam.spec.mirror else frame
            knobs = self.governor.knobs()
            self._frame_i += 1
            if self.governor.observe(self.monitor.get_summary().get("inference_fps", 0.0)) or self._knobs_dirty:
                self._knobs_dirty = False
                self._apply_knobs()
                knobs = self.governor.knobs()

            # 1. Who drives the twin? Detect + track everyone, run pose on the selected person only.
            #    Detection/segmentation can run every N frames (profile); in between the last
            #    silhouettes are reused - body pose still runs on every frame.
            sel, pose_input = None, mirrored
            if self.person_detector is not None:
                if self._frame_i % max(1, knobs["detect_every"]) == 0 or not self._last_people:
                    self._last_people = self.person_detector.detect(mirrored, now)
                people = self._last_people
                sel = self.selector.update(people, now, mirrored)
                if sel.state == LOCKED:
                    if sel.target_id != self._last_target:  # different person: no smoothing/pose carry-over
                        self.tracker.reset_person()
                        if self.smplx_engine:   # new person -> new body shape (not after a camera switch)
                            self.smplx_engine.reset(keep_shape=self._keep_shape_once)
                        self._keep_shape_once = False
                        self._last_target = sel.target_id
                    target = next(p for p in sel.people if p.track_id == sel.target_id)
                    pose_input = mask_person(mirrored, target, sel.people)
                else:
                    pose_input = None  # nobody selected / target missing: hold the last pose
                with self._lock:
                    self._latest_selection = sel

            # 2. MediaPipe Inference (selected person only)
            if pose_input is not None:
                tracking_res = self.tracker.process(
                    pose_input, timestamp=frame_time,
                    run_hands=self._frame_i % max(1, knobs["hands_every"]) == 0,
                    run_face=self._frame_i % max(1, knobs["face_every"]) == 0)
                if sel is not None:  # selected person's outline -> body-width calibration
                    tracking_res["silhouette"] = target.polygon
            else:
                tracking_res = self.tracker.empty_result(frame_time)

            # 2. Anatomical Regions & Inferred Surface Points
            anatomy_res = self.anatomy_model.compute_anatomical_regions(
                body_points=tracking_res["body_points"],
                world_points=tracking_res["world_points"],
                hands=tracking_res["hands"],
                face=tracking_res["face"]
            )

            # 3. Hand the frame to the SMPL-X fit thread (latest-wins; never blocks inference)
            if pose_input is not None and self.enable_smplx and self.smplx_engine and self.smplx_engine.enabled:
                with self._fit_cv:
                    self._fit_input = tracking_res
                    self._fit_cv.notify()

            # 4. Telemetry Update
            latencies = dict(tracking_res["latencies"])
            latencies["smplx_ms"] = self._smplx_latency_ms
            self.monitor.update_inference(
                frame_age_s=frame_age,
                is_stale=is_stale,
                latencies=latencies
            )

            # 5. Blender Streaming
            if self.stream_to_blender:
                payload = serialize_packet(
                    body_points=tracking_res["body_points"],
                    world_points=tracking_res["world_points"],
                    hands=tracking_res["hands"],
                    face=tracking_res["face"],
                    face_matrix=tracking_res["face_matrix"],
                    blendshapes=tracking_res["blendshapes"],
                    timestamp=tracking_res["timestamp"],
                    smplx=self._smplx_params,
                )
                self._send_to_blender(payload)

            # 6. Store for UI
            with self._lock:
                self._latest_raw_frame = mirrored
                self._latest_tracking = tracking_res
                self._latest_anatomy = anatomy_res

            if self.monitor.should_log():
                self.monitor.log_status(self.camera.get_stats())

    def _feed_loop(self):
        """Publishes every new camera frame (mirrored, as the customer sees it) to shared memory
        for Blender's live background, at camera rate - independent of the slower inference loop.
        ponytail: background runs ahead of the pose by the inference latency; publish the frame
        tracking used instead if exact sync matters more than smoothness."""
        last_ts = 0.0
        while self._running:
            if not (self.stream_to_blender and self.camera and self.frame_writer):
                time.sleep(0.05)
                continue
            frame, ts, _ = self.camera.get_latest_frame()
            if frame is None or ts == last_ts:
                time.sleep(0.004)
                continue
            last_ts = ts
            try:
                cam = self.camera
                self.frame_writer.write(cv2.flip(frame, 1) if cam.spec.mirror else frame, ts)
            except ValueError as exc:  # unsupported resolution: stop trying, keep tracking
                logger.warning(f"Camera feed to Blender disabled: {exc}")
                self.frame_writer = None

    def _fit_loop(self):
        """SMPL-X fitting on its own thread so MediaPipe and the fit run in parallel."""
        while self._running:
            with self._fit_cv:
                while self._fit_input is None and self._running:
                    self._fit_cv.wait(timeout=0.2)
                res, self._fit_input = self._fit_input, None
            if res is None or self.smplx_engine is None:
                continue
            if not res.get("world_points"):
                self.smplx_engine.reset()  # person left: next detection starts cold
                continue
            out = self.smplx_engine.update_from_world_landmarks(
                world_points=res["world_points"],
                body_points=res.get("body_points"),
                hands=res.get("hands"),
                hands_world=res.get("hands_world"),
                face_matrix=res.get("face_matrix"),
                silhouette=res.get("silhouette"),
                min_conf=0.35,
            )
            with self._lock:
                self._latest_smplx_verts = out.get("vertices")
                if out.get("fitted"):
                    self._smplx_latency_ms = out.get("latency_ms", 0.0)
                self._smplx_is_live = out.get("is_live_fitted", False)
                self._smplx_valid_joints = out.get("valid_joints", 0)
                self._smplx_hands = out.get("hands_tracked", 0)
                if out.get("fitted"):
                    self._smplx_params = {
                        k: [round(float(v), 5) for v in out[k]]
                        for k in ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose")
                    }
                    self._smplx_params["betas"] = self.smplx_engine.betas[0].tolist()
                    if out.get("transl") is not None:  # camera frame: x right, y down, z forward (m)
                        self._smplx_params["transl"] = [round(float(v), 4) for v in out["transl"]]
                    self._smplx_params["camera"] = self.intrinsics
                    self._smplx_params["penetrations"] = out.get("penetrations", {})
                    k = self.governor.knobs()   # cloth quality for the Blender garment solver
                    self._smplx_params["quality"] = {n: k[n] for n in ("cloth_substeps", "cloth_iterations", "cloth_hz")}
                    self._smplx_params["capture_ts"] = res.get("timestamp")   # end-to-end latency in Blender

    def _send_to_blender(self, payload: bytes):
        if self.sock is None:
            now = time.time()
            if now - self._last_sock_attempt < 1.0:
                return
            self._last_sock_attempt = now
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.3)
                s.connect((self.host, self.port))
                self.sock = s
                self.monitor.update_network(is_connected=True, success=True)
            except (OSError, socket.timeout):
                self.monitor.update_network(is_connected=False, success=False)
                return

        try:
            self.sock.sendall(payload)
            self.monitor.update_network(is_connected=True, success=True)
        except (OSError, socket.timeout):
            if self.sock:
                try:
                    self.sock.close()
                except Exception:
                    pass
            self.sock = None
            self.monitor.update_network(is_connected=False, success=False)

    def get_ui_snapshot(self) -> Tuple[Optional[np.ndarray], Dict[str, Any], Dict[str, Any], Optional[np.ndarray], Dict[str, Any], str]:
        """
        Returns:
            (mirrored_frame, tracking_dict, anatomy_dict, smplx_vertices, monitor_summary, status_msg)
        """
        with self._lock:
            frame = self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None
            tracking = dict(self._latest_tracking)
            anatomy = dict(self._latest_anatomy)
            verts = self._latest_smplx_verts.copy() if self._latest_smplx_verts is not None else None
            smplx_lat = self._smplx_latency_ms
            is_live = self._smplx_is_live
            valid_j = self._smplx_valid_joints
            cam_stats = self.camera.get_stats() if self.camera else {}

        summary = self.monitor.get_summary()
        summary["capture_fps"] = cam_stats.get("capture_fps", 0.0)
        summary["read_failures"] = cam_stats.get("read_failures", 0)
        summary["reconnect_count"] = cam_stats.get("reconnect_count", 0)
        summary["smplx_latency_ms"] = round(smplx_lat, 1)
        summary["smplx_is_live"] = is_live
        summary["smplx_valid_joints"] = valid_j
        summary["smplx_hands"] = self._smplx_hands
        if self.smplx_engine is not None:  # overlay misalignment (px) + body-shape magnitude
            summary["reproj_px"] = self.smplx_engine.last_reproj_px
            summary["betas_norm"] = float(np.linalg.norm(self.smplx_engine.betas[0].cpu().numpy()))
            cal = self.smplx_engine.calib
            summary["calibration"] = {"state": cal.state, "message": cal.message,
                                      "good": cal.good, "needed": cal.frames_needed}
            summary["measurements"] = self.smplx_engine.measurements() if cal.state == "CALIBRATED" else []
        sel = self._latest_selection
        summary["selection"] = {
            "enabled": self.person_detector is not None,
            "state": sel.state if sel else IDLE,
            "target_id": sel.target_id if sel else None,
            "message": sel.message if sel else "",
            "people": [(p.track_id, p.bbox, p.conf) for p in (sel.people if sel else [])],
            "detect_ms": round(self.person_detector.last_ms, 1) if self.person_detector else 0.0,
        }
        summary["camera"] = {**cam_stats, "alert": self.camera_alert, "resolution": f"{self.width}x{self.height}",
                             "calibrated": bool(self.intrinsics and self.intrinsics.get("calibrated")),
                             "is_phone": self.camera_spec.is_phone}
        summary["profile"] = {"mode": self.governor.mode, "rung": self.governor.rung,
                              "knobs": self.governor.knobs(), "last_change": self.governor.last_change}
        return frame, tracking, anatomy, verts, summary, self.status_message

    # ---- person selection (dashboard / touchscreen) ----
    def select_person_at(self, nx: float, ny: float):
        """Tap at normalised (0..1) coords of the mirrored preview."""
        if self.selector is not None:
            self.selector.select_at(nx * self.width, ny * self.height)

    def select_person(self, track_id: int):
        if self.selector is not None:
            self.selector.select(track_id)

    def reset_selection(self):
        if self.selector is not None:
            self.selector.reset()

    # ---- cameras ----
    @staticmethod
    def _wait_first_frame(cam: ThreadedCamera, timeout: float = 6.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            f, ts, _ = cam.get_latest_frame()
            if f is not None:
                return f
            time.sleep(0.03)
        return None

    def _intrinsics_for(self, spec: CameraSpec) -> Dict[str, float]:
        return load_intrinsics(self.width, self.height, mirrored=spec.mirror, camera_key=spec.key,
                               allow_legacy=spec.kind == "local" and not spec.is_phone)

    def switch_camera(self, spec: CameraSpec) -> Tuple[bool, str]:
        """Hot-swap the video source. The new camera is opened and must deliver frames BEFORE the old
        one is released (a failed switch leaves the current camera running). Kept: garment (Blender),
        selected person, body shape, profile. Reset: pose filters/solver warm start, camera-space
        position, ByteTrack state (image coordinates change), intrinsics -> the new camera's own."""
        with self._switch_lock:
            if not self._running:
                self.camera_spec = spec
                return True, "will be used on start"
            new = ThreadedCamera(spec=spec, stale_threshold_s=0.5)
            if not new.start():
                return False, f"cannot open '{spec.label}'"
            first = self._wait_first_frame(new)
            if first is None:
                new.stop()
                return False, f"'{spec.label}' opened but sent no frames"
            old, self.camera, self.camera_spec = self.camera, new, spec
            self.height, self.width = first.shape[:2]
            self.intrinsics = self._intrinsics_for(spec)
            self._camera_switched = True   # the worker resets tracking state (it owns those objects)
            self._lowfps_since = None
            self.camera_alert = f"Switched to {spec.label}"
            old.stop()
            logger.info(f"Camera switched to {spec.label} ({self.width}x{self.height})")
            return True, f"switched to {spec.label}"

    def _after_switch(self):
        """New camera: new image space. Keep body shape; restart pose filters, solver warm start,
        camera-space position, ByteTrack IDs and the person lock."""
        if self.smplx_engine is not None:
            self.smplx_engine.intrinsics = self.intrinsics
            self.smplx_engine.reset(keep_shape=True)
        if self.tracker is not None:
            self.tracker.reset_person()
        if self.person_detector is not None:
            for t in getattr(getattr(self.person_detector.model, "predictor", None), "trackers", []) or []:
                t.reset()
        if self.selector is not None:
            self.selector.reset()
        self._last_people, self._last_target, self._keep_shape_once = [], None, True

    def _check_camera_health(self, cam: ThreadedCamera):
        """Disconnection / low frame rate -> message + fallback offer. Auto-fallback (if enabled)
        happens at most once per cooldown, so an unstable camera cannot cause switch ping-pong."""
        st = cam.get_stats()
        age, fps = st["frame_age_s"], st["capture_fps"]
        now = time.time()
        if age > 2.0 or age < 0:
            others = [c.label for c in self.fallback_candidates if c.key != cam.spec.key]
            self.camera_alert = (f"'{cam.spec.label}' disconnected - reconnecting..."
                                 + (f" Switch to: {', '.join(others)}" if others else ""))
            if self.auto_fallback and others and now - self._last_auto_switch > self.fallback_cooldown_s:
                self._last_auto_switch = now
                target = next(c for c in self.fallback_candidates if c.key != cam.spec.key)
                threading.Thread(target=self.switch_camera, args=(target,), daemon=True).start()
            return
        if self.camera_alert.startswith(f"'{cam.spec.label}' disconnected"):
            self.camera_alert = f"'{cam.spec.label}' reconnected"
        if 0 < fps < 12:
            self._lowfps_since = self._lowfps_since or now
            if now - self._lowfps_since > 5:
                self.camera_alert = (f"'{cam.spec.label}' delivers only {fps:.0f} fps; tracking will lag."
                                     + (" Try another camera." if len(self.fallback_candidates) > 1 else ""))
        else:
            self._lowfps_since = None

    def set_profile(self, mode: str):
        """low | balanced | high | auto (adaptive)."""
        self.governor.set_mode(mode)
        if self._running:
            self._knobs_dirty = True   # applied by the worker: never swap the pose model under a running inference
        else:
            self._apply_knobs()

    def _apply_knobs(self):
        k = self.governor.knobs()
        if self.tracker is not None:
            want = os.path.join(os.path.dirname(self.pose_model_path), f"pose_landmarker_{k['pose_model']}.task")
            self.tracker.set_pose_model(want)
        if self.smplx_engine is not None:
            self.smplx_engine.iters = k["fit_iters"]
        if self.person_detector is not None:
            self.person_detector.imgsz = k["detect_imgsz"]

    def recalibrate_body(self):
        """Measure the selected person's body again (e.g. after they removed a coat)."""
        if self.smplx_engine is not None:
            self.smplx_engine.recalibrate()

    def stop_service(self):
        self._running = False
        self.status_message = "Stopped"
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        with self._fit_cv:
            self._fit_cv.notify()
        if self._fit_thread and self._fit_thread.is_alive():
            self._fit_thread.join(timeout=1.0)
        if self._feed_thread and self._feed_thread.is_alive():
            self._feed_thread.join(timeout=1.0)
        if self.camera:
            self.camera.stop()
            self.camera = None
        if self.tracker:
            self.tracker.close()
            self.tracker = None
        if self.frame_writer is not None:
            self.frame_writer.close()
            self.frame_writer = None
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        logger.info("Tracking service stopped cleanly.")
