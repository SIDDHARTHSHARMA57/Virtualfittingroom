"""
Processing profiles (Low-End / Balanced / High-End) and the adaptive governor.

A profile is a set of knobs. In "auto" the governor measures the real tracking rate and moves
along a degradation ladder in the required priority order:
  never touched: body tracking itself (pose model runs every frame, the SMPL-X solve always runs)
  1. cloth detail (solver substeps/iterations) and cloth update rate        - least visible
  2. person detection / segmentation every N frames (reuses recent masks)
  3. hand and face models every N frames (last results reused in between)
  4. solver iterations (5 minimum - keeps anatomy/limits/collision intact)
It steps down one rung when the tracking rate stays below target, and back up one rung only
after it has stayed comfortably above target (hysteresis, so it never oscillates).
The garment is never made rigid: low cloth quality still has gravity, attachment and collision.
"""
import time
from typing import Dict, List

PROFILES: Dict[str, dict] = {
    "low": {"pose_model": "lite", "detect_every": 3, "detect_imgsz": 256, "hands_every": 2, "face_every": 3,
            "fit_iters": 5, "cloth_substeps": 2, "cloth_iterations": 4, "cloth_hz": 8},
    "balanced": {"pose_model": "full", "detect_every": 2, "detect_imgsz": 320, "hands_every": 1, "face_every": 2,
                 "fit_iters": 8, "cloth_substeps": 3, "cloth_iterations": 6, "cloth_hz": 15},
    "high": {"pose_model": "full", "detect_every": 1, "detect_imgsz": 416, "hands_every": 1, "face_every": 1,
             "fit_iters": 12, "cloth_substeps": 4, "cloth_iterations": 8, "cloth_hz": 30},
}

# degradation ladder used by "auto": each rung overrides some knobs of the balanced profile
LADDER: List[dict] = [
    {},
    {"cloth_substeps": 2, "cloth_iterations": 4, "cloth_hz": 10},
    {"detect_every": 3},
    {"hands_every": 2, "face_every": 3},
    {"detect_every": 5, "detect_imgsz": 256},
    {"fit_iters": 5},
]


class Governor:
    def __init__(self, mode: str = "balanced", target_fps: float = 15.0, window_s: float = 5.0):
        self.mode = mode
        self.target = target_fps
        self.window_s = window_s
        self.rung = 0
        self._samples: List[tuple] = []
        self._good_since = None
        self.last_change = ""

    def knobs(self) -> dict:
        if self.mode in PROFILES:
            return dict(PROFILES[self.mode])
        k = dict(PROFILES["balanced"])
        for r in LADDER[1:self.rung + 1]:
            k.update(r)
        return k

    def set_mode(self, mode: str):
        if mode not in list(PROFILES) + ["auto"]:
            raise ValueError(mode)
        self.mode, self.rung, self._samples = mode, 0, []

    def observe(self, tracking_fps: float, now: float = None) -> bool:
        """Feed the measured tracking rate; returns True when the knobs changed (auto mode only)."""
        if self.mode != "auto":
            return False
        now = time.time() if now is None else now
        self._samples = [(t, f) for t, f in self._samples if now - t <= self.window_s] + [(now, tracking_fps)]
        if now - self._samples[0][0] < self.window_s * 0.8:
            return False                       # not enough history yet
        avg = sum(f for _, f in self._samples) / len(self._samples)
        if avg < self.target * 0.9 and self.rung < len(LADDER) - 1:
            self.rung += 1
            self._samples, self._good_since = [], None
            self.last_change = f"degraded to step {self.rung} ({avg:.1f} fps < {self.target:.0f})"
            return True
        if avg > self.target * 1.3 and self.rung > 0:
            self._good_since = self._good_since or now
            if now - self._good_since >= 2 * self.window_s:     # stable for a while: restore one step
                self.rung -= 1
                self._samples, self._good_since = [], None
                self.last_change = f"restored to step {self.rung} ({avg:.1f} fps)"
                return True
        else:
            self._good_since = None
        return False
