# CLAUDE.md — VTryOn (Virtual Try-On Smart Mirror)

Read this first. Project context, what is actually built, measured results, decisions and open work.
Last updated 2026-11-28. Detailed technical write-ups: `docs/DIGITAL_TWIN.md`, `docs/CLOTHING.md`,
`docs/CAMERAS.md` (camera switching, phones, performance profiles, benchmarks).

## 1. Project

**VTryOn**: an on-device virtual try-on smart mirror for apparel retail (cosmetics later).
A customer stands at a mirror-like touchscreen with a camera, picks a garment (QR / catalogue) and sees
it on their own live reflection, following their movement. Goals: fewer changing-room queues,
in-store attraction, AI cross-selling. Target customers: large-format apparel chains
(Reliance Trends style).

- Team **ChetnaVerse**: **Utsav** (Dev A) and **Siddharth** (Dev B).
- Competition: **SBI Youth Ideathon 2026** (via GGSIPU); selection round needs a pitch video.
- Core principle: the customer sees their **real reflection** wearing a virtual garment; a **hidden
  digital body** makes fitting, collision and occlusion possible. Avatar mode is a later option.
- Constraint: budget hardware, on-device, no third-party inference APIs.

| Dev | Machine | Owns |
|---|---|---|
| Utsav | Windows, i7 10th gen, 16 GB RAM, **no GPU**, Blender 5.3 at `E:\Apps\Blender` | tracking, measurements, garments |
| Siddharth | Linux, i5 13th gen, **RTX 4050 6 GB**, Blender 5.2.2 | engine / rendering |

Repo: github.com/SIDDHARTHSHARMA57/Virtualfittingroom, branch `main`.

## 2. Planned vs actually built (important)

The original plan (decided 2026-10-29) was **Unreal Engine 5.7 + MetaHuman**, pre-baked MetaHuman body
morph targets driven by MediaPipe + SMPL-X measurements over a **UDP** bridge, garments from **CLO3D**.

What exists now is a **Blender + SMPL-X** implementation of the same idea:

| Planned | Built |
|---|---|
| Unreal + MetaHuman hidden body | **SMPL-X digital twin in Blender** (rigged from `SMPLX_NEUTRAL.npz`) |
| UDP bridge to Unreal | **TCP** newline-JSON on 127.0.0.1:8766 + **shared memory** for camera frames |
| MetaHuman morph targets for body shape | **SMPL-X betas** estimated live, applied as a shape key |
| Unreal cloth | **custom XPBD cloth solver** (numpy) — Blender's built-in cloth was too slow |
| CLO3D garments | upload pipeline ready; only 2 **generated test garments** so far |
| MakeHuman mesh (named in later specs) | **not in the repo**; everything runs on the SMPL-X twin |

**Undecided:** whether Blender/SMPL-X replaces the Unreal/MetaHuman plan, or the Phase 3 MetaHuman
morph-fit test (the original high-risk go/no-go) still has to be done. Decide with the team; until
then, describe the Blender version as what actually runs.

## 3. Roadmap status

| Phase | Status |
|---|---|
| 0 Repo setup | Done |
| 1 Body tracking + measurements | Built; synthetic tests pass; **not validated against tape measurements on a real person** |
| 2 Bridge | Done (Blender/TCP, see §2) |
| 3 MetaHuman morph fit (go/no-go) | **Not started** |
| 4 Garment on mirror + hide real clothes + lighting | Garment-only Mirror Mode works; **clothing hiding and light matching not done** |
| 5 Garment pipeline | Upload/fit/library done; **no real CLO3D garments** |
| 6 Cloth sim + sizes | Solver works (~7–9 Hz on the laptop); fit styles yes, S/M/L sizes no |
| 6.5 CatVTON photo refinement | **Not working** (only run stopped at step 1/20, no output) |
| 7 QR / catalogue / UI | Only the Blender clothing-library panel |
| 8 Mirror rig + pilot | Not started; no retail partner yet |

## 4. Architecture as built

```
Webcam (640x480 @ 30 fps MJPG, OpenCV)
  -> ThreadedCamera (latest frame only)
  -> VFR-CameraFeed thread -> shared memory "vfr_camera_frame" -> Blender background (~22 fps)
  -> VFR-ServiceWorker: YOLO11n-seg + ByteTrack (all people) -> PersonSelector (lock one person)
       -> frame masked to the selected person's silhouette
       -> MediaPipe Pose (full) + Hands + Face (VIDEO mode, One-Euro smoothed)
  -> VFR-SMPLXFit thread: SMPL-X solve (pose, position, limits, collision, head, hands)
       + body-shape calibration (betas)
  -> TCP JSON packet -> Blender receiver (src/blender_smplx_receiver.py)
       -> SMPLX_Twin rig + pose correctives + body shape key + Limit Rotation constraints
       -> camera matched to intrinsics, twin placed in camera space
       -> wardrobe: garment bound with Surface Deform + XPBD cloth on a worker thread
       -> Mirror Mode: twin drawn with the camera image projected on it (invisible, occludes)
```

## 5. Key files

| Area | Files |
|---|---|
| Dashboard / service | `src/camera/dashboard.py`, `service.py`, `tracking.py`, `capture.py`, `drawing.py`, `protocol.py` |
| SMPL-X solver | `src/camera/smplx_fitter.py` |
| Limits / collision / shape | `src/camera/body_model.py`, `body_collision.py`, `body_shape.py`, `config/body_model.json` |
| People | `src/camera/person_tracker.py` (`models/yolo11n-seg.pt`) |
| Camera frames | `src/camera/frame_share.py`; calibration `scripts/calibrate_camera.py --camera KEY` -> `config/cameras/<key>.json` |
| Camera sources / switching | `src/camera/sources.py` (CameraSpec, webcam/MJPEG/file readers, quality), `camera_manager.py` (discovery by type, Phone Link check, scrcpy USB, Wi-Fi scan, per-camera profiles), `camera_panel.py` (dashboard UI) |
| Performance | `src/camera/performance.py` (Low/Balanced/High/Auto profiles, governor), `scripts/benchmark.py` -> `outputs/benchmarks/` |
| Blender twin | `src/blender_smplx_receiver.py`, `launch_blender_twin.bat` |
| Clothing | `src/garments/` (`registry.py`, `process_garment.py`, `cloth_sim.py`, `blender_wardrobe.py`), `config/fabrics.json`, `scripts/seed_garments.py`, library in `assets/garments/` (git-ignored) |
| Tests | `tests/test_smplx_fitter.py`, `test_body_anatomy.py`, `test_feet.py`, `test_overlay_accuracy.py`, `test_body_shape.py`, `test_person_selector.py`, `test_cloth_sim.py`, `test_camera_subsystem.py`, `test_camera_switching.py` (unittest); Blender: `blender_twin_check.py`, `blender_wardrobe_check.py` |
| Old / legacy | `src/blender_pose_receiver.py`, `blender_arms_head.py`, `blender_vfr_startup.py` (MakeHuman `Human.rig`, Linux paths), `backups/` |

## 6. How to run

1. `launch_dashboard.bat` -> **Start** (person auto-selected if alone; tap a box to select otherwise).
2. **Open Digital Twin in Blender** (or `launch_blender_twin.bat`). Log: `outputs/logs/blender_twin.log`.
3. Body calibration starts on selection: stand facing the camera, arms slightly out, until 25/25.
4. Clothing: once `python scripts/seed_garments.py`; Blender 3D View sidebar **VTryOn** -> Wear -> Mirror Mode.
   First Mirror Mode switch can show grey ~20 s (EEVEE shader compile).
5. Camera calibration (recommended, per camera): close the dashboard,
   `python scripts/calibrate_camera.py --list`, then `--camera <key>` with a printed checkerboard.
   Until then a 60° horizontal FOV is assumed.
5b. Cameras: dashboard Camera box. Pick from the dropdown (typed: Built-in / USB / DroidCam / Phone
   Link / Wi-Fi phone ...), then **Switch Camera** (works while tracking runs). **Connect Phone** sets up
   Phone Link or DroidCam/IP Webcam Wi-Fi (Windows), or scrcpy USB / Wi-Fi (Linux). The Profile combo
   offers Auto/Low/Balanced/High. Details: `docs/CAMERAS.md`.
5c. Benchmark: `python scripts/benchmark.py --profile low --cores 2 --source <photo|URL|camera>`.
6. Siddharth's machine after pull: `pip install lap`; download `models/yolo11n-seg.pt`
   (`python -c "from ultralytics.utils.downloads import attempt_download_asset as d; d('models/yolo11n-seg.pt')"`).

## 7. What each subsystem does (decisions + why)

**Tracking (`tracking.py`, `smplx_fitter.py`)**
- MediaPipe → SMPL-X conversion is `(x, -y, -z)`; the original `(x, -y, z)` was a mirror bug.
- Solver: L-BFGS (strong Wolfe, lr 1.0, 8 iters/frame, 60 on cold start) over global orientation,
  21 body joints and camera-space position. 25 keypoints / 24 bone directions; weights in
  `config/body_model.json` and the fitter (reprojection 150, depth 0.5, limits 50, collision 3000,
  temporal 0.1, head 1.0, upright 0.05 / 3.0 when hips hidden, 35° lean cap).
- Custom joint-only FK (≈7× faster than smplx's); fit runs on its own thread.
- Landmarks outside the image are ignored (MediaPipe invents off-screen legs with high visibility).
- Feet: heel + toe *skin points* matched to MediaPipe heel/foot-index (toe tip was wrongly matched to the
  foot joint). Head: face-landmarker rotation, accepted only if it agrees < 45° with ears→eyes.
- Fingers: analytic per-segment from 21 hand landmarks, max bend 110°.
- One-Euro filters: 2D (1.0, 0.007), world + hands (1.5, 0.5).
- Models: `pose_landmarker_full` default (lite fallback); heavy never tested.

**Anatomy (`body_model.py`, `body_collision.py`)**: per-joint Euler limits in Blender's convention
(same JSON drives the solver clamp and Blender Limit Rotation constraints); capsule self-collision
from the mesh's skin weights (penalty inside the solve).

**People (`person_tracker.py`)**: YOLO11n-seg + ByteTrack; states IDLE/DETECTING/SELECTING/LOCKED/
TEMPORARILY_LOST/REACQUIRING/LOST/RESET; MediaPipe sees only the selected silhouette; re-acquire only
a new ID that overlaps, matches clothing colour, was never co-present, and is the only candidate;
LOST after 5 s needs explicit reselection. No face recognition, nothing stored.

**Body shape (`body_shape.py`)**: guided calibration (facing < 25°, upright < 12°, arms ≥ 20° from torso,
legs straight); evidence = 11 segment lengths + silhouette waist/hip width ratios (chest excluded:
arm touches torso, +3 cm bias); Gauss-Newton on betas (reg 0.001); refinement only if a measurement
moves > 1.5 cm; rate-limited morph. Measurement report: observed vs model-inferred, with confidence;
circumferences are model-inferred (front camera cannot see depth). No left/right asymmetry.

**Blender twin**: identity-rest bones (SMPL-X rotations apply 1:1); Basis = template, `VFR_BodyShape`
key = customer shape, `VFR_PoseCorrectives` key (worker thread); camera from intrinsics; twin placed
from `transl`; live background = camera background image (viewport) + emission plane (render).

**Clothing (`src/garments/`)**
- Blender built-in cloth measured: 68 ms/step free-fall, > 2 s/step in body contact, no grabbing ->
  custom XPBD solver (stretch, bend, tethers, pins, own-skin half-space, 11 capsules + 2 torso,
  swept hand spheres, pinch grab, teleport snap, bounded memory). No self-collision.
- Garment follows body via Surface Deform bound at template shape + garment bind pose.
- Processing in a separate headless Blender: canonical mesh + seam weld, unit/orientation fix,
  category guess, keep-if-authored-on-body placement, A-pose sleeve angle, conform without scaling
  (only penetrating vertices, smoothed displacement), pin weights, validation, preview, report.
  Photos rejected (need 3D reconstruction). Originals never modified; delete asks separately.
- Mirror Mode: Blender's "Camera" texture coordinate has **+Z into the scene** (measured).
- Cloth solver submissions are capped at the profile's `cloth_hz`, which travels in the pose packet as `quality`.

**Cameras (`sources.py`, `camera_manager.py`, `camera_panel.py`)**
- Every source goes through `open_reader(spec)`: MSMF on Windows (hardware + Phone Link), DSHOW (DroidCam/OBS
  virtual cams), V4L2 on Linux (incl. scrcpy USB phone via v4l2loopback), MJPEG HTTP (Wi-Fi phone apps), file.
- Windows IR cameras are filtered out (they never open).
- `switch_camera`: the new camera must deliver frames before the old one is released. The worker
  then resets pose filters, the solver warm start, ByteTrack and the lock. The body shape, Blender
  connection, garment and profile are kept.
- Each camera has its own calibration in `config/cameras/<key>.json`; the legacy global file is only
  used for a local non-phone camera.
- Health: no frames for 2 s → alert plus a fallback offer, with self-reconnect. Auto-fallback is off
  by default and limited to once per 60 s. Below 12 fps for 5 s → alert.
- Profiles Low/Balanced/High/Auto (`performance.py`). Auto degrades in this order: cloth → detection
  rate → hands/face rate → detection size → solver iterations. It never touches pose,
  limits/collision or garment attachment, and has hysteresis.
- Profile changes are applied by the worker thread (never swap the pose model mid-inference).

## 8. Measured results (synthetic unless stated)

| Test | Result |
|---|---|
| Pose fit, front/side/rear + 360° turn | 0.5° static, 1.7–1.9° in motion |
| Overlay with MediaPipe-like noise | image error 22.9 → 9.1 px, 3D 19.2 → 12.8° (2D reprojection) |
| Feet (forward/out/in/one foot/heel/toe/seated) | yaw within ~1°, worst 4.2° (was 11.2°) |
| Head nod+tilt+turn | 2.4° → 0.3° with face matrix; live agreement 3.7° median (convention confirmed) |
| Joint limits / collision | hyperextension blocked; 6.7 cm penetration requests → 0.00 cm; smooth |
| Person selector | 22/22 scenario checks incl. silhouette masking of a bystander's hand |
| Body shape (rendered synthetic people) | height 0.2–1.9 cm (template 2–9 cm), segments ≤ 1.4 cm, waist/hip ≤ 1.9 cm, pose drift 0.00 cm, A/B switch correct |
| Blender twin | 0.13 mm vs SMPL-X (shape + correctives); constraints == solver clamp; tick ~6–8 ms; memory flat |
| Cloth solver | 4% max stretch, settles, no torso penetration, push dent 3.8 cm, grab +14.4 cm local, release returns, jump lag 8.9 cm, glitch-stable |
| Worn T-shirt in Blender | 0.9% inside standing, 0.0% arms raised, 3.7% armpit pinch arms-down, 2.5 cm jump lag, refits new shape |
| Mirror Mode | render == camera image without garment (p99 diff 0.004); only shirt pixels change; live viewport verified |
| Live (webcam, laptop) | camera 30 fps; tracking 3–7 fps; detector ~45–58 ms; fit 100–500 ms under load; cloth 104–160 ms/step in GUI (~7–9 Hz) |

| Camera switching (photo "PC camera" ↔ local MJPEG "Wi-Fi phone") | 7/7 tests: tracking resumes 0.5–0.6 s after switch, no restart, per-camera intrinsics, shape + Blender link kept, disconnect alert/reconnect, auto-fallback once |
| Benchmark 2026-11-28 (**on battery, CPU 1.5/2.3 GHz**, looped photo) | Balanced 8 threads: 2.8 fps tracking, 1.6 fits/s, capture→pose 1.2 s median, 64% CPU, 0.64 GB. Low 2 cores 640×360: 1.4 fps; 320×240: 2.0 fps. Auto 2 cores: 0.8 fps. Fit ~600 ms is the latency bottleneck. **§15 targets (15 fps, <150 ms) not met** |

**Not yet measured:** mains-power benchmark, a real phone (Phone Link / DroidCam / scrcpy), Linux camera
paths, a 30-minute soak, tape-measured real people (height, shoulder, chest, waist, hip, inseam — inseam
not even computed), heavy pose model, GPU machine performance, multi-person live test, CatVTON output.

## 9. CatVTON (Phase 1 photo try-on) — `E:\ChetnaVerse\Products\TryOn` (outside this repo)

- `try_on.py` uses CatVTON `CatVTONPipeline` + `AutoMasker`, CPU float32 (torch 2.4.0+cpu,
  diffusers 0.31.0, transformers 4.46.3, accelerate 1.1.1, Python 3.11.9).
- detectron2/DensePose: CatVTON's **vendored source** (its compiled `_C` is Linux-only); not pip-installed.
- Only run (2026-08-27): demo pair, upper garment, 20 steps, default 768×1024 (not logged) —
  **19 min 42 s for step 1/20 (~6 h projected); stopped; no output image.**
- Next: run at 512×682 / 10 steps, or on the RTX 4050.
- **License: CatVTON is CC BY-NC-SA 4.0 (non-commercial).** Before any paid pilot get a commercial
  licence, switch to a clean-licence model (e.g. DCI-VTON, MIT) or a commercial API.

## 10. Versions (main repo venv)

Python 3.11.9, torch 2.5.1+cpu, MediaPipe 1.2.3, OpenCV 5.0.0, NumPy 2.4.6, smplx 0.1.28,
ultralytics 8.4.211, lap 0.5.14, Blender 5.3.0 (Utsav) / 5.2.2 (Siddharth).
`requirements.txt` is unpinned apart from the torch install command in its comment.

## 11. Known limitations / next steps

1. Decide Blender/SMPL-X vs Unreal/MetaHuman (Phase 3).
2. Validate measurements against tape on 2–3 real people; add inseam.
3. Calibrate the camera; undistort frames; real height input for absolute scale.
4. Performance: CPU saturated on the laptop (tracking 3–7 fps on mains, 2.8 on battery; cloth 7–9 Hz);
   2-core low-end not viable yet. Options:
   - re-benchmark on mains and on the RTX machine;
   - tune torch threads vs MediaPipe;
   - skip hands when the wrists are not visible;
   - a decimated cloth proxy or a compiled solver.
4b. Phones untested on real hardware: Phone Link, the DroidCam client, scrcpy USB (Linux), real Wi-Fi.
5. Hide the customer's real clothes (segmentation + inpainting); lighting match.
6. Real CLO3D garments authored on the base body; sizes S/M/L; cloth self-collision.
7. MakeHuman retarget only if that `.blend` is added to the repo.
8. CatVTON: finish a run, then sort out licensing.
9. Open business questions: pilot retail partner, final mirror hardware (depth camera?), commercial
   licensing for generative refinement.

## 12. Costs (estimates)

Per mirror ≈ ₹2.5–3.5 L · power ~₹1–1.5 k/month · garments ₹2–8 k/SKU · pilot ≈ ₹5–7 L excl. salaries.

## 13. How to work on this project

- Work one phase at a time; respect explicit out-of-scope callouts; don't build ahead.
- Product/architecture decisions are made with Utsav first; implement after.
- Keep answers short. Utsav shares screenshots/output; iterate from those.
- Measure before claiming performance; mark unvalidated features as experimental.
- No hardcoded machine paths; keep Windows and Linux instructions separate.
- Don't commit model weights or the garment library (`models/`, `assets/garments/`, `outputs/` are git-ignored).
- Specs pasted in chat often say "MakeHuman" — the working body is the SMPL-X twin; confirm before switching.
