# Cameras, phones and performance profiles

Spec §16 (switchable camera system) and §15 (low-end hardware). Last updated 2026-11-28.

## 1. What runs

Every video source sits behind one interface, `open_reader(spec)` in `src/camera/sources.py`. It returns
`read() -> (ok, BGR frame)` and `release()`, so tracking, retargeting and Blender never know where frames
come from.

| Source | How | Platform |
|---|---|---|
| Built-in / USB webcam | OpenCV Media Foundation (MSMF) | Windows |
| Phone via **Phone Link / Connected Camera** | Windows 11 exposes the phone as a normal camera → MSMF | Windows 11 (build ≥ 22000) |
| **DroidCam / Iriun / Camo / EpocCam / OBS** desktop clients (USB or Wi-Fi) | registered DirectShow virtual cameras → DSHOW | Windows |
| Built-in / USB webcam, DroidCam Linux client | V4L2 (`/sys/class/video4linux`) | Linux |
| Phone over **USB** | `scrcpy --video-source=camera --v4l2-sink=/dev/videoN` (needs `v4l2loopback`) → V4L2 | Linux |
| Phone over **Wi-Fi** (DroidCam app, IP Webcam app) | HTTP MJPEG reader that keeps only the newest frame (`:4747/video`, `:8080/video`) | both |
| Video file / photo | looped; used for tests and benchmarks | both |

Discovery is in `src/camera/camera_manager.py` (`discover_all()`):

- Windows: PnP names are mapped to MSMF indices, with IR cameras removed (Windows Hello IR does not open).
  DirectShow-only virtual cameras are listed from the registry.
- Each name is labelled with its type: Built-in camera, USB camera, DroidCam, Phone Link, OBS Virtual
  Camera, Iriun Webcam, USB phone (scrcpy), Wi-Fi phone.
- Wi-Fi phones that were added earlier are remembered in `config/cameras.json`.

## 2. Dashboard (administrator)

The **Camera** box replaces the old Device/Resolution fields:

- **Dropdown**: every available camera as `[type] name`, plus:
  - `+ Add DroidCam / IP Webcam (Wi-Fi)...`, which scans the local /24 and then asks for the address;
  - `Phone Link / Connected Camera setup...` (Windows), which checks the Windows build, that Phone Link is
    installed and whether a phone camera is exposed, then lists the remaining setup steps;
  - `+ Connect phone by USB (scrcpy)...` (Linux).
- **Refresh** searches again.
- **Res** and **Profile** (Auto / Low / Balanced / High). The profile applies live.
- **Switch Camera** hot-swaps the source while tracking runs.
- **Connect Phone** chooses Phone Link or Wi-Fi (Windows), or USB or Wi-Fi (Linux).
- **Preview** opens a snapshot of a camera that is *not* live, with resolution, FPS and quality.
- **Status** shows:
  - the active camera and its connection type;
  - actual resolution and FPS;
  - calibrated / not calibrated;
  - tracking suitability (good / fair / poor) with reasons (low resolution, < 15 fps, too dark,
    overexposed, blurry, noisy);
  - the profile;
  - alerts.

## 3. Switching without restart (`TrackingService.switch_camera`)

1. The new camera is opened and must deliver a frame **before** the old one is released. A failed switch
   leaves the current camera running.
2. Actual size → that camera's intrinsics (§4).
3. The worker thread then resets the image-space state: pose filters, the solver warm start and position,
   ByteTrack IDs and the person lock. The person is re-locked automatically if alone.
4. **Kept**: the service, its threads, the Blender TCP connection (so the worn garment and wardrobe state
   in Blender are untouched), the measured **body shape** (betas), and the profile.

## 4. Per-camera calibration

`config/cameras/<key>.json` holds rotate, mirror, width, height, fx, fy, cx, cy, dist and hfov_deg.

- Intrinsics are scaled to the running resolution.
- Two cameras never share a calibration. The old `config/camera_intrinsics.json` is used only for a local
  non-phone camera without its own profile.
- Uncalibrated cameras use `hfov_deg` (default 60°) and the dashboard says so.

```
python scripts/calibrate_camera.py --list
python scripts/calibrate_camera.py --camera <key> --width 640 --height 480
```

Phones held in portrait: set `"rotate": 90` (or 270) in that camera's profile. If the phone app already
mirrors, set `"mirror": false`.

## 5. Disconnects

`_check_camera_health` runs on every worker tick:

- **No frame for more than 2 s**: alert `'<camera>' disconnected - reconnecting... Switch to: <others>`. The
  capture thread keeps reconnecting by itself; when frames return the alert reads `reconnected`.
- **Auto-fallback** is off by default (`service.auto_fallback`). When enabled it switches to the first other
  camera **at most once per `fallback_cooldown_s` (60 s)**, so an unstable phone cannot cause switch ping-pong.
- **Below 12 fps for more than 5 s**: low-FPS alert suggesting another camera.

## 6. Performance profiles (`src/camera/performance.py`)

| Knob | Low | Balanced | High |
|---|---|---|---|
| Pose model | lite | full | full |
| Person detection every N frames / input size | 3 / 256 | 2 / 320 | 1 / 416 |
| Hands / face every N frames | 2 / 3 | 1 / 2 | 1 / 1 |
| SMPL-X solver iterations per frame | 5 | 8 | 12 |
| Cloth substeps / iterations / update rate | 2 / 4 / 8 Hz | 3 / 6 / 15 Hz | 4 / 8 / 30 Hz |

Profiles apply to every camera type. Cloth knobs travel in the pose packet to Blender's wardrobe, which
limits its solver to `cloth_hz`.

**Auto** starts from Balanced. When the measured tracking rate averages below 90% of 15 fps over 5 s, it
steps down one rung. The rungs, in priority order, are:

1. cloth detail and rate;
2. detection every 3 frames;
3. hands every 2 frames, face every 3;
4. detection every 5 frames at 256 px;
5. solver at 5 iterations.

It never touches body pose (it runs every frame), joint limits, collision or garment attachment. It
steps back up only after more than 130% of target for 10 s (hysteresis).

## 7. Tests

`python -m unittest tests.test_camera_switching -v`: 7 tests, all pass (2026-11-28, ~45 s). No hardware is
needed: a looped person photo plays the computer camera and a local MJPEG server plays a Wi-Fi phone.

- **Switch**: computer camera → phone with no restart (same worker thread). Tracking resumed **0.5–0.6 s**
  after the switch. The phone's own calibration was applied (1280×720 profile scaled to 640×360 → fx 500).
  Body shape was kept, and the Blender TCP connection was the same with new poses arriving.
- **Failed switch** (unreachable phone): the current camera keeps running.
- **Wi-Fi drop**: a `disconnected` alert naming the fallback camera, no automatic switch, then
  `reconnected` once the phone was back.
- **Auto-fallback**: exactly one switch, then 50 further dead-camera checks caused no ping-pong. Tracking
  resumed on the fallback.
- **Profile change at runtime**: the pose model swapped lite ↔ full and solver iterations changed.
- **Governor**: walks the ladder one rung at a time, cloth first, pose model never degraded; does not
  oscillate at 14–19 fps; restores only after ≥ 10 s of headroom.
- **Quality**: good frame rated good; dark, 320×240, noisy and 8 fps frames are flagged with reasons.
- **Camera-type names** and the Wi-Fi spec.

**Not tested (needs hardware)**: a real phone over Phone Link, the DroidCam Windows client, scrcpy USB on
Linux, a real Wi-Fi network (latency/jitter), unplugging a USB webcam, and the Linux camera paths in
general.

## 8. Benchmarks

`python scripts/benchmark.py --profile <p> --cores <n> --width W --height H --source <camera|URL|file>` writes
`outputs/benchmarks/*.json`.

### Measured 2026-11-28

**Conditions**:

- Utsav's laptop (i7 10th gen, 4 cores / 8 threads, 16 GB, no GPU), **running on battery**: 36%, CPU at
  1.5 of 2.3 GHz.
- Chrome and IDEs were open.
- Source: a looped demo photo (upper body, legs cut off).
- 45 s per run after a 10 s warm-up.
- Blender and cloth were not running.

| Run | Cores | Res | Camera fps | Tracking fps (min) | SMPL-X fits/s | Capture→pose median / p95 ms | CPU (whole machine) | RAM peak MB | Person locked |
|---|---|---|---|---|---|---|---|---|---|
| Balanced | 8 | 640×480 | 24.4 | 2.8 (2.2) | 1.6 | 1184 / 1421 | 64% | 639 | 100% |
| Low | 2 | 640×360 | 23.0 | 1.4 (0.1) | 0.8 | 1309 / 2504 | 22% | 632 | 100% |
| Low | 2 | 320×240 | 30.0 | 2.0 (1.2) | 1.4 | 1229 / 1973 | 22% | 613 | 100% |
| Auto (degraded to step 4) | 2 | 640×480 | 17.0 | 0.8 (0.1) | 0.7 | 2802 / 3854 | 23% | 670 | 100% |

Per-stage times in the same state (Balanced, 8 threads):

- pose ~110–130 ms
- hands ~110–135 ms
- face ~35 ms (every 2nd frame)
- person detection ~145–195 ms
- SMPL-X fit ~600–700 ms (4.1 s cold start)

That is roughly 3× the earlier mains-powered figures (detector 45–58 ms, tracking 3–7 fps).

**Reading it honestly**

- None of the §15 targets is met on this machine in this state. The 15 fps tracking target and the
  < 150 ms latency target are both far off.
- The SMPL-X solve (~600 ms) is the bottleneck for latency. Detection plus hands is the bottleneck for
  tracking fps.
- 2 cores give about half the tracking rate of 8, so a 2-core low-end box is not viable with the
  current CPU pipeline.
- Auto mode degraded as designed (cloth → detection → hands/face → detection size), but that did not
  recover the rate on 2 cores. The cost sits in pose and the fit, which are deliberately never degraded.
- RAM is stable: growth of 2–24 MB over 45 s, peak about 0.65 GB.

**Not measured yet**:

- mains power;
- Siddharth's RTX 4050 machine;
- a real low-end device (as opposed to `--cores` affinity, which does not reproduce a slower clock);
- a moving real person;
- a phone source;
- a 30-minute soak;
- end-to-end latency including Blender and cloth.

**Next levers, by expected gain**:

1. Solver iterations and threads: torch threads contend with MediaPipe.
2. Skip the hand landmarker when the wrists are not visible.
3. Run detection less often once locked.
4. Use the GPU machine.
