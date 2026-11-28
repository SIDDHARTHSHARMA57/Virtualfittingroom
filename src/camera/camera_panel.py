"""
Dashboard camera panel (administrator): list of AVAILABLE cameras by type, switch without restarting,
connect a phone (Phone Link / DroidCam / IP Webcam / USB scrcpy), preview, profile, live status.
"""
import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from typing import List, Optional

import cv2
from PIL import Image, ImageTk

from src.camera.sources import CameraSpec
from src.camera import camera_manager as cm

IS_WIN = sys.platform.startswith("win")
ADD_WIFI = "+ Add DroidCam / IP Webcam (Wi-Fi)..."
ADD_USB = "+ Connect phone by USB (scrcpy)..."
PHONE_LINK = "Phone Link / Connected Camera setup..."
FG, BG = "#abb2bf", "#25252c"


class CameraPanel:
    def __init__(self, parent, app):
        self.app = app
        self.cameras: List[CameraSpec] = []
        self.usb_bridge = cm.UsbPhoneBridge() if not IS_WIN else None
        self.var_cam = tk.StringVar(value="(searching for cameras...)")
        self.var_res = tk.StringVar(value="640x480")
        self.var_profile = tk.StringVar(value="Balanced")
        self.var_status = tk.StringVar(value="")
        self._ui_q: "queue.Queue" = queue.Queue()   # worker threads -> Tk main thread
        app.root.after(100, self._drain)

        r = tk.Frame(parent, bg=BG)
        r.grid(row=0, column=0, columnspan=2, sticky="we")
        self.cb = ttk.Combobox(r, textvariable=self.var_cam, state="readonly", width=34)
        self.cb.pack(side=tk.LEFT)
        self.cb.bind("<<ComboboxSelected>>", self._on_pick)
        tk.Button(r, text="Refresh", command=self.refresh).pack(side=tk.LEFT, padx=3)

        r2 = tk.Frame(parent, bg=BG)
        r2.grid(row=1, column=0, columnspan=2, sticky="we", pady=2)
        tk.Label(r2, text="Res", fg=FG, bg=BG).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.var_res, values=["640x480", "640x360", "1280x720", "320x240"],
                     state="readonly", width=9).pack(side=tk.LEFT, padx=2)
        tk.Label(r2, text="Profile", fg=FG, bg=BG).pack(side=tk.LEFT, padx=(6, 0))
        cbp = ttk.Combobox(r2, textvariable=self.var_profile, values=["Auto", "Low", "Balanced", "High"],
                           state="readonly", width=9)
        cbp.pack(side=tk.LEFT, padx=2)
        cbp.bind("<<ComboboxSelected>>", lambda e: self.app.service and self.app.service.set_profile(self.profile()))

        r3 = tk.Frame(parent, bg=BG)
        r3.grid(row=2, column=0, columnspan=2, sticky="we", pady=2)
        tk.Button(r3, text="Switch Camera", command=self.switch, bg="#61afef").pack(side=tk.LEFT)
        tk.Button(r3, text="Connect Phone", command=self.connect_phone, bg="#c678dd").pack(side=tk.LEFT, padx=3)
        tk.Button(r3, text="Preview", command=self.preview).pack(side=tk.LEFT)
        tk.Label(parent, textvariable=self.var_status, fg="#e5c07b", bg=BG, justify=tk.LEFT, anchor="w",
                 wraplength=300).grid(row=3, column=0, columnspan=2, sticky="we")
        self.refresh()

    def _post(self, fn):
        """Tk is single-threaded: background work hands its UI update to the main thread."""
        self._ui_q.put(fn)

    def _drain(self):
        while not self._ui_q.empty():
            try:
                self._ui_q.get_nowait()()
            except Exception as exc:
                self.var_status.set(f"FAILED: {exc}")
        self.app.root.after(100, self._drain)

    # ---------------- list ----------------
    @staticmethod
    def _entry(c: CameraSpec) -> str:
        return f"[{c.connection}] {c.label}"

    def refresh(self):
        self.var_status.set("Searching for cameras...")

        def work():
            cams = cm.discover_all()
            self._post(lambda: self._set_cameras(cams))
        threading.Thread(target=work, daemon=True).start()

    def _set_cameras(self, cams: List[CameraSpec]):
        self.cameras = cams
        extra = [ADD_WIFI] + ([PHONE_LINK] if IS_WIN else [ADD_USB])
        self.cb.configure(values=[self._entry(c) for c in cams] + extra)
        active = self.app.service.camera_spec.key if self.app.service else None
        pick = next((c for c in cams if c.key == active), cams[0] if cams else None)
        self.var_cam.set(self._entry(pick) if pick else "(no camera found - connect one, then Refresh)")
        if self.app.service:
            self.app.service.fallback_candidates = list(cams)
        self.var_status.set(f"{len(cams)} camera(s) available")

    def _on_pick(self, _e=None):
        v = self.var_cam.get()
        if v == ADD_WIFI:
            self.add_wifi()
        elif v == ADD_USB:
            self.add_usb()
        elif v == PHONE_LINK:
            self.phone_link()

    def selected(self) -> Optional[CameraSpec]:
        spec = next((c for c in self.cameras if self._entry(c) == self.var_cam.get()), None)
        if spec is not None:
            w, h = (int(x) for x in self.var_res.get().split("x"))
            spec.width, spec.height = w, h
        return spec

    def profile(self) -> str:
        return self.var_profile.get().lower()

    # ---------------- actions ----------------
    def switch(self):
        spec = self.selected()
        if spec is None:
            messagebox.showinfo("Camera", "Pick a camera from the list first.")
            return
        if not self.app.service:
            self.var_status.set(f"{spec.label} will be used when tracking starts")
            return
        self.var_status.set(f"Switching to {spec.label}...")

        def work():
            ok, msg = self.app.service.switch_camera(spec)
            self._post(lambda: self.var_status.set(("OK: " if ok else "FAILED: ") + msg))
        threading.Thread(target=work, daemon=True).start()

    def connect_phone(self):
        if IS_WIN:
            choice = messagebox.askyesnocancel(
                "Connect Phone", "Yes = Phone Link / Connected Camera (Windows 11)\n"
                                 "No = DroidCam / IP Webcam over Wi-Fi\n\n"
                                 "(DroidCam's USB/Wi-Fi Windows client appears in the camera list automatically.)")
            if choice is None:
                return
            self.phone_link() if choice else self.add_wifi()
        else:
            choice = messagebox.askyesnocancel("Connect Phone", "Yes = USB (scrcpy, lowest latency)\nNo = Wi-Fi")
            if choice is None:
                return
            self.add_usb() if choice else self.add_wifi()

    def phone_link(self):
        st = cm.phone_link_status()
        if st.get("available"):
            messagebox.showinfo("Phone Link", st["reason"] + "\nSelect it in the camera list and press Switch Camera.")
            self.refresh()
            return
        steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(st.get("steps", [])))
        messagebox.showinfo("Phone Link", f"{st['reason']}.\n\n{steps}" if steps else st["reason"])

    def add_wifi(self):
        self.var_status.set("Scanning the local network for DroidCam / IP Webcam...")

        def work():
            found = cm.scan_wifi_phones()
            self._post(lambda: self._wifi_found(found))
        threading.Thread(target=work, daemon=True).start()

    def _wifi_found(self, found: List[str]):
        hint = ("Found: " + ", ".join(found)) if found else "No phone found automatically."
        addr = simpledialog.askstring(
            "Phone over Wi-Fi", f"{hint}\n\nStart DroidCam (port 4747) or IP Webcam (port 8080) on the phone,\n"
                                f"same Wi-Fi as this computer, then enter its address (e.g. 192.168.1.23:4747):",
            initialvalue=found[0].split("//")[1].split("/")[0] if found else "", parent=self.app.root)
        if not addr:
            self.var_status.set("")
            return
        spec = cm.wifi_spec(addr.strip())
        self.var_status.set(f"Checking {spec.device}...")

        def work():
            p = cm.probe(spec)
            def done():
                if p is None:
                    self.var_status.set(f"FAILED: no video from {spec.device} (app running? same network?)")
                    return
                cm.save_source(spec)
                self.var_status.set(f"OK: {spec.label}: {p['resolution']} {p['fps']} fps, quality {p['rating']}")
                self._set_cameras([c for c in self.cameras if c.key != spec.key] + [spec])
                self.var_cam.set(self._entry(spec))
            self._post(done)
        threading.Thread(target=work, daemon=True).start()

    def add_usb(self):
        info = cm.UsbPhoneBridge.check()
        if not info["ready"]:
            messagebox.showinfo("USB phone", "To finish setup:\n\n" + "\n".join(f"- {s}" for s in info["steps"]))
            return
        try:
            w, h = (int(x) for x in self.var_res.get().split("x"))
            spec = self.usb_bridge.start(w, h)
        except RuntimeError as exc:
            messagebox.showerror("USB phone", str(exc))
            return
        self._set_cameras([c for c in self.cameras if c.key != spec.key] + [spec])
        self.var_cam.set(self._entry(spec))
        self.var_status.set(f"Phone streaming over USB into {spec.device}. Press Switch Camera.")

    def preview(self):
        spec = self.selected()
        if spec is None:
            return
        active = self.app.service and self.app.service.camera_spec.key == spec.key
        if active:
            self.var_status.set("That camera is live in the main preview.")
            return
        self.var_status.set(f"Opening {spec.label} for a preview...")

        def work():
            p = cm.probe(spec, frames=10)
            self._post(lambda: self._show_preview(spec, p))
        threading.Thread(target=work, daemon=True).start()

    def _show_preview(self, spec, p):
        if p is None:
            self.var_status.set(f"FAILED: {spec.label}: no video (busy or disconnected)")
            return
        win = tk.Toplevel(self.app.root)
        win.title(f"Preview - {spec.label}")
        img = cv2.cvtColor(cv2.resize(p["frame"], (480, int(480 * p["frame"].shape[0] / p["frame"].shape[1]))),
                           cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(img))
        lbl = tk.Label(win, image=photo)
        lbl.image = photo
        lbl.pack()
        issues = "; ".join(p["issues"]) or "no issues"
        tk.Label(win, text=f"{spec.connection} | {p['resolution']} | {p['fps']} fps | quality {p['rating']}: {issues}").pack()
        self.var_status.set("")

    # ---------------- live status ----------------
    def update(self, stats: dict):
        cam, prof = stats.get("camera", {}), stats.get("profile", {})
        if not cam:
            return
        q = cam.get("quality", {})
        txt = (f"Active: [{cam.get('connection')}] {cam.get('camera')}\n"
               f"{cam.get('resolution')} @ {cam.get('capture_fps', 0):.0f} fps actual | "
               f"{'calibrated' if cam.get('calibrated') else 'NOT calibrated (60 deg FOV guess)'}\n"
               f"Tracking suitability: {q.get('rating', '?')}" + (f" - {'; '.join(q.get('issues', []))}" if q.get("issues") else "")
               + f"\nProfile: {prof.get('mode', '?')}" + (f" (step {prof['rung']})" if prof.get("mode") == "auto" else ""))
        if cam.get("alert"):
            txt += f"\n! {cam['alert']}"
        self.var_status.set(txt)
