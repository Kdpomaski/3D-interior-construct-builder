#!/usr/bin/env python3
"""
Zeitview Internal 3D — Desktop GUI Application

Native Tkinter application for:
1. Loading Insta360 (or any) video / image folder
2. Extracting frames and optionally converting 360° equirectangular to perspective views
3. Preparing an ordered RGB sequence
4. Launching LingBot-Map-v2 inference or the interactive viewer (when the model is installed)

No command-line required for normal use. Double-click or run:
    python blade_mapper_gui.py
"""

import queue
import sys
import threading
import subprocess
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import model_download
from branding import APP_NAME, CREDIT_LINE, CREDIT_NOTICE
from model_download import (
    default_model_dir,
    download_progress_snapshot,
    friendly_download_error,
)
from run_progress import (
    build_lingbot_command,
    count_sampled_frames,
    default_frames_dir,
    default_reconstruction_dir,
    frame_sample_step,
    fresh_child_dir,
    list_input_images,
    load_settings,
    output_frame_total,
    prefer_saved_dir,
    progress_snapshot,
    save_settings,
)

# Try to import preprocessor
try:
    from preprocess_insta360 import (
        extract_frames_from_video,
        equirect_to_perspectives,
        probe_video_metadata,
        HAS_PY360,
    )
    import cv2
    from PIL import Image
    PREPROCESS_OK = True
except Exception as e:
    PREPROCESS_OK = False
    PREPROCESS_ERROR = str(e)


class BladeMapperApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("960x920")
        self.minsize(860, 780)

        # State
        saved_settings = load_settings()
        self.video_path = tk.StringVar()
        self.images_dir = tk.StringVar()
        self.output_dir = tk.StringVar(
            value=prefer_saved_dir(
                saved_settings.get("frames_output_dir"), default_frames_dir()
            )
        )
        self.reconstruction_output_dir = tk.StringVar(
            value=prefer_saved_dir(
                saved_settings.get("reconstruction_output_dir"),
                default_reconstruction_dir(),
            )
        )
        self.checkpoint = tk.StringVar()
        self.config_path = tk.StringVar()
        self.lingbot_dir = tk.StringVar()
        self.recon_status_text = tk.StringVar(value="Idle")
        saved_model_dir = str(saved_settings.get("model_download_dir") or "").strip()
        self._model_dir_is_auto = not saved_model_dir
        self._model_dir_internal = False
        self.model_dir = tk.StringVar(
            value=saved_model_dir or str(default_model_dir(""))
        )
        self.download_progress_text = tk.StringVar(value="Idle")

        self.equirect = tk.BooleanVar(value=True)
        self.interval = tk.DoubleVar(value=1.0)
        self.views = tk.IntVar(value=4)
        self.fov = tk.DoubleVar(value=90.0)
        self.max_frames = tk.IntVar(value=200)

        self.progress_text = tk.StringVar(value="Idle")
        self._last_post = 0.0
        self._last_percent = None
        self._ui_queue = queue.Queue()
        self._drain_after = None
        self._worker = None
        self._download_thread = None
        self._download_last_post = 0.0
        self._download_last_percent = None

        self._build_ui()
        self._schedule_drain()
        self.output_dir.trace_add("write", self._save_output_settings)
        self.reconstruction_output_dir.trace_add("write", self._save_output_settings)
        self.lingbot_dir.trace_add("write", self._on_lingbot_dir_changed)
        self.model_dir.trace_add("write", self._on_model_dir_edited)
        self._log(f"{APP_NAME} ready. Select a video or image folder to begin.")

        if not PREPROCESS_OK:
            self._log(f"WARNING: Preprocessor imports failed: {PREPROCESS_ERROR}")
            self._log("Install dependencies: pip install opencv-python-headless pillow py360convert")

    def _build_ui(self):
        header = ttk.Frame(self)
        header.pack(fill=tk.X, padx=10, pady=(10, 0))
        self.header_label = ttk.Label(
            header, text=APP_NAME, font=("TkDefaultFont", 16, "bold")
        )
        self.header_label.pack(anchor=tk.W)

        # Notebook tabs
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Tab 1: Input & Process
        tab1 = ttk.Frame(nb)
        nb.add(tab1, text="1. Input & Process")
        self._build_input_tab(tab1)

        # Tab 2: LingBot Launch
        tab2 = ttk.Frame(nb)
        nb.add(tab2, text="2. Run Reconstruction")
        self._build_launch_tab(tab2)

        # Log area at bottom
        log_frame = ttk.LabelFrame(self, text="Log")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.log = scrolledtext.ScrolledText(log_frame, height=8, state=tk.DISABLED)
        self.log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        foot = ttk.Frame(self)
        foot.pack(fill=tk.X, padx=10, pady=(0, 8))
        self.credit_label = ttk.Label(
            foot, text=CREDIT_LINE, justify=tk.LEFT, wraplength=760
        )
        self.credit_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(foot, text="Model license…", command=self._show_license).pack(
            side=tk.RIGHT, padx=(8, 0)
        )

    def _build_input_tab(self, parent):
        # Video
        f = ttk.LabelFrame(parent, text="Video Input (Insta360 export recommended)")
        f.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f, textvariable=self.video_path, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f, text="Browse…", command=self._browse_video).pack(side=tk.LEFT, padx=5)

        # Or images
        f2 = ttk.LabelFrame(parent, text="Or Image Folder")
        f2.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f2, textvariable=self.images_dir, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f2, text="Browse…", command=self._browse_images).pack(side=tk.LEFT, padx=5)

        # Options
        opt = ttk.LabelFrame(parent, text="Processing Options")
        opt.pack(fill=tk.X, padx=10, pady=5)

        ttk.Checkbutton(opt, text="Input is 360° equirectangular", variable=self.equirect).grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Label(opt, text="Frame interval (sec):").grid(row=1, column=0, sticky=tk.W, padx=5)
        ttk.Entry(opt, textvariable=self.interval, width=8).grid(row=1, column=1, sticky=tk.W)
        ttk.Label(opt, text="Views per frame:").grid(row=1, column=2, sticky=tk.W, padx=10)
        ttk.Entry(opt, textvariable=self.views, width=8).grid(row=1, column=3, sticky=tk.W)
        ttk.Label(opt, text="FOV:").grid(row=2, column=0, sticky=tk.W, padx=5)
        ttk.Entry(opt, textvariable=self.fov, width=8).grid(row=2, column=1, sticky=tk.W)
        ttk.Label(opt, text="Max frames:").grid(row=2, column=2, sticky=tk.W, padx=10)
        ttk.Entry(opt, textvariable=self.max_frames, width=8).grid(row=2, column=3, sticky=tk.W)

        # Output
        out = ttk.LabelFrame(parent, text="Output Folder (RGB frames for reconstruction)")
        out.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(out, textvariable=self.output_dir, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(out, text="Browse…", command=self._browse_output).pack(side=tk.LEFT, padx=5)

        # Process button and determinate progress
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=10, pady=(10, 0))
        self.process_btn = ttk.Button(btn_frame, text="Process Frames", command=self._start_process)
        self.process_btn.pack(side=tk.LEFT, padx=5)

        prog = ttk.Frame(parent)
        prog.pack(fill=tk.X, padx=10, pady=(6, 10))
        self.progress = ttk.Progressbar(prog, mode="determinate", maximum=100, value=0)
        self.progress.pack(fill=tk.X, padx=5)
        self.progress_label = ttk.Label(prog, textvariable=self.progress_text)
        self.progress_label.pack(anchor=tk.W, padx=5, pady=(2, 0))

    def _build_launch_tab(self, parent):
        ttk.Label(parent, text="Paths to LingBot-Map-v2 installation (required for reconstruction):").pack(anchor=tk.W, padx=10, pady=5)

        f = ttk.LabelFrame(parent, text="LingBot-Map-v2 directory")
        f.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f, textvariable=self.lingbot_dir, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f, text="Browse…", command=self._browse_lingbot).pack(side=tk.LEFT, padx=5)

        model = ttk.LabelFrame(
            parent,
            text="LingBot-Map-v2 base model (config.json and model_weights.pt)",
        )
        model.pack(fill=tk.X, padx=10, pady=5)
        model_row = ttk.Frame(model)
        model_row.pack(fill=tk.X, padx=5, pady=(5, 0))
        self.download_btn = ttk.Button(
            model_row, text="Download model", command=self._start_model_download
        )
        self.download_btn.pack(side=tk.LEFT, padx=5)
        ttk.Entry(model_row, textvariable=self.model_dir, width=62).pack(
            side=tk.LEFT, padx=5, pady=5
        )
        ttk.Button(model_row, text="Browse…", command=self._browse_model_dir).pack(
            side=tk.LEFT, padx=5
        )
        ttk.Label(
            model,
            text=(
                "Downloads the Geometric Streaming Base Model from Hugging Face "
                "(robbyant/lingbot-map-v2-base-streaming). "
                "Uses download_model.py in the LingBot directory when that script is present. "
                "A valid download already in this folder is kept."
            ),
            wraplength=840,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, padx=10, pady=(0, 2))
        self.download_progress = ttk.Progressbar(
            model, mode="determinate", maximum=100, value=0
        )
        self.download_progress.pack(fill=tk.X, padx=10, pady=(2, 0))
        ttk.Label(model, textvariable=self.download_progress_text).pack(
            anchor=tk.W, padx=10, pady=(2, 6)
        )

        f2 = ttk.LabelFrame(parent, text="Model checkpoint (.pt)")
        f2.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f2, textvariable=self.checkpoint, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f2, text="Browse…", command=self._browse_checkpoint).pack(side=tk.LEFT, padx=5)

        f3 = ttk.LabelFrame(parent, text="Config (.json)")
        f3.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f3, textvariable=self.config_path, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f3, text="Browse…", command=self._browse_config).pack(side=tk.LEFT, padx=5)

        recon = ttk.LabelFrame(
            parent,
            text="Reconstruction Output Folder (inference results, meshes, viewer exports)",
        )
        recon.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(recon, textvariable=self.reconstruction_output_dir, width=70).pack(
            side=tk.LEFT, padx=5, pady=5
        )
        ttk.Button(recon, text="Browse…", command=self._browse_reconstruction).pack(
            side=tk.LEFT, padx=5
        )

        ttk.Label(
            parent,
            text=(
                "Each inference run writes a new subfolder of predictions here "
                "(LingBot-Map-v2 requires a new folder per run). "
                "The viewer writes screenshots, GLB meshes, and videos into a new subfolder. "
                "The folder is created if it is missing, and the last choice is remembered."
            ),
            wraplength=840,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, padx=10, pady=(0, 4))

        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        self.infer_btn = ttk.Button(
            btn_frame, text="Run Inference (infer.py)", command=self._run_inference
        )
        self.infer_btn.pack(side=tk.LEFT, padx=5)
        self.viewer_btn = ttk.Button(
            btn_frame, text="Launch Interactive Viewer (demo.py)", command=self._run_demo
        )
        self.viewer_btn.pack(side=tk.LEFT, padx=5)

        ttk.Label(
            parent, textvariable=self.recon_status_text, wraplength=840, justify=tk.LEFT
        ).pack(anchor=tk.W, padx=10, pady=(0, 4))

        ttk.Label(parent, text="Note: Reconstruction requires a CUDA 12.8 GPU and the LingBot environment.\n"
                               "The viewer opens in your browser at http://localhost:8080").pack(anchor=tk.W, padx=10, pady=5)

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.insv"), ("All", "*.*")]
        )
        if path:
            self.video_path.set(path)
            self.images_dir.set("")

    def _browse_images(self):
        path = filedialog.askdirectory(title="Select Image Folder")
        if path:
            self.images_dir.set(path)
            self.video_path.set("")

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_dir.set(path)

    def _browse_reconstruction(self):
        path = filedialog.askdirectory(title="Select Reconstruction Output Folder")
        if path:
            self.reconstruction_output_dir.set(path)

    def _save_output_settings(self, *_args):
        try:
            save_settings(
                {
                    "frames_output_dir": self.output_dir.get().strip(),
                    "reconstruction_output_dir": self.reconstruction_output_dir.get().strip(),
                    "model_download_dir": self.model_dir.get().strip(),
                }
            )
        except OSError as exc:
            self._log(f"Could not remember output folders: {exc}")

    def _browse_model_dir(self):
        path = filedialog.askdirectory(title="Select model download folder")
        if path:
            self._model_dir_is_auto = False
            self.model_dir.set(path)

    def _on_model_dir_edited(self, *_args):
        if self._model_dir_internal:
            return
        self._model_dir_is_auto = False
        self._save_output_settings()

    def _on_lingbot_dir_changed(self, *_args):
        if self._model_dir_is_auto:
            self._model_dir_internal = True
            try:
                self.model_dir.set(str(default_model_dir(self.lingbot_dir.get())))
            finally:
                self._model_dir_internal = False
        self._save_output_settings()

    def _browse_lingbot(self):
        path = filedialog.askdirectory(title="LingBot-Map-v2 root directory")
        if path:
            self.lingbot_dir.set(path)

    def _browse_checkpoint(self):
        path = filedialog.askopenfilename(
            title="Select model_weights.pt",
            filetypes=[("PyTorch", "*.pt"), ("All", "*.*")]
        )
        if path:
            self.checkpoint.set(path)

    def _browse_config(self):
        path = filedialog.askopenfilename(
            title="Select config.json",
            filetypes=[("JSON", "*.json"), ("All", "*.*")]
        )
        if path:
            self.config_path.set(path)

    def _show_license(self):
        messagebox.showinfo(f"{APP_NAME} — model license", CREDIT_NOTICE)

    def _log(self, msg):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)
        self.update_idletasks()

    def _on_ui(self, callback):
        """Queue callback for the Tk thread. Workers must not touch widgets."""
        self._ui_queue.put(callback)

    def _schedule_drain(self):
        try:
            if self.winfo_exists():
                self._drain_after = self.after(30, self._drain_ui_queue)
        except tk.TclError:
            self._drain_after = None

    def _drain_ui_queue(self):
        self._drain_after = None
        try:
            while True:
                callback = self._ui_queue.get_nowait()
                try:
                    callback()
                except tk.TclError:
                    pass
        except queue.Empty:
            pass
        self._schedule_drain()

    def destroy(self):
        after_id = self._drain_after
        self._drain_after = None
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except tk.TclError:
                pass
        super().destroy()

    def _apply_progress(self, snap):
        if str(self.progress.cget("mode")) != "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=100)
        if snap.get("finished"):
            value = 100
        elif snap["percent"] is None:
            value = 0
        else:
            value = snap["percent"]
        self.progress.configure(value=value)
        self.progress_text.set(snap["label"])

    def _publish(self, done, total, start, *, force=False):
        snap = progress_snapshot(done, total, time.monotonic() - start)
        now = time.monotonic()
        if (
            not force
            and snap["percent"] == self._last_percent
            and (now - self._last_post) < 0.05
        ):
            return
        self._last_post = now
        self._last_percent = snap["percent"]
        self._on_ui(lambda s=snap: self._apply_progress(s))

    def _start_process(self):
        if not PREPROCESS_OK:
            messagebox.showerror("Missing Dependencies", "Preprocessor not available. Check log.")
            return
        video = self.video_path.get().strip()
        images = self.images_dir.get().strip()
        output = self.output_dir.get().strip()
        if not video and not images:
            messagebox.showwarning("No Input", "Select a video or image folder.")
            return
        if not output:
            messagebox.showwarning("No Output", "Choose an output folder.")
            return
        try:
            interval = float(self.interval.get())
            views = int(self.views.get())
            fov = float(self.fov.get())
            max_frames = int(self.max_frames.get())
        except (tk.TclError, ValueError):
            messagebox.showerror(
                "Invalid options",
                "Interval, views, FOV, and max frames must be numbers.",
            )
            return
        if interval < 0:
            messagebox.showerror("Invalid options", "Frame interval cannot be negative.")
            return

        options = {
            "video": video,
            "images": images,
            "output": output,
            "interval": interval,
            "views": max(1, views),
            "fov": fov,
            "max_frames": max_frames if max_frames > 0 else None,
            "equirect": bool(self.equirect.get()),
        }
        if options["equirect"] and not HAS_PY360:
            self._log(
                "py360convert is not installed; saving original frames without perspective views."
            )

        self.process_btn.configure(state=tk.DISABLED)
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=100, value=0)
        self.progress_text.set("Starting…")
        self._last_post = 0.0
        self._last_percent = None
        self._worker = threading.Thread(
            target=self._do_process, args=(options,), daemon=True
        )
        self._worker.start()

    def _do_process(self, options):
        out_dir = Path(options["output"])
        saved = 0
        skipped = 0
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            self._on_ui(lambda: self._log(f"Processing to {out_dir} …"))
            use_equirect = bool(options["equirect"] and HAS_PY360)
            per_source = options["views"] if use_equirect else 1

            if options["video"]:
                meta = probe_video_metadata(options["video"])
                step = frame_sample_step(meta["fps"], options["interval"])
                source_total = count_sampled_frames(
                    meta["frame_count"],
                    meta["fps"],
                    options["interval"],
                    options["max_frames"],
                )
                self._on_ui(lambda m=meta, s=step: self._log(
                    f"Video metadata: {m['frame_count']} frames, "
                    f"{m['fps']:.3f} fps, keeping every {s} frame(s)."
                ))
                images = []
            else:
                images = list_input_images(options["images"])
                source_total = len(images)

            output_total = output_frame_total(source_total, per_source)
            if output_total is None:
                self._on_ui(lambda: self._log(
                    "Video frame count is unavailable. Counting frames without a total."
                ))
            else:
                self._on_ui(lambda n=output_total: self._log(f"Estimated {n} output frames."))

            start = time.monotonic()
            self._publish(0, output_total, start, force=True)

            def iter_frames():
                if options["video"]:
                    for _idx, _ts, frame in extract_frames_from_video(
                        options["video"],
                        interval_sec=options["interval"],
                        max_frames=options["max_frames"],
                    ):
                        yield frame
                else:
                    for img_path in images:
                        bgr = cv2.imread(str(img_path))
                        if bgr is None:
                            self._on_ui(lambda p=img_path: self._log(
                                f"Skipped unreadable image: {p}"
                            ))
                            yield None
                        else:
                            yield bgr

            for frame in iter_frames():
                if frame is None:
                    skipped += 1
                    continue
                if use_equirect:
                    views = equirect_to_perspectives(
                        frame,
                        views=options["views"],
                        fov=options["fov"],
                        out_size=(288, 512),
                    )
                    for pers in views:
                        Image.fromarray(pers).save(out_dir / f"frame_{saved:06d}.png")
                        saved += 1
                        self._publish(saved, output_total, start)
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    Image.fromarray(rgb).save(out_dir / f"frame_{saved:06d}.png")
                    saved += 1
                    self._publish(saved, output_total, start)

            final_total = output_total if output_total is not None else saved
            snap = progress_snapshot(
                saved, final_total, time.monotonic() - start, finished=True
            )
            self._on_ui(lambda s=snap, n=saved, sk=skipped: self._process_succeeded(
                n, out_dir, s, sk
            ))
        except Exception as exc:
            self._on_ui(lambda msg=str(exc): self._process_failed(msg))

    def _process_succeeded(self, saved, out_dir, snap, skipped):
        self._apply_progress(snap)
        self.process_btn.configure(state=tk.NORMAL)
        self._log(f"Done. Saved {saved} RGB frames to {out_dir}")
        extra = ""
        if skipped:
            extra = f"\n{skipped} unreadable images were skipped."
            self._log(extra.strip())
        messagebox.showinfo(
            "Success",
            f"Processed {saved} frames.\nOutput: {out_dir}{extra}",
        )

    def _process_failed(self, message):
        try:
            self.progress.stop()
            self.progress.configure(mode="determinate")
        except tk.TclError:
            return
        previous = self.progress_text.get()
        if previous in ("Idle", "Starting…", ""):
            self.progress_text.set("Failed")
        else:
            self.progress_text.set(f"Failed — {previous}")
        self.process_btn.configure(state=tk.NORMAL)
        self._log(f"ERROR: {message}")
        messagebox.showerror("Processing Failed", message)

    def _apply_download_progress(self, snap):
        if str(self.download_progress.cget("mode")) != "determinate":
            self.download_progress.stop()
            self.download_progress.configure(mode="determinate", maximum=100)
        if snap.get("finished"):
            value = 100
        elif snap["percent"] is None:
            value = 0
        else:
            value = snap["percent"]
        self.download_progress.configure(value=value)
        self.download_progress_text.set(snap["label"])

    def _publish_download(self, done, total, start, *, force=False, finished=False):
        snap = download_progress_snapshot(
            done, total, time.monotonic() - start, finished=finished
        )
        now = time.monotonic()
        if (
            not force
            and not finished
            and snap["percent"] == self._download_last_percent
            and (now - self._download_last_post) < 0.05
        ):
            return
        self._download_last_post = now
        self._download_last_percent = snap["percent"]
        self._on_ui(lambda s=snap: self._apply_download_progress(s))

    def _start_model_download(self):
        destination = self.model_dir.get().strip()
        if not destination:
            messagebox.showwarning("No Folder", "Choose a folder for the model files.")
            return
        lingbot = self.lingbot_dir.get().strip()
        self.download_btn.configure(state=tk.DISABLED)
        self.download_progress.stop()
        self.download_progress.configure(mode="determinate", maximum=100, value=0)
        self.download_progress_text.set("Starting…")
        self._download_last_post = 0.0
        self._download_last_percent = None
        self._download_thread = threading.Thread(
            target=self._download_model,
            args=(destination, lingbot),
            daemon=True,
        )
        self._download_thread.start()

    def _download_model(self, destination, lingbot):
        start = time.monotonic()

        def on_progress(done, total):
            self._publish_download(done, total, start)

        try:
            result = model_download.perform_model_download(
                destination,
                lingbot,
                on_progress,
                executable=sys.executable,
            )
            weight_size = Path(result["weights"]).stat().st_size
            config_size = Path(result["config"]).stat().st_size
            total_size = weight_size + config_size
            self._publish_download(
                total_size, total_size, start, force=True, finished=True
            )
        except Exception as exc:
            self._on_ui(lambda msg=friendly_download_error(exc): self._model_download_failed(msg))
            return
        self._on_ui(lambda r=result: self._model_download_succeeded(r))

    def _model_download_succeeded(self, result):
        weights = Path(result["weights"]).resolve()
        config = Path(result["config"]).resolve()
        self.checkpoint.set(str(weights))
        self.config_path.set(str(config))
        self.download_btn.configure(state=tk.NORMAL)
        if result.get("skipped"):
            message = (
                f"Model files are already downloaded and the SHA-256 matches.\n{weights.parent}"
            )
            self._log(message.replace("\n", " "))
        else:
            message = (
                "Model downloaded and verified.\n"
                f"Checkpoint: {weights}\nConfig: {config}"
            )
            self._log(
                f"Model downloaded and verified. Checkpoint: {weights} Config: {config}"
            )
        messagebox.showinfo("Model download", message)

    def _model_download_failed(self, message):
        try:
            self.download_progress.stop()
            self.download_progress.configure(mode="determinate")
        except tk.TclError:
            return
        self.download_progress_text.set(f"Failed — {message}")
        self.download_btn.configure(state=tk.NORMAL)
        self._log(f"ERROR: {message}")
        messagebox.showerror("Model download failed", message)

    def _run_inference(self):
        self._launch_lingbot("infer.py")

    def _run_demo(self):
        self._launch_lingbot("demo.py")

    def _launch_lingbot(self, script):
        lingbot = self.lingbot_dir.get().strip()
        ckpt = self.checkpoint.get().strip()
        cfg = self.config_path.get().strip()
        images = self.output_dir.get().strip()
        recon_parent = self.reconstruction_output_dir.get().strip()

        if not all([lingbot, ckpt, cfg, images, recon_parent]):
            messagebox.showwarning(
                "Missing Paths",
                "Set the LingBot-Map-v2 directory, checkpoint, config, frame folder, "
                "and reconstruction output folder.",
            )
            return

        lingbot_path = Path(lingbot).expanduser()
        script_path = lingbot_path / script
        if not script_path.exists():
            messagebox.showerror("Script Missing", f"{script} not found in {lingbot_path}")
            return

        try:
            if script == "infer.py":
                run_dir = fresh_child_dir(recon_parent, "infer")
                cmd = build_lingbot_command(
                    sys.executable,
                    script_path.resolve(),
                    Path(ckpt).expanduser().resolve(),
                    Path(cfg).expanduser().resolve(),
                    Path(images).expanduser().resolve(),
                    output_dir=run_dir.resolve(),
                )
                cwd = str(lingbot_path)
                button = self.infer_btn
                kind = "Inference"
            else:
                run_dir = fresh_child_dir(recon_parent, "viewer")
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = build_lingbot_command(
                    sys.executable,
                    script_path.resolve(),
                    Path(ckpt).expanduser().resolve(),
                    Path(cfg).expanduser().resolve(),
                    Path(images).expanduser().resolve(),
                    port=8080,
                )
                cwd = str(run_dir)
                button = self.viewer_btn
                kind = "Viewer"
        except OSError as exc:
            messagebox.showerror("Output Folder", str(exc))
            self._log(f"Could not prepare the output folder: {exc}")
            return

        self._log(f"Launching: {' '.join(cmd)}")
        self._log(f"Output folder: {run_dir}")
        try:
            proc = subprocess.Popen(cmd, cwd=cwd)
        except Exception as exc:
            messagebox.showerror("Launch Failed", str(exc))
            self._log(f"Launch error: {exc}")
            return

        button.configure(state=tk.DISABLED)
        if kind == "Inference":
            self.recon_status_text.set(
                f"Inference running. Results will be saved to {run_dir}"
            )
        else:
            self.recon_status_text.set(
                "Viewer running. Screenshots, GLB meshes, and videos save to "
                f"{run_dir}"
            )
        self._run_thread = threading.Thread(
            target=self._watch_run,
            args=(proc, kind, run_dir, button),
            daemon=True,
        )
        self._run_thread.start()
        if kind == "Viewer":
            messagebox.showinfo(
                "Viewer",
                "Interactive viewer starting.\n"
                "Open http://localhost:8080 in your browser.\n\n"
                "Screenshots, GLB meshes, and videos use the paths in the viewer. "
                "Relative names such as screenshot.png, export.glb, and "
                f"output_pointcloud.mp4 are saved in:\n{run_dir}",
            )

    def _watch_run(self, proc, kind, run_dir, button):
        error = None
        code = None
        try:
            code = proc.wait()
        except Exception as exc:
            error = str(exc)
        self._on_ui(
            lambda c=code, e=error: self._on_run_finished(kind, run_dir, c, e, button)
        )

    def _on_run_finished(self, kind, run_dir, code, error, button):
        try:
            button.configure(state=tk.NORMAL)
        except tk.TclError:
            return
        if error:
            text = f"{kind} failed: {error}\nOutput folder:\n{run_dir}"
        elif code == 0 and kind == "Inference":
            text = f"Inference finished. Results saved to:\n{run_dir}"
        elif code == 0:
            text = (
                "Viewer closed. Screenshots, GLB meshes, and videos were saved to:\n"
                f"{run_dir}"
            )
        else:
            text = f"{kind} exited with code {code}.\nOutput folder:\n{run_dir}"
        flat = " ".join(text.splitlines())
        self.recon_status_text.set(flat)
        self._log(flat)
        if error or code != 0:
            messagebox.showerror(kind, text)
        else:
            messagebox.showinfo(kind, text)


def main():
    app = BladeMapperApp()
    app.mainloop()


if __name__ == "__main__":
    main()
