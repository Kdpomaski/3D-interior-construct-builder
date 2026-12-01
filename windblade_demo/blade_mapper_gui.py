#!/usr/bin/env python3
"""
LingBot-Map-v2 Wind Blade Mapper — Desktop GUI Application

Native Tkinter application for:
1. Loading Insta360 (or any) video / image folder
2. Extracting frames and optionally converting 360° equirectangular to perspective views
3. Preparing an ordered RGB sequence
4. Launching LingBot-Map-v2 inference or the interactive viewer (when the model is installed)

No command-line required for normal use. Double-click or run:
    python blade_mapper_gui.py
"""

import os
import sys
import threading
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

# Try to import preprocessor
try:
    from preprocess_insta360 import (
        extract_frames_from_video,
        equirect_to_perspectives,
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
        self.title("LingBot Wind Blade Mapper")
        self.geometry("900x700")
        self.minsize(800, 600)

        # State
        self.video_path = tk.StringVar()
        self.images_dir = tk.StringVar()
        self.output_dir = tk.StringVar(value=str(Path.home() / "blade_frames"))
        self.checkpoint = tk.StringVar()
        self.config_path = tk.StringVar()
        self.lingbot_dir = tk.StringVar()

        self.equirect = tk.BooleanVar(value=True)
        self.interval = tk.DoubleVar(value=1.0)
        self.views = tk.IntVar(value=4)
        self.fov = tk.DoubleVar(value=90.0)
        self.max_frames = tk.IntVar(value=200)

        self._build_ui()
        self._log("Ready. Select a video or image folder to begin.")

        if not PREPROCESS_OK:
            self._log(f"WARNING: Preprocessor imports failed: {PREPROCESS_ERROR}")
            self._log("Install dependencies: pip install opencv-python-headless pillow py360convert")

    def _build_ui(self):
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
        out = ttk.LabelFrame(parent, text="Output Folder (RGB frames for LingBot)")
        out.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(out, textvariable=self.output_dir, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(out, text="Browse…", command=self._browse_output).pack(side=tk.LEFT, padx=5)

        # Process button
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        self.process_btn = ttk.Button(btn_frame, text="Process Frames", command=self._start_process)
        self.process_btn.pack(side=tk.LEFT, padx=5)
        self.progress = ttk.Progressbar(btn_frame, mode="indeterminate")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

    def _build_launch_tab(self, parent):
        ttk.Label(parent, text="Paths to LingBot-Map-v2 installation (required for reconstruction):").pack(anchor=tk.W, padx=10, pady=5)

        f = ttk.LabelFrame(parent, text="LingBot-Map-v2 directory")
        f.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f, textvariable=self.lingbot_dir, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f, text="Browse…", command=self._browse_lingbot).pack(side=tk.LEFT, padx=5)

        f2 = ttk.LabelFrame(parent, text="Model checkpoint (.pt)")
        f2.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f2, textvariable=self.checkpoint, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f2, text="Browse…", command=self._browse_checkpoint).pack(side=tk.LEFT, padx=5)

        f3 = ttk.LabelFrame(parent, text="Config (.json)")
        f3.pack(fill=tk.X, padx=10, pady=5)
        ttk.Entry(f3, textvariable=self.config_path, width=70).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(f3, text="Browse…", command=self._browse_config).pack(side=tk.LEFT, padx=5)

        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=10, pady=15)
        ttk.Button(btn_frame, text="Run Inference (infer.py)", command=self._run_inference).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Launch Interactive Viewer (demo.py)", command=self._run_demo).pack(side=tk.LEFT, padx=5)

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

    def _log(self, msg):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)
        self.update_idletasks()

    def _start_process(self):
        if not PREPROCESS_OK:
            messagebox.showerror("Missing Dependencies", "Preprocessor not available. Check log.")
            return
        if not self.video_path.get() and not self.images_dir.get():
            messagebox.showwarning("No Input", "Select a video or image folder.")
            return
        out = self.output_dir.get()
        if not out:
            messagebox.showwarning("No Output", "Choose an output folder.")
            return

        self.process_btn.configure(state=tk.DISABLED)
        self.progress.start(10)
        threading.Thread(target=self._do_process, daemon=True).start()

    def _do_process(self):
        try:
            out_dir = Path(self.output_dir.get())
            out_dir.mkdir(parents=True, exist_ok=True)
            self._log(f"Processing to {out_dir} …")

            count = 0
            if self.video_path.get():
                for raw_idx, ts, frame in extract_frames_from_video(
                    self.video_path.get(),
                    interval_sec=self.interval.get(),
                    max_frames=self.max_frames.get() or None,
                ):
                    if self.equirect.get() and HAS_PY360:
                        views = equirect_to_perspectives(
                            frame,
                            views=self.views.get(),
                            fov=self.fov.get(),
                            out_size=(288, 512),
                        )
                        for v_i, pers in enumerate(views):
                            Image.fromarray(pers).save(out_dir / f"frame_{count:06d}.png")
                            count += 1
                    else:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        Image.fromarray(rgb).save(out_dir / f"frame_{count:06d}.png")
                        count += 1
            else:
                # Image folder path – simple copy/convert
                src = Path(self.images_dir.get())
                exts = {".jpg", ".jpeg", ".png", ".bmp"}
                images = sorted([p for p in src.iterdir() if p.suffix.lower() in exts])
                for img_path in images:
                    bgr = cv2.imread(str(img_path))
                    if bgr is None:
                        continue
                    if self.equirect.get() and HAS_PY360:
                        views = equirect_to_perspectives(
                            bgr,
                            views=self.views.get(),
                            fov=self.fov.get(),
                            out_size=(288, 512),
                        )
                        for v_i, pers in enumerate(views):
                            Image.fromarray(pers).save(out_dir / f"frame_{count:06d}.png")
                            count += 1
                    else:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        Image.fromarray(rgb).save(out_dir / f"frame_{count:06d}.png")
                        count += 1

            self._log(f"Done. Saved {count} RGB frames to {out_dir}")
            messagebox.showinfo("Success", f"Processed {count} frames.\nOutput: {out_dir}")
        except Exception as e:
            self._log(f"ERROR: {e}")
            messagebox.showerror("Processing Failed", str(e))
        finally:
            self.progress.stop()
            self.process_btn.configure(state=tk.NORMAL)

    def _run_inference(self):
        self._launch_lingbot("infer.py")

    def _run_demo(self):
        self._launch_lingbot("demo.py")

    def _launch_lingbot(self, script):
        lingbot = self.lingbot_dir.get()
        ckpt = self.checkpoint.get()
        cfg = self.config_path.get()
        images = self.output_dir.get()

        if not all([lingbot, ckpt, cfg, images]):
            messagebox.showwarning("Missing Paths", "Set LingBot directory, checkpoint, config, and output frames folder.")
            return

        script_path = Path(lingbot) / script
        if not script_path.exists():
            messagebox.showerror("Script Missing", f"{script} not found in {lingbot}")
            return

        cmd = [
            sys.executable, str(script_path),
            "--checkpoint", ckpt,
            "--config", cfg,
            "--images", images,
        ]
        if script == "demo.py":
            cmd.extend(["--port", "8080"])

        self._log(f"Launching: {' '.join(cmd)}")
        try:
            # Run in a new process; do not block the GUI
            subprocess.Popen(cmd, cwd=lingbot)
            if script == "demo.py":
                messagebox.showinfo("Viewer", "Interactive viewer starting.\nOpen http://localhost:8080 in your browser.")
            else:
                messagebox.showinfo("Inference", "Inference started. Check the terminal/console for progress.")
        except Exception as e:
            messagebox.showerror("Launch Failed", str(e))
            self._log(f"Launch error: {e}")


def main():
    app = BladeMapperApp()
    app.mainloop()


if __name__ == "__main__":
    main()
