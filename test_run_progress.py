"""Headless checks for frame-progress math and the desktop progress bar."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_progress import (
    build_lingbot_command,
    count_sampled_frames,
    format_duration,
    frame_sample_step,
    fresh_child_dir,
    list_input_images,
    load_settings,
    output_frame_total,
    prefer_saved_dir,
    progress_snapshot,
    save_settings,
    settings_file_path,
)


def write_sample_video(directory, frames=12, fps=10.0):
    import cv2
    import numpy as np

    size = (32, 24)
    errors = []
    for suffix, codec in ((".avi", "MJPG"), (".mp4", "mp4v"), (".avi", "XVID")):
        path = Path(directory) / f"sample{suffix}"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), fps, size
        )
        if not writer.isOpened():
            errors.append(f"{codec} did not open")
            continue
        for i in range(frames):
            image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            image[:, :] = (i * 15, 40, 180)
            writer.write(image)
        writer.release()
        cap = cv2.VideoCapture(str(path))
        readable = 0
        reported = 0
        opened = cap.isOpened()
        if opened:
            reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            while True:
                ok, _frame = cap.read()
                if not ok:
                    break
                readable += 1
        cap.release()
        if opened and readable == frames and reported > 0:
            return path
        errors.append(f"{codec} readable={readable} reported={reported}")
        path.unlink(missing_ok=True)
    raise AssertionError("Could not write a sample video: " + "; ".join(errors))


class CreditTests(unittest.TestCase):
    def test_readme_streamlit_and_branding_keep_the_license_notice(self):
        root = Path(__file__).resolve().parent
        readme = (root / "README.md").read_text(encoding="utf-8")
        streamlit = (root / "app.py").read_text(encoding="utf-8")
        notice = (root / "branding.py").read_text(encoding="utf-8")
        self.assertTrue(readme.startswith("# Zeitview Internal 3D\n"))
        self.assertIn("Model license: CC BY-NC 4.0 (non-commercial).", readme)
        self.assertIn("Copyright 2026 The Robbyant Team Authors.", readme)
        self.assertIn("https://github.com/Robbyant/lingbot-map-v2", readme)
        self.assertIn("https://creativecommons.org/licenses/by-nc/4.0/", readme)
        self.assertIn("non-commercial", readme.lower())
        self.assertIn("as-is, without warranties", readme)
        self.assertIn("Model is CC BY-NC 4.0 (non-commercial).", streamlit)
        self.assertIn("Zeitview Internal 3D", notice)
        self.assertIn(
            "Reconstruction powered by LingBot-Map-v2 (CC BY-NC 4.0)", notice
        )
        self.assertIn("Model license: CC BY-NC 4.0 (non-commercial).", notice)


class OutputFolderTests(unittest.TestCase):
    def test_settings_roundtrip_and_platform_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            save_settings({"frames_output_dir": "C:/frames"}, path)
            self.assertEqual(load_settings(path)["frames_output_dir"], "C:/frames")
            path.write_text("{", encoding="utf-8")
            self.assertEqual(load_settings(path), {})
        self.assertEqual(prefer_saved_dir("  D:/out  ", "/default"), "D:/out")
        self.assertEqual(prefer_saved_dir("  ", "/default"), "/default")
        self.assertEqual(prefer_saved_dir(None, "/default"), "/default")
        windows = settings_file_path(
            "nt",
            {"APPDATA": "C:/Users/me/AppData/Roaming"},
            home="C:/Users/me",
        )
        self.assertEqual(
            windows,
            Path("C:/Users/me/AppData/Roaming/ZeitviewInternal3D/settings.json"),
        )
        posix = settings_file_path("posix", {}, home=Path("/tmp/home"))
        self.assertEqual(
            posix, Path("/tmp/home/.config/ZeitviewInternal3D/settings.json")
        )
        custom = settings_file_path(
            "posix", {"XDG_CONFIG_HOME": "/tmp/xdg"}, home=Path("/tmp/home")
        )
        self.assertEqual(
            custom, Path("/tmp/xdg/ZeitviewInternal3D/settings.json")
        )

    def test_fresh_child_and_infer_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "reconstruction"
            first = fresh_child_dir(parent, "infer")
            self.assertTrue(parent.is_dir())
            self.assertFalse(first.exists())
            self.assertEqual(first.parent, parent)
            first.mkdir()
            second = fresh_child_dir(parent, "infer")
            self.assertNotEqual(first, second)
            self.assertFalse(second.exists())
        command = build_lingbot_command(
            "python",
            "infer.py",
            "model.pt",
            "config.json",
            "frames",
            output_dir="reconstruction/infer_1",
        )
        self.assertEqual(
            command,
            [
                "python",
                "infer.py",
                "--checkpoint",
                "model.pt",
                "--config",
                "config.json",
                "--images",
                "frames",
                "--output",
                "reconstruction/infer_1",
            ],
        )
        viewer = build_lingbot_command(
            "python",
            "demo.py",
            "model.pt",
            "config.json",
            "frames",
            port=8080,
        )
        self.assertNotIn("--output", viewer)
        self.assertEqual(viewer[-2:], ["--port", "8080"])

    def test_new_window_loads_saved_output_folders(self):
        if not os.environ.get("DISPLAY"):
            self.skipTest("DISPLAY is not set")
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config"
            frames = str(Path(tmp) / "saved_frames")
            recon = str(Path(tmp) / "saved_recon")
            save_settings(
                {
                    "frames_output_dir": frames,
                    "reconstruction_output_dir": recon,
                },
                config / "ZeitviewInternal3D" / "settings.json",
            )
            env = os.environ.copy()
            env["XDG_CONFIG_HOME"] = str(config)
            env["APPDATA"] = str(config)
            code = (
                "from blade_mapper_gui import BladeMapperApp\n"
                "app = BladeMapperApp()\n"
                "app.withdraw()\n"
                "print(app.output_dir.get())\n"
                "print(app.reconstruction_output_dir.get())\n"
                "app.destroy()\n"
            )
            result = __import__("subprocess").run(
                [sys.executable, "-c", code],
                cwd=str(Path(__file__).resolve().parent),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                result.returncode,
                0,
                result.stderr,
            )
            lines = [line for line in result.stdout.splitlines() if line.strip()]
            self.assertEqual(lines[-2:], [frames, recon])


class DurationTests(unittest.TestCase):
    def test_format_duration(self):
        self.assertEqual(format_duration(0), "0s")
        self.assertEqual(format_duration(59), "59s")
        self.assertEqual(format_duration(60), "1m 00s")
        self.assertEqual(format_duration(75), "1m 15s")
        self.assertEqual(format_duration(3600), "1h 00m 00s")
        self.assertEqual(format_duration(3661), "1h 01m 01s")
        self.assertEqual(format_duration(None), "")


class SamplingTests(unittest.TestCase):
    def test_step_matches_extractor_formula(self):
        self.assertEqual(frame_sample_step(30, 1), 30)
        self.assertEqual(frame_sample_step(0, 1), 30)
        self.assertEqual(frame_sample_step(None, 1), 30)
        self.assertEqual(frame_sample_step(29.97, 0.5), 15)
        self.assertEqual(frame_sample_step(10, 0), 1)

    def test_sampled_count_and_cap(self):
        self.assertEqual(count_sampled_frames(300, 30, 1.0, None), 10)
        self.assertEqual(count_sampled_frames(90, 30, 1.0, None), 3)
        self.assertEqual(count_sampled_frames(12, 10, 1.0, None), 2)
        self.assertEqual(count_sampled_frames(12, 10, 1.0, 1), 1)
        self.assertEqual(count_sampled_frames(12, 10, 1.0, 0), 2)
        self.assertIsNone(count_sampled_frames(0, 30, 1.0, None))
        self.assertIsNone(count_sampled_frames(None, 30, 1.0, None))
        self.assertIsNone(count_sampled_frames(-5, 30, 1.0, None))
        self.assertIsNone(count_sampled_frames("nope", 30, 1.0, None))

    def test_output_total_counts_each_view(self):
        self.assertEqual(output_frame_total(2, 4), 8)
        self.assertEqual(output_frame_total(0, 4), 0)
        self.assertIsNone(output_frame_total(None, 4))
        self.assertEqual(output_frame_total(3, 0), 3)

    def test_list_input_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b.JPG").write_bytes(b"x")
            (root / "a.png").write_bytes(b"x")
            (root / "note.txt").write_bytes(b"x")
            (root / "c.jpeg").write_bytes(b"x")
            names = [path.name for path in list_input_images(root)]
            self.assertEqual(names, ["a.png", "b.JPG", "c.jpeg"])
        with self.assertRaises(FileNotFoundError):
            list_input_images(Path(tempfile.gettempdir()) / "missing-blade-images")


class ProgressSnapshotTests(unittest.TestCase):
    def test_percent_eta_and_frame_fraction(self):
        snap = progress_snapshot(4, 10, 8)
        self.assertEqual(snap["percent"], 40)
        self.assertAlmostEqual(snap["eta_sec"], 12.0)
        self.assertTrue(snap["determinate"])
        self.assertEqual(
            snap["label"],
            "40%  ·  4 / 10 frames  ·  12s remaining",
        )

    def test_zero_done_estimates_time(self):
        snap = progress_snapshot(0, 10, 0)
        self.assertEqual(snap["percent"], 0)
        self.assertIsNone(snap["eta_sec"])
        self.assertIn("0 / 10", snap["label"])
        self.assertIn("estimating time", snap["label"])

    def test_floor_percent_until_complete(self):
        early = progress_snapshot(1, 200, 1)
        self.assertEqual(early["percent"], 0)
        self.assertIn("1 / 200", early["label"])
        late = progress_snapshot(199, 200, 10)
        self.assertEqual(late["percent"], 99)
        done = progress_snapshot(200, 200, 10)
        self.assertEqual(done["percent"], 100)
        self.assertEqual(done["eta_sec"], 0.0)

    def test_unknown_total_counts_frames_then_finishes_at_100(self):
        running = progress_snapshot(4, None, 8)
        self.assertIsNone(running["percent"])
        self.assertFalse(running["determinate"])
        self.assertEqual(
            running["label"],
            "4 frames  ·  total unknown  ·  elapsed 8s",
        )
        finished = progress_snapshot(4, None, 5, finished=True)
        self.assertEqual(finished["percent"], 100)
        self.assertTrue(finished["label"].startswith("100%"))
        self.assertIn("4 / 4", finished["label"])
        self.assertIn("done", finished["label"])

    def test_finished_keeps_saved_over_expected(self):
        snap = progress_snapshot(8, 10, 3, finished=True)
        self.assertEqual(snap["percent"], 100)
        self.assertEqual(
            snap["label"],
            "100%  ·  8 / 10 frames  ·  done in 3s",
        )

    def test_empty_known_total(self):
        snap = progress_snapshot(0, 0, 0)
        self.assertEqual(snap["percent"], 0)
        self.assertIn("0 / 0", snap["label"])


class GeneratedVideoTests(unittest.TestCase):
    def test_metadata_estimate_matches_extraction_and_view_progress(self):
        from preprocess_insta360 import extract_frames_from_video, probe_video_metadata

        with tempfile.TemporaryDirectory() as tmp:
            path = write_sample_video(tmp)
            meta = probe_video_metadata(str(path))
            self.assertGreater(meta["frame_count"], 0)
            interval = 1.0
            estimate = count_sampled_frames(
                meta["frame_count"], meta["fps"], interval, None
            )
            frames = list(extract_frames_from_video(str(path), interval_sec=interval))
            self.assertEqual(estimate, len(frames))
            self.assertGreater(len(frames), 0)

            capped = count_sampled_frames(
                meta["frame_count"], meta["fps"], interval, 1
            )
            self.assertEqual(capped, 1)
            one = list(
                extract_frames_from_video(
                    str(path), interval_sec=interval, max_frames=1
                )
            )
            self.assertEqual(len(one), 1)

            views = 4
            total = output_frame_total(estimate, views)
            self.assertEqual(total, len(frames) * views)
            done = 0
            snaps = []
            for _source in frames:
                for _view in range(views):
                    done += 1
                    snaps.append(progress_snapshot(done, total, elapsed_sec=done * 0.5))
            self.assertEqual(snaps[0]["done"], 1)
            self.assertLess(snaps[0]["percent"], 100)
            self.assertIn("remaining", snaps[0]["label"])
            self.assertIn(f"1 / {total}", snaps[0]["label"])
            self.assertEqual(snaps[-1]["percent"], 100)
            self.assertIn(f"{total} / {total}", snaps[-1]["label"])
            finished = progress_snapshot(
                done, total, elapsed_sec=done * 0.5, finished=True
            )
            self.assertEqual(finished["percent"], 100)
            self.assertTrue(finished["label"].startswith("100%"))
            self.assertIn("done", finished["label"])


class GuiProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("DISPLAY"):
            raise unittest.SkipTest("DISPLAY is not set")
        try:
            import tkinter  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("tkinter is not installed")
        import blade_mapper_gui as gui

        cls.gui = gui
        cls.messages = []
        cls._orig_info = gui.messagebox.showinfo
        cls._orig_error = gui.messagebox.showerror
        cls._orig_warn = gui.messagebox.showwarning
        gui.messagebox.showinfo = lambda title, msg: cls.messages.append(
            ("info", title, msg)
        )
        gui.messagebox.showerror = lambda title, msg: cls.messages.append(
            ("error", title, msg)
        )
        gui.messagebox.showwarning = lambda title, msg: cls.messages.append(
            ("warning", title, msg)
        )
        cls._orig_py360 = gui.HAS_PY360
        cls._orig_equirect = gui.equirect_to_perspectives
        cls._config = tempfile.TemporaryDirectory()
        cls._prev_env = {
            "XDG_CONFIG_HOME": os.environ.get("XDG_CONFIG_HOME"),
            "APPDATA": os.environ.get("APPDATA"),
        }
        os.environ["XDG_CONFIG_HOME"] = cls._config.name
        os.environ["APPDATA"] = cls._config.name
        cls.app = gui.BladeMapperApp()
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        gui = getattr(cls, "gui", None)
        app = getattr(cls, "app", None)
        if app is not None:
            for thread_name in ("_worker", "_run_thread", "_download_thread"):
                worker = getattr(app, thread_name, None)
                if worker is not None:
                    worker.join(timeout=5)
            try:
                app.destroy()
            except Exception:
                pass
        prev = getattr(cls, "_prev_env", None)
        if prev:
            for key, value in prev.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        config = getattr(cls, "_config", None)
        if config is not None:
            config.cleanup()
        if gui is None:
            return
        gui.messagebox.showinfo = cls._orig_info
        gui.messagebox.showerror = cls._orig_error
        gui.messagebox.showwarning = cls._orig_warn
        gui.HAS_PY360 = cls._orig_py360
        gui.equirect_to_perspectives = cls._orig_equirect

    def _app(self):
        for thread_name in ("_worker", "_download_thread"):
            worker = getattr(self.app, thread_name, None)
            if worker is not None:
                worker.join(timeout=5)
        self.messages.clear()
        self.app.progress_text.set("Idle")
        self.app.progress.configure(value=0)
        self.app.process_btn.configure(state="normal")
        if hasattr(self.app, "download_btn"):
            self.app.download_btn.configure(state="normal")
            self.app.download_progress_text.set("Idle")
            self.app.download_progress.configure(value=0)
        return self.app

    def _pump_until(self, app, predicate, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            app.update()
            if predicate():
                return
            time.sleep(0.02)
        log = app.log.get("1.0", "end")
        self.fail(f"timeout progress={app.progress_text.get()!r}\n{log}")

    def _button_enabled(self, app):
        return "disabled" not in str(app.process_btn.cget("state"))

    def test_window_title_header_and_footer_credit(self):
        from branding import APP_NAME, CREDIT_LINE, CREDIT_NOTICE

        self.assertEqual(self.app.title(), APP_NAME)
        self.assertEqual(self.app.header_label.cget("text"), APP_NAME)
        self.assertEqual(self.app.credit_label.cget("text"), CREDIT_LINE)
        self.assertIn("Reconstruction powered by LingBot-Map-v2 (CC BY-NC 4.0)", CREDIT_LINE)
        self.assertIn("Copyright 2026 The Robbyant Team Authors.", CREDIT_LINE)
        self.assertIn("Non-commercial", CREDIT_LINE)
        self.assertIn("https://github.com/Robbyant/lingbot-map-v2", CREDIT_LINE)
        self.assertIn("without warranties", CREDIT_LINE)
        self.assertIn("Model license: CC BY-NC 4.0 (non-commercial).", CREDIT_NOTICE)

    def test_default_output_folders_are_remembered(self):
        from run_progress import default_frames_dir, default_reconstruction_dir

        self.assertEqual(
            default_frames_dir(), Path.home() / "ZeitviewInternal3D" / "frames"
        )
        self.assertEqual(
            default_reconstruction_dir(),
            Path.home() / "ZeitviewInternal3D" / "reconstruction",
        )
        with tempfile.TemporaryDirectory() as tmp:
            frames = str(Path(tmp) / "my_frames")
            recon = str(Path(tmp) / "my_recon")
            self.app.output_dir.set(frames)
            self.app.reconstruction_output_dir.set(recon)
            saved = load_settings()
            self.assertEqual(saved.get("frames_output_dir"), frames)
            self.assertEqual(saved.get("reconstruction_output_dir"), recon)

    def test_reconstruction_writes_into_the_chosen_folder_and_reports_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lingbot = root / "lingbot"
            lingbot.mkdir()
            (lingbot / "infer.py").write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "args = sys.argv\n"
                "out = Path(args[args.index('--output') + 1])\n"
                "out.mkdir(parents=True)\n"
                "(out / 'manifest.json').write_text('ok', encoding='utf-8')\n"
                "(out / 'frame.npz').write_bytes(b'npz')\n",
                encoding="utf-8",
            )
            (lingbot / "demo.py").write_text(
                "from pathlib import Path\n"
                "Path('screenshot.png').write_bytes(b'png')\n"
                "Path('export.glb').write_text('mesh', encoding='utf-8')\n"
                "Path('output_pointcloud.mp4').write_bytes(b'mp4')\n",
                encoding="utf-8",
            )
            (root / "model.pt").write_text("weights", encoding="utf-8")
            (root / "config.json").write_text("{}", encoding="utf-8")
            frames = root / "frames"
            frames.mkdir()
            recon = root / "recon"
            app = self._app()
            app.lingbot_dir.set(str(lingbot))
            app.checkpoint.set(str(root / "model.pt"))
            app.config_path.set(str(root / "config.json"))
            app.output_dir.set(str(frames))
            app.reconstruction_output_dir.set(str(recon))
            self.messages.clear()
            app._run_inference()
            self._pump_until(
                app,
                lambda: "disabled" not in str(app.infer_btn.cget("state"))
                and "Results saved to" in app.recon_status_text.get(),
            )
            manifests = list(recon.glob("infer_*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            run_dir = manifests[0].parent
            self.assertTrue((run_dir / "frame.npz").is_file())
            self.assertIn(str(run_dir), app.recon_status_text.get())
            info = " ".join(msg for kind, _title, msg in self.messages if kind == "info")
            self.assertIn(str(run_dir), info)
            self.assertFalse(run_dir == recon)

            self.messages.clear()
            app._run_demo()
            self._pump_until(
                app,
                lambda: "disabled" not in str(app.viewer_btn.cget("state"))
                and "were saved to" in app.recon_status_text.get(),
            )
            exports = list(recon.glob("viewer_*/export.glb"))
            self.assertEqual(len(exports), 1)
            viewer_dir = exports[0].parent
            self.assertTrue((viewer_dir / "screenshot.png").is_file())
            self.assertTrue((viewer_dir / "output_pointcloud.mp4").is_file())
            self.assertIn(str(viewer_dir), app.recon_status_text.get())
            shown = " ".join(msg for _kind, _title, msg in self.messages)
            self.assertIn(str(viewer_dir), shown)
            self.assertIn("http://localhost:8080", shown)

    def test_bar_starts_determinate_and_unknown_total_stays_at_zero_until_done(self):
        app = self._app()
        self.assertEqual(str(app.progress.cget("mode")), "determinate")
        self.assertEqual(float(app.progress.cget("value")), 0.0)
        self.assertEqual(app.progress_text.get(), "Idle")
        app._apply_progress(progress_snapshot(3, None, 4))
        self.assertEqual(float(app.progress.cget("value")), 0.0)
        self.assertIn("total unknown", app.progress_text.get())
        self.assertIn("3 frames", app.progress_text.get())
        app._apply_progress(progress_snapshot(3, None, 4, finished=True))
        self.assertEqual(float(app.progress.cget("value")), 100.0)
        self.assertTrue(app.progress_text.get().startswith("100%"))
        self.assertIn("done", app.progress_text.get())

    def test_video_and_multiview_folder_update_live_and_finish_at_100(self):
        import cv2
        import numpy as np

        def fake_views(frame, views=4, fov=90.0, out_size=(288, 512)):
            rgb = frame[:, :, ::-1]
            return [rgb.copy() for _ in range(views)]

        self.gui.HAS_PY360 = True
        self.gui.equirect_to_perspectives = fake_views

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = write_sample_video(root)
            from preprocess_insta360 import probe_video_metadata

            meta = probe_video_metadata(str(video))
            expected_sources = count_sampled_frames(
                meta["frame_count"], meta["fps"], 1.0, None
            )
            out = root / "video_out"
            app = self._app()
            app.video_path.set(str(video))
            app.images_dir.set("")
            app.output_dir.set(str(out))
            app.equirect.set(True)
            app.interval.set(1.0)
            app.views.set(4)
            app.max_frames.set(0)
            app._start_process()
            self._pump_until(
                app,
                lambda: self._button_enabled(app) and "100%" in app.progress_text.get(),
            )
            saved = sorted(out.glob("frame_*.png"))
            self.assertEqual(len(saved), expected_sources * 4)
            self.assertEqual(float(app.progress.cget("value")), 100.0)
            self.assertTrue(app.progress_text.get().startswith("100%"))
            self.assertIn(f"{len(saved)} / {len(saved)}", app.progress_text.get())
            self.assertIn("done", app.progress_text.get())
            self.assertTrue(any(str(out) in msg for _k, _t, msg in self.messages))

            folder = root / "images"
            folder.mkdir()
            for name, color in (("one.png", 20), ("two.png", 80)):
                image = np.full((8, 8, 3), color, dtype=np.uint8)
                cv2.imwrite(str(folder / name), image)
            (folder / "bad.png").write_bytes(b"not an image")
            (folder / "notes.txt").write_text("ignore", encoding="utf-8")
            folder_out = root / "folder_out"
            self.messages.clear()
            app.video_path.set("")
            app.images_dir.set(str(folder))
            app.output_dir.set(str(folder_out))
            app.views.set(3)
            app.equirect.set(True)
            app._start_process()
            self._pump_until(
                app,
                lambda: self._button_enabled(app) and app.progress_text.get().startswith("100%"),
            )
            folder_saved = sorted(folder_out.glob("frame_*.png"))
            self.assertEqual(len(folder_saved), 6)
            self.assertIn("6 / 9", app.progress_text.get())
            self.assertTrue(app.progress_text.get().startswith("100%"))
            info = " ".join(msg for kind, _t, msg in self.messages if kind == "info")
            self.assertIn(str(folder_out), info)
            self.assertIn("unreadable", info.lower())

    def test_missing_video_resets_the_running_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app()
            app.video_path.set(str(Path(tmp) / "missing.mp4"))
            app.images_dir.set("")
            app.output_dir.set(str(Path(tmp) / "out"))
            app._start_process()
            self._pump_until(app, lambda: self._button_enabled(app))
            self.assertTrue(app.progress_text.get().startswith("Failed"))
            self.assertTrue(any(kind == "error" for kind, _t, _m in self.messages))

    def test_model_folder_follows_lingbot_until_the_user_chooses_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = self._app()
            app._model_dir_is_auto = True
            app.lingbot_dir.set(str(root / "LingBot"))
            self.assertEqual(
                Path(app.model_dir.get()),
                root / "LingBot" / "checkpoints" / "base-streaming",
            )
            custom = root / "custom-models"
            app.model_dir.set(str(custom))
            app.lingbot_dir.set(str(root / "Other"))
            self.assertEqual(Path(app.model_dir.get()), custom)

    def test_download_skips_valid_files_and_fills_checkpoint_fields(self):
        import hashlib
        import json

        import model_download

        payload = b"already-downloaded"
        digest = hashlib.sha256(payload).hexdigest()
        previous = model_download.PUBLISHED_WEIGHTS_SHA256
        model_download.PUBLISHED_WEIGHTS_SHA256 = digest
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "base-streaming"
                dest.mkdir()
                config = dest / "config.json"
                weights = dest / "model_weights.pt"
                config.write_text(json.dumps({"sha256": digest}), encoding="utf-8")
                weights.write_bytes(payload)
                app = self._app()
                app.model_dir.set(str(dest))
                app.checkpoint.set("")
                app.config_path.set("")
                self.messages.clear()
                app._start_model_download()
                self._pump_until(
                    app,
                    lambda: "disabled" not in str(app.download_btn.cget("state"))
                    and app.checkpoint.get() == str(weights.resolve()),
                )
                self.assertEqual(app.config_path.get(), str(config.resolve()))
                self.assertTrue(app.download_progress_text.get().startswith("100%"))
                self.assertIn("MB", app.download_progress_text.get())
                info = " ".join(msg for kind, _t, msg in self.messages if kind == "info")
                self.assertIn("SHA-256", info)
                self.assertIn(str(dest), info)
        finally:
            model_download.PUBLISHED_WEIGHTS_SHA256 = previous

    def test_download_failure_keeps_the_gui_usable(self):
        import model_download

        def fail_download(*_args, **_kwargs):
            raise model_download.ModelDownloadError(
                "Could not reach Hugging Face. Check the network connection and try again."
            )

        previous = model_download.perform_model_download
        model_download.perform_model_download = fail_download
        try:
            with tempfile.TemporaryDirectory() as tmp:
                app = self._app()
                app.model_dir.set(str(Path(tmp) / "models"))
                app.checkpoint.set("keep-this.pt")
                self.messages.clear()
                app._start_model_download()
                self._pump_until(
                    app,
                    lambda: "disabled" not in str(app.download_btn.cget("state"))
                    and app.download_progress_text.get().startswith("Failed"),
                )
                self.assertEqual(app.checkpoint.get(), "keep-this.pt")
                self.assertIn("Hugging Face", app.download_progress_text.get())
                self.assertTrue(any(kind == "error" for kind, _t, _m in self.messages))
        finally:
            model_download.perform_model_download = previous


if __name__ == "__main__":
    unittest.main()
