"""Headless checks for frame-progress math and the desktop progress bar."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_progress import (
    count_sampled_frames,
    format_duration,
    frame_sample_step,
    list_input_images,
    output_frame_total,
    progress_snapshot,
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
        cls.app = gui.BladeMapperApp()
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        gui = getattr(cls, "gui", None)
        app = getattr(cls, "app", None)
        if app is not None:
            worker = getattr(app, "_worker", None)
            if worker is not None:
                worker.join(timeout=5)
            try:
                app.destroy()
            except Exception:
                pass
        if gui is None:
            return
        gui.messagebox.showinfo = cls._orig_info
        gui.messagebox.showerror = cls._orig_error
        gui.messagebox.showwarning = cls._orig_warn
        gui.HAS_PY360 = cls._orig_py360
        gui.equirect_to_perspectives = cls._orig_equirect

    def _app(self):
        worker = getattr(self.app, "_worker", None)
        if worker is not None:
            worker.join(timeout=5)
        self.messages.clear()
        self.app.progress_text.set("Idle")
        self.app.progress.configure(value=0)
        self.app.process_btn.configure(state="normal")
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


if __name__ == "__main__":
    unittest.main()
