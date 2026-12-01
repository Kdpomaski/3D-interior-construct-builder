"""Non-network tests for the LingBot base-model download."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_download import (
    HF_REPO_ID,
    MODEL_FILES,
    PUBLISHED_WEIGHTS_SHA256,
    ModelDownloadError,
    build_download_command,
    default_model_dir,
    download_progress_snapshot,
    ensure_huggingface_hub,
    find_download_script,
    friendly_download_error,
    measure_download_bytes,
    parse_tqdm_line,
    perform_model_download,
    pip_install_command,
    read_config_sha256,
    remove_model_files,
    run_download_script,
    select_download_method,
    verify_model_directory,
)


class DestinationTests(unittest.TestCase):
    def test_default_folder_uses_the_lingbot_directory(self):
        self.assertEqual(
            default_model_dir("/models/lingbot"),
            Path("/models/lingbot/checkpoints/base-streaming"),
        )
        self.assertEqual(
            default_model_dir("  "),
            Path.home() / "ZeitviewInternal3D" / "checkpoints" / "base-streaming",
        )
        self.assertEqual(
            default_model_dir(None),
            Path.home() / "ZeitviewInternal3D" / "checkpoints" / "base-streaming",
        )

    def test_script_discovery_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(find_download_script(root))
            self.assertEqual(select_download_method(root), ("direct", None))
            script = root / "download_model.py"
            script.write_text("print('download')\n", encoding="utf-8")
            self.assertEqual(find_download_script(root), script)
            method, found = select_download_method(root)
            self.assertEqual(method, "script")
            self.assertEqual(found, script)
            command = build_download_command(
                sys.executable, script, root / "checkpoints" / "base-streaming"
            )
            self.assertEqual(
                command,
                [
                    sys.executable,
                    str(script),
                    "--source",
                    "hf",
                    "--output",
                    str(root / "checkpoints" / "base-streaming"),
                ],
            )
        self.assertEqual(select_download_method(""), ("direct", None))
        self.assertEqual(
            pip_install_command(sys.executable),
            [sys.executable, "-m", "pip", "install", "huggingface_hub"],
        )


class VerificationTests(unittest.TestCase):
    def test_published_sha_is_the_upstream_checksum(self):
        self.assertEqual(
            PUBLISHED_WEIGHTS_SHA256,
            "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27",
        )
        self.assertEqual(len(PUBLISHED_WEIGHTS_SHA256), 64)
        self.assertIn("config.json", MODEL_FILES)
        self.assertIn("model_weights.pt", MODEL_FILES)
        self.assertEqual(HF_REPO_ID, "robbyant/lingbot-map-v2-base-streaming")

    def _write_pair(self, directory, payload, config_sha):
        directory.mkdir(parents=True, exist_ok=True)
        weights = directory / "model_weights.pt"
        config = directory / "config.json"
        weights.write_bytes(payload)
        config.write_text(json.dumps({"sha256": config_sha, "name": "base"}), encoding="utf-8")
        (directory / "notes.txt").write_text("keep", encoding="utf-8")
        return config, weights

    def test_accepts_matching_config_and_published_sha(self):
        payload = b"base-streaming-weights"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "base-streaming"
            self._write_pair(directory, payload, digest.upper())
            result = verify_model_directory(directory, published_sha256=digest)
            self.assertTrue(result["ok"])
            self.assertEqual(result["sha256"], digest)
            self.assertEqual(result["reason"], "ok")
            self.assertEqual(read_config_sha256(directory / "config.json"), digest)

    def test_rejects_missing_empty_and_mismatched_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "base-streaming"
            missing = verify_model_directory(directory, published_sha256="ab" * 32)
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["reason"], "missing")

            directory.mkdir()
            (directory / "config.json").write_text("{}", encoding="utf-8")
            (directory / "model_weights.pt").write_bytes(b"")
            empty = verify_model_directory(directory, published_sha256="ab" * 32)
            self.assertEqual(empty["reason"], "empty")

            payload = b"weights"
            digest = hashlib.sha256(payload).hexdigest()
            self._write_pair(directory, payload, "a" * 64)
            mismatch = verify_model_directory(directory, published_sha256=digest)
            self.assertEqual(mismatch["reason"], "config sha256 mismatch")

            self._write_pair(directory, payload, digest)
            published = verify_model_directory(directory, published_sha256="b" * 64)
            self.assertEqual(published["reason"], "published sha256 mismatch")
            self.assertIn("published SHA-256", published["message"])

            removed = remove_model_files(directory)
            self.assertEqual(len(removed), 2)
            self.assertTrue((directory / "notes.txt").is_file())
            self.assertFalse((directory / "model_weights.pt").exists())

    def test_skip_valid_files_without_touching_the_network(self):
        payload = b"cached-model"
        digest = hashlib.sha256(payload).hexdigest()
        previous = PUBLISHED_WEIGHTS_SHA256
        calls = {"sizes": 0}

        def fetch_sizes():
            calls["sizes"] += 1
            raise AssertionError("sizes should not be fetched when files are valid")

        import model_download as module

        module.PUBLISHED_WEIGHTS_SHA256 = digest
        try:
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp) / "base-streaming"
                directory.mkdir()
                (directory / "config.json").write_text(
                    json.dumps({"sha256": digest}), encoding="utf-8"
                )
                (directory / "model_weights.pt").write_bytes(payload)
                progress = []
                result = perform_model_download(
                    directory,
                    "/does/not/matter",
                    lambda done, total: progress.append((done, total)),
                    executable=sys.executable,
                    fetch_sizes=fetch_sizes,
                )
        finally:
            module.PUBLISHED_WEIGHTS_SHA256 = previous
        self.assertTrue(result["skipped"])
        self.assertTrue(result["ok"])
        self.assertEqual(progress[-1][0], progress[-1][1])
        self.assertGreater(progress[-1][0], 0)
        self.assertEqual(calls["sizes"], 0)


class ProgressParseTests(unittest.TestCase):
    def test_tqdm_line_uses_decimal_megabytes(self):
        parsed = parse_tqdm_line(
            "model_weights.pt:  45%|####    | 1.20MB/2.40MB [00:01<00:01, 1.20MB/s]"
        )
        self.assertEqual(parsed["name"], "model_weights.pt")
        self.assertEqual(parsed["percent"], 45)
        self.assertEqual(parsed["done_bytes"], 1_200_000)
        self.assertEqual(parsed["total_bytes"], 2_400_000)
        self.assertIsNone(parse_tqdm_line("looking up robbyant/lingbot-map-v2-base-streaming"))

    def test_measure_combines_finished_files_and_the_active_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "config.json").write_bytes(b"x" * 100)
            done, total = measure_download_bytes(
                directory,
                {"model_weights.pt": (5_000_000, 10_000_000)},
                {"config.json": 100, "model_weights.pt": 10_000_000},
            )
            self.assertEqual(done, 5_000_100)
            self.assertEqual(total, 10_000_100)
            unknown_done, unknown_total = measure_download_bytes(
                directory, {}, expected_sizes=None
            )
            self.assertEqual(unknown_done, 100)
            self.assertIsNone(unknown_total)

    def test_download_progress_label_matches_the_frame_style(self):
        snap = download_progress_snapshot(4_000_000, 10_000_000, 8)
        self.assertEqual(snap["percent"], 40)
        self.assertAlmostEqual(snap["eta_sec"], 12.0)
        self.assertEqual(
            snap["label"],
            "40%  ·  4.0 MB / 10.0 MB  ·  12s remaining",
        )
        unknown = download_progress_snapshot(4_000_000, None, 8)
        self.assertIsNone(unknown["percent"])
        self.assertEqual(
            unknown["label"],
            "4.0 MB downloaded  ·  size unknown  ·  elapsed 8s",
        )
        finished = download_progress_snapshot(4_000_000, None, 5, finished=True)
        self.assertEqual(finished["percent"], 100)
        self.assertTrue(finished["label"].startswith("100%"))
        self.assertIn("done", finished["label"])
        self.assertIn("4.0 MB / 4.0 MB", finished["label"])

    def test_script_output_updates_progress_without_a_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "fake_download.py"
            script.write_text(
                "import sys\n"
                "sys.stdout.buffer.write("
                "b'model_weights.pt:  50%|##| 5.0MB/10.0MB [00:01<00:01, 5.0MB/s]\\r\\n')\n"
                "sys.stdout.buffer.flush()\n",
                encoding="utf-8",
            )
            seen = []
            run_download_script(
                [sys.executable, str(script)],
                cwd=root,
                destination=root,
                on_progress=lambda done, total: seen.append((done, total)),
                expected_sizes={"config.json": 100, "model_weights.pt": 10_000_000},
            )
            self.assertTrue(seen)
            self.assertEqual(seen[-1], (5_000_000, 10_000_100))


class HubInstallTests(unittest.TestCase):
    def test_install_is_skipped_when_the_import_works(self):
        calls = []
        ok, message = ensure_huggingface_hub(
            sys.executable,
            importer=lambda: object(),
            runner=lambda command: calls.append(command),
        )
        self.assertTrue(ok)
        self.assertEqual(message, "")
        self.assertEqual(calls, [])

    def test_install_uses_this_interpreter_and_reports_pip_failure(self):
        def runner(command):
            raise ModelDownloadError("No matching distribution")

        ok, message = ensure_huggingface_hub(
            sys.executable,
            importer=lambda: None,
            runner=runner,
        )
        self.assertFalse(ok)
        self.assertIn(f"{sys.executable} -m pip install huggingface_hub", message)
        self.assertIn("No matching distribution", message)

    def test_restart_message_when_the_install_is_not_visible_yet(self):
        ok, message = ensure_huggingface_hub(
            sys.executable,
            importer=lambda: None,
            runner=lambda command: None,
        )
        self.assertFalse(ok)
        self.assertIn("Restart the app", message)

    def test_network_errors_are_short(self):
        self.assertIn(
            "Check the network",
            friendly_download_error(OSError("getaddrinfo failed")),
        )
        self.assertIn(
            "timed out",
            friendly_download_error(TimeoutError("The read operation timed out")).lower(),
        )
        self.assertIn(
            HF_REPO_ID,
            friendly_download_error(FileNotFoundError("404 Not Found")),
        )
        self.assertEqual(
            friendly_download_error(ModelDownloadError("Checkpoint SHA-256 does not match.")),
            "Checkpoint SHA-256 does not match.",
        )


if __name__ == "__main__":
    unittest.main()
