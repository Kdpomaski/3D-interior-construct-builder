"""Frame-count and progress math for the desktop preprocessor.

The functions here stay free of Tk and OpenCV so the percent, frame, and
time-remaining labels can be checked without a display.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def frame_sample_step(fps, interval_sec) -> int:
    """Frames to skip between saves. Matches extract_frames_from_video."""
    try:
        fps_value = float(fps)
    except (TypeError, ValueError):
        fps_value = 0.0
    if not fps_value or fps_value <= 0:
        fps_value = 30.0
    try:
        interval = float(interval_sec)
    except (TypeError, ValueError):
        interval = 1.0
    if interval < 0:
        interval = 0.0
    return max(1, int(round(fps_value * interval)))


def count_sampled_frames(frame_count, fps, interval_sec, max_frames=None):
    """How many source frames sampling will yield, or None if the length is unknown.

    A container frame count of 0 (or a negative/unreadable value) means the
    length is unknown. max_frames <= 0 means no cap, matching the GUI.
    """
    try:
        total = int(frame_count)
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    step = frame_sample_step(fps, interval_sec)
    # Indices 0, step, 2*step, ... while index < total.
    sampled = (total + step - 1) // step
    limit = _positive_int(max_frames)
    if limit is not None:
        sampled = min(sampled, limit)
    return sampled


def output_frame_total(source_count, per_source=1):
    """Saved RGB frames, including one file per equirectangular view."""
    if source_count is None:
        return None
    try:
        sources = int(source_count)
    except (TypeError, ValueError):
        return None
    if sources < 0:
        return None
    per = _positive_int(per_source)
    if per is None:
        per = 1
    return sources * per


def list_input_images(directory, extensions=None):
    """Naturally sorted image files. Raises FileNotFoundError if directory is missing."""
    src = Path(directory)
    if not src.is_dir():
        raise FileNotFoundError(f"Image folder not found: {src}")
    allowed = {ext.lower() for ext in (extensions or IMAGE_EXTENSIONS)}
    return sorted(
        path for path in src.iterdir() if path.suffix.lower() in allowed
    )


def format_duration(seconds) -> str:
    """Compact clock duration, rounded to the nearest second."""
    if seconds is None:
        return ""
    total = int(round(max(0.0, float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def progress_snapshot(done, total, elapsed_sec, *, finished=False) -> dict:
    """Describe one progress update.

    done is the number of output frames saved so far. total is the expected
    output count, or None when it cannot be known ahead of time. finished
    forces 100% and a done label, including when the total was unknown.
    """
    done_i = max(0, int(done))
    elapsed = _elapsed(elapsed_sec)
    known = _coerce_total(total)

    if finished:
        shown = done_i if known is None else known
        label = (
            f"100%  ·  {done_i} / {shown} frames  ·  "
            f"done in {format_duration(elapsed)}"
        )
        return {
            "done": done_i,
            "total": shown,
            "percent": 100,
            "eta_sec": 0.0,
            "elapsed_sec": elapsed,
            "determinate": True,
            "finished": True,
            "label": label,
        }

    if known is None:
        label = (
            f"{done_i} frames  ·  total unknown  ·  "
            f"elapsed {format_duration(elapsed)}"
        )
        return {
            "done": done_i,
            "total": None,
            "percent": None,
            "eta_sec": None,
            "elapsed_sec": elapsed,
            "determinate": False,
            "finished": False,
            "label": label,
        }

    if known == 0 or done_i <= 0:
        percent = 0
        eta = None
        eta_text = "estimating time…"
    elif done_i >= known:
        percent = 100
        eta = 0.0
        eta_text = "0s remaining"
    else:
        percent = (100 * done_i) // known
        if elapsed <= 0:
            eta = None
            eta_text = "estimating time…"
        else:
            eta = elapsed * (known - done_i) / done_i
            eta_text = f"{format_duration(eta)} remaining"

    label = f"{percent}%  ·  {done_i} / {known} frames  ·  {eta_text}"
    return {
        "done": done_i,
        "total": known,
        "percent": percent,
        "eta_sec": eta,
        "elapsed_sec": elapsed,
        "determinate": True,
        "finished": False,
        "label": label,
    }


def _positive_int(value):
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def _coerce_total(total):
    if total is None:
        return None
    try:
        number = int(total)
    except (TypeError, ValueError):
        return None
    if number < 0:
        return None
    return number


def default_frames_dir() -> Path:
    return Path.home() / "ZeitviewInternal3D" / "frames"


def default_reconstruction_dir() -> Path:
    return Path.home() / "ZeitviewInternal3D" / "reconstruction"


def settings_file_path(platform=None, env=None, home=None) -> Path:
    """Per-user settings file. Windows uses %APPDATA%; other systems use XDG."""
    platform_name = os.name if platform is None else platform
    environment = os.environ if env is None else env
    home_dir = Path.home() if home is None else Path(home)
    if platform_name == "nt":
        base = Path(environment.get("APPDATA") or (home_dir / "AppData" / "Roaming"))
    else:
        base = Path(environment.get("XDG_CONFIG_HOME") or (home_dir / ".config"))
    return base / "ZeitviewInternal3D" / "settings.json"


def load_settings(path=None) -> dict:
    settings_path = Path(path) if path is not None else settings_file_path()
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def save_settings(data, path=None) -> None:
    settings_path = Path(path) if path is not None else settings_file_path()
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = settings_path.with_suffix(settings_path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(settings_path)


def prefer_saved_dir(saved, default) -> str:
    if isinstance(saved, str) and saved.strip():
        return saved.strip()
    return str(default)


def fresh_child_dir(parent, prefix) -> Path:
    """Return a new folder path inside parent. The child is not created.

    LingBot-Map-v2 rejects an inference output directory that already exists,
    so the caller creates the directory only when the tool expects that.
    """
    parent_path = Path(parent)
    parent_path.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = parent_path / f"{prefix}_{stamp}"
    suffix = 2
    while candidate.exists():
        candidate = parent_path / f"{prefix}_{stamp}_{suffix}"
        suffix += 1
        if suffix > 10000:
            raise RuntimeError(f"Could not allocate an output folder in {parent_path}")
    return candidate


def build_lingbot_command(
    executable,
    script_path,
    checkpoint,
    config,
    images,
    *,
    output_dir=None,
    port=None,
):
    """Argv for infer.py or demo.py. output_dir is the inference --output path."""
    command = [
        str(executable),
        str(script_path),
        "--checkpoint",
        str(checkpoint),
        "--config",
        str(config),
        "--images",
        str(images),
    ]
    if output_dir is not None and str(output_dir) != "":
        command.extend(["--output", str(output_dir)])
    if port is not None:
        command.extend(["--port", str(port)])
    return command


def _elapsed(elapsed_sec) -> float:
    if elapsed_sec is None:
        return 0.0
    value = float(elapsed_sec)
    if value < 0:
        return 0.0
    return value
