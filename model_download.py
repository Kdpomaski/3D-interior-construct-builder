"""Download the LingBot-Map-v2 Geometric Streaming Base Model.

Prefer the LingBot repository's download_model.py when it is available,
because that script checks the checkpoint SHA-256. Otherwise download
config.json and model_weights.pt with huggingface_hub and check the
SHA-256 published in the model repository's SHA256SUMS file.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from run_progress import format_duration, progress_snapshot

HF_REPO_ID = "robbyant/lingbot-map-v2-base-streaming"
MODEL_FILES = ("config.json", "model_weights.pt")
# Published in SHA256SUMS on robbyant/lingbot-map-v2-base-streaming.
PUBLISHED_WEIGHTS_SHA256 = (
    "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27"
)

_TQDM_RATIO = re.compile(
    r"(?P<done>\d+(?:\.\d+)?)(?P<done_unit>[kMGT]?)B?"
    r"\s*/\s*"
    r"(?P<total>\d+(?:\.\d+)?)(?P<total_unit>[kMGT]?)B?",
    re.IGNORECASE,
)
_TQDM_PERCENT = re.compile(r"(?P<percent>\d+)\s*%")
_SIZE_UNITS = {"": 1, "k": 1_000, "m": 1_000**2, "g": 1_000**3, "t": 1_000**4}


class ModelDownloadError(Exception):
    """A download failure with a message safe to show in the GUI."""


def default_model_dir(lingbot_dir=None) -> Path:
    """<LingBot dir>/checkpoints/base-streaming, or a folder under the home directory."""
    text = str(lingbot_dir).strip() if lingbot_dir else ""
    if text:
        return Path(text).expanduser() / "checkpoints" / "base-streaming"
    return Path.home() / "ZeitviewInternal3D" / "checkpoints" / "base-streaming"


def find_download_script(lingbot_dir):
    text = str(lingbot_dir).strip() if lingbot_dir else ""
    if not text:
        return None
    script = Path(text).expanduser() / "download_model.py"
    if script.is_file():
        return script
    return None


def build_download_command(executable, script_path, output_dir):
    return [
        str(executable),
        str(script_path),
        "--source",
        "hf",
        "--output",
        str(Path(output_dir)),
    ]


def pip_install_command(executable):
    return [str(executable), "-m", "pip", "install", "huggingface_hub"]


def select_download_method(lingbot_dir):
    """Return ('script', path) or ('direct', None)."""
    script = find_download_script(lingbot_dir)
    if script is not None:
        return "script", script
    return "direct", None


def sha256_file(path, chunk_size=8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_config_sha256(config_path):
    try:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("sha256")
    if not isinstance(value, str):
        return None
    token = value.strip().lower()
    if len(token) == 64 and all(char in "0123456789abcdef" for char in token):
        return token
    return None


def verify_model_directory(directory, published_sha256=None):
    """Check that both model files exist and the weights hash matches.

    The hash in config.json must match the file. When a published SHA-256
    is known, the file must match that too.
    """
    if published_sha256 is None:
        published_sha256 = PUBLISHED_WEIGHTS_SHA256
    directory = Path(directory)
    config_path = directory / "config.json"
    weights_path = directory / "model_weights.pt"
    result = {
        "ok": False,
        "config": config_path,
        "weights": weights_path,
        "sha256": "",
        "reason": "",
        "message": "",
    }
    if not config_path.is_file() or not weights_path.is_file():
        result["reason"] = "missing"
        result["message"] = "config.json and model_weights.pt are not both present."
        return result
    if config_path.stat().st_size <= 0 or weights_path.stat().st_size <= 0:
        result["reason"] = "empty"
        result["message"] = "The model files are empty."
        return result
    config_sha = read_config_sha256(config_path)
    if not config_sha:
        result["reason"] = "config sha256 missing"
        result["message"] = "config.json does not contain a sha256 for the weights."
        return result
    actual = sha256_file(weights_path)
    result["sha256"] = actual
    if actual != config_sha:
        result["reason"] = "config sha256 mismatch"
        result["message"] = (
            "The weights do not match the SHA-256 recorded in config.json. "
            "The checkpoint was not selected."
        )
        return result
    published = str(published_sha256).strip().lower() if published_sha256 else ""
    if published and actual != published:
        result["reason"] = "published sha256 mismatch"
        result["message"] = (
            "The weights do not match the published SHA-256 for "
            f"{HF_REPO_ID}. The checkpoint was not selected."
        )
        return result
    result["ok"] = True
    result["reason"] = "ok"
    result["message"] = "SHA-256 matches."
    return result


def remove_model_files(directory):
    """Delete only the two model files so a bad download can be replaced."""
    directory = Path(directory)
    removed = []
    for name in MODEL_FILES:
        path = directory / name
        if path.is_file():
            path.unlink()
            removed.append(path)
    return removed


def format_megabytes(num_bytes) -> str:
    """Decimal megabytes, matching Hugging Face's download progress units."""
    return f"{(num_bytes or 0) / 1_000_000:.1f} MB"


def download_progress_snapshot(done_bytes, total_bytes, elapsed_sec, *, finished=False):
    """Percent, megabytes, and time remaining in the same shape as frame progress."""
    snap = progress_snapshot(
        done_bytes or 0, total_bytes, elapsed_sec, finished=finished
    )
    done_i = snap["done"]
    if snap["finished"]:
        shown = snap["total"] if snap["total"] is not None else done_i
        label = (
            f"100%  ·  {format_megabytes(done_i)} / {format_megabytes(shown)}  ·  "
            f"done in {format_duration(snap['elapsed_sec'])}"
        )
    elif snap["percent"] is None:
        label = (
            f"{format_megabytes(done_i)} downloaded  ·  size unknown  ·  "
            f"elapsed {format_duration(snap['elapsed_sec'])}"
        )
    else:
        if snap["eta_sec"] is None:
            eta_text = "estimating time…"
        elif snap["percent"] >= 100 or snap["eta_sec"] <= 0:
            eta_text = "0s remaining"
        else:
            eta_text = f"{format_duration(snap['eta_sec'])} remaining"
        label = (
            f"{snap['percent']}%  ·  {format_megabytes(done_i)} / "
            f"{format_megabytes(snap['total'])}  ·  {eta_text}"
        )
    updated = dict(snap)
    updated["label"] = label
    return updated


def _size_to_bytes(number, unit) -> int:
    return int(round(float(number) * _SIZE_UNITS[unit.lower()]))


def parse_tqdm_line(line):
    """Parse one Hugging Face tqdm update. Return None when it is not progress."""
    text = str(line).strip()
    if not text:
        return None
    ratio = _TQDM_RATIO.search(text)
    percent_match = _TQDM_PERCENT.search(text)
    if ratio is None and percent_match is None:
        return None
    name = text.split(":", 1)[0].strip() if ":" in text else ""
    parsed = {
        "name": name,
        "percent": int(percent_match.group("percent")) if percent_match else None,
        "done_bytes": None,
        "total_bytes": None,
    }
    if ratio is not None:
        parsed["done_bytes"] = _size_to_bytes(ratio.group("done"), ratio.group("done_unit"))
        parsed["total_bytes"] = _size_to_bytes(
            ratio.group("total"), ratio.group("total_unit")
        )
    return parsed


def measure_download_bytes(directory, tqdm_state, expected_sizes=None):
    """Bytes saved so far and the expected total, if every file size is known."""
    expected_sizes = expected_sizes or {}
    done = 0
    total = 0
    known = True
    for name in MODEL_FILES:
        path = Path(directory) / name
        on_disk = path.stat().st_size if path.is_file() else 0
        parsed = tqdm_state.get(name)
        if parsed:
            file_done = int(parsed[0] or 0)
            file_total = int(parsed[1] or 0)
            done += max(on_disk, file_done)
        else:
            file_total = 0
            done += on_disk
        expected = expected_sizes.get(name) or file_total or (on_disk if on_disk > 0 else 0)
        if not expected:
            known = False
        else:
            total += int(expected)
    if not known or total <= 0:
        return done, None
    return done, total


def iter_progress_pieces(stream):
    """Yield tqdm updates as they arrive. tqdm rewrites the line with carriage returns."""
    buffer = ""
    while True:
        chunk = stream.read(256)
        if not chunk:
            break
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8", errors="replace")
        buffer += chunk
        while True:
            cuts = [index for index in (buffer.find("\r"), buffer.find("\n")) if index >= 0]
            if not cuts:
                break
            cut = min(cuts)
            piece = buffer[:cut].strip()
            buffer = buffer[cut + 1 :]
            if piece:
                yield piece
    tail = buffer.strip()
    if tail:
        yield tail


def remote_file_size(repo_id, filename, timeout=20):
    """Content-Length from Hugging Face, or None when the length is unavailable."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": "zeitview-internal-3d"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    if length and str(length).isdigit() and int(length) > 0:
        return int(length)
    return None


def fetch_expected_sizes(repo_id=HF_REPO_ID, filenames=MODEL_FILES, timeout=20):
    sizes = {}
    for name in filenames:
        size = remote_file_size(repo_id, name, timeout=timeout)
        if not size:
            return None
        sizes[name] = size
    return sizes


def friendly_download_error(exc) -> str:
    if isinstance(exc, ModelDownloadError):
        return str(exc)
    text = str(exc).strip() or exc.__class__.__name__
    lowered = text.lower()
    if any(
        token in lowered
        for token in (
            "getaddrinfo",
            "name or service not known",
            "nodename nor servname",
            "temporary failure in name resolution",
            "network is unreachable",
        )
    ):
        return "Could not reach Hugging Face. Check the network connection and try again."
    if "timed out" in lowered or "timeout" in lowered:
        return "The download timed out. Check the network connection and try again."
    if "404" in text or "not found" in lowered:
        return (
            "The model files were not found on Hugging Face "
            f"({HF_REPO_ID})."
        )
    if any(token in lowered for token in ("401", "403", "unauthorized", "forbidden")):
        return (
            "Hugging Face refused the download. Check the network connection and try again."
        )
    return f"Download failed: {text}"


def _import_huggingface_hub():
    try:
        import huggingface_hub
    except ImportError:
        return None
    return huggingface_hub


def _pip_install(command):
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise ModelDownloadError(detail or f"pip exited with code {completed.returncode}")


def ensure_huggingface_hub(executable, *, importer=None, runner=None):
    """Import huggingface_hub, installing it with this interpreter's pip if needed.

    Returns (ok, message). message is empty when the import succeeded.
    """
    importer = importer or _import_huggingface_hub
    if importer() is not None:
        return True, ""
    command = pip_install_command(executable)
    runner = runner or _pip_install
    try:
        runner(command)
    except Exception as exc:
        return False, (
            "Could not install huggingface_hub. "
            f"Install it with: {executable} -m pip install huggingface_hub. "
            f"Details: {exc}"
        )
    import importlib

    importlib.invalidate_caches()
    if importer() is None:
        return False, (
            "huggingface_hub was installed. Restart the app and click Download model again."
        )
    return True, ""


def run_download_script(
    command,
    cwd,
    destination,
    on_progress,
    expected_sizes=None,
):
    """Run download_model.py and report byte progress from its tqdm output."""
    proc = subprocess.Popen(
        command,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    tqdm_state = {}
    assert proc.stdout is not None
    try:
        for piece in iter_progress_pieces(proc.stdout):
            parsed = parse_tqdm_line(piece)
            if parsed and parsed.get("name") in MODEL_FILES and parsed.get("done_bytes") is not None:
                tqdm_state[parsed["name"]] = (
                    parsed["done_bytes"],
                    parsed["total_bytes"] or 0,
                )
            done, total = measure_download_bytes(destination, tqdm_state, expected_sizes)
            on_progress(done, total)
    finally:
        proc.stdout.close()
    code = proc.wait()
    if code != 0:
        raise ModelDownloadError(f"download_model.py exited with code {code}.")


def _reporting_tqdm(callback):
    from tqdm.auto import tqdm

    class ReportingTqdm(tqdm):
        def update(self, n=1):
            result = super().update(n)
            name = str(getattr(self, "desc", "") or "")
            total = int(self.total) if self.total else 0
            callback(name, int(self.n or 0), total)
            return result

    return ReportingTqdm


def download_with_huggingface_hub(
    destination,
    on_progress,
    expected_sizes=None,
    *,
    force=False,
):
    from huggingface_hub import hf_hub_download

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tqdm_state = {}

    def callback(name, done, total):
        clean = name.split(":", 1)[0].strip()
        if clean in MODEL_FILES:
            tqdm_state[clean] = (done, total)
        bytes_done, bytes_total = measure_download_bytes(
            destination, tqdm_state, expected_sizes
        )
        on_progress(bytes_done, bytes_total)

    tqdm_class = _reporting_tqdm(callback)
    for filename in MODEL_FILES:
        kwargs = {
            "repo_id": HF_REPO_ID,
            "filename": filename,
            "local_dir": str(destination),
        }
        if force:
            kwargs["force_download"] = True
        try:
            hf_hub_download(**kwargs, tqdm_class=tqdm_class)
        except TypeError:
            hf_hub_download(**kwargs)
        done, total = measure_download_bytes(destination, tqdm_state, expected_sizes)
        on_progress(done, total)


def perform_model_download(
    destination,
    lingbot_dir,
    on_progress,
    *,
    executable,
    fetch_sizes=fetch_expected_sizes,
):
    """Download or reuse the base model. on_progress(done_bytes, total_bytes_or_none)."""
    destination = Path(destination)
    current = verify_model_directory(destination)
    if current["ok"]:
        size = current["weights"].stat().st_size + current["config"].stat().st_size
        on_progress(size, size)
        current["skipped"] = True
        return current

    if destination.exists():
        remove_model_files(destination)
    destination.mkdir(parents=True, exist_ok=True)

    try:
        expected_sizes = fetch_sizes()
    except (urllib.error.URLError, TimeoutError, OSError):
        expected_sizes = None

    method, script = select_download_method(lingbot_dir)
    ok, message = ensure_huggingface_hub(executable)
    if not ok and not (method == "script" and message.startswith("huggingface_hub was installed")):
        raise ModelDownloadError(message)

    if method == "script":
        command = build_download_command(executable, script, destination.resolve())
        run_download_script(
            command,
            cwd=str(Path(lingbot_dir).expanduser()),
            destination=destination,
            on_progress=on_progress,
            expected_sizes=expected_sizes,
        )
    else:
        download_with_huggingface_hub(
            destination,
            on_progress,
            expected_sizes,
            force=True,
        )

    checked = verify_model_directory(destination)
    if not checked["ok"]:
        raise ModelDownloadError(checked["message"])
    size = checked["weights"].stat().st_size + checked["config"].stat().st_size
    on_progress(size, size)
    checked["skipped"] = False
    checked["method"] = method
    return checked
