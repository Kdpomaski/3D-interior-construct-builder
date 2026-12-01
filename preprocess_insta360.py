#!/usr/bin/env python3
"""
Zeitview Internal 3D preprocessor for LingBot-Map-v2

Extracts RGB frames from Insta360 (or any) video and optionally generates
perspective views from equirectangular 360° frames.

Output is a folder of ordered RGB images ready for:
  python infer.py --images <output_dir> ...
  python demo.py --images <output_dir> ...

Usage examples:
  # Simple frame extraction every 0.5s
  python preprocess_insta360.py --video blade_interior.mp4 --output frames/ --interval 0.5

  # Equirectangular → multiple overlapping perspective views (recommended for 360)
  python preprocess_insta360.py --video blade_interior.mp4 --output frames/ \
      --equirect --views 4 --fov 90 --interval 1.0

  # From a folder of already-extracted equirect images
  python preprocess_insta360.py --images-dir equirect_frames/ --output frames/ --equirect
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from run_progress import frame_sample_step

try:
    import py360convert
    HAS_PY360 = True
except ImportError:
    HAS_PY360 = False
    print("Warning: py360convert not installed. Equirect conversion disabled.")
    print("Install with: pip install py360convert")


def extract_frames_from_video(video_path: str, interval_sec: float = 1.0, max_frames: int = None):
    """Yield (frame_index, timestamp, BGR frame) at roughly interval_sec."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = frame_sample_step(fps, interval_sec)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    idx = 0
    yielded = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_interval == 0:
            ts = idx / fps
            yield idx, ts, frame
            yielded += 1
            if max_frames and yielded >= max_frames:
                break
        idx += 1
    cap.release()
    print(f"Extracted {yielded} frames from {video_path} (fps≈{fps:.1f}, interval≈{interval_sec}s)")


def probe_video_metadata(video_path):
    """Return fps and frame_count reported by the container.

    frame_count is 0 when the decoder cannot report a length. Callers treat
    that as an unknown total and count frames as they are saved.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return {"fps": fps, "frame_count": frame_count}


def equirect_to_perspectives(equi_bgr: np.ndarray, views: int = 4, fov: float = 90.0,
                             out_size: tuple = (512, 288)):
    """
    Generate multiple overlapping perspective views from one equirectangular frame.
    Views are evenly spaced in yaw (0, 360/views, ...).
    Returns list of RGB uint8 arrays.
    """
    if not HAS_PY360:
        raise RuntimeError("py360convert required for --equirect")

    # py360convert expects RGB HWC
    equi_rgb = cv2.cvtColor(equi_bgr, cv2.COLOR_BGR2RGB)
    h, w = out_size
    perspectives = []
    yaw_step = 360.0 / views

    for i in range(views):
        yaw = i * yaw_step
        # Looking roughly forward / horizontal for blade interior walls
        pers = py360convert.e2p(
            equi_rgb,
            fov_deg=(fov, fov * h / w),  # approximate vertical FOV
            u_deg=yaw,
            v_deg=0.0,
            out_hw=(h, w),
            mode="bilinear",
        )
        perspectives.append(pers.astype(np.uint8))
    return perspectives


def process_video(args):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    for raw_idx, ts, frame in extract_frames_from_video(
        args.video, args.interval, args.max_frames
    ):
        if args.equirect:
            views = equirect_to_perspectives(
                frame, views=args.views, fov=args.fov,
                out_size=(args.height, args.width)
            )
            for v_i, pers in enumerate(views):
                fname = out_dir / f"frame_{frame_count:06d}_yaw{v_i:02d}.png"
                Image.fromarray(pers).save(fname)
                frame_count += 1
        else:
            # Direct RGB frame (resize/crop happens inside LingBot)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            fname = out_dir / f"frame_{frame_count:06d}.png"
            Image.fromarray(rgb).save(fname)
            frame_count += 1

    print(f"Saved {frame_count} RGB images to {out_dir}")
    print("\nNext steps:")
    print(f"  cd lingbot-map-v2")
    print(f"  python infer.py --checkpoint checkpoints/base-streaming/model_weights.pt \\")
    print(f"                  --config checkpoints/base-streaming/config.json \\")
    print(f"                  --images {out_dir.resolve()} --output outputs/blade")
    print(f"  # or for interactive viewer:")
    print(f"  python demo.py --checkpoint ... --images {out_dir.resolve()} --port 8080")


def process_image_dir(args):
    """Process a folder of already-extracted equirectangular images."""
    src = Path(args.images_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted([p for p in src.iterdir() if p.suffix.lower() in exts])
    print(f"Found {len(images)} images in {src}")

    frame_count = 0
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        if args.equirect:
            views = equirect_to_perspectives(
                bgr, views=args.views, fov=args.fov,
                out_size=(args.height, args.width)
            )
            for v_i, pers in enumerate(views):
                fname = out_dir / f"frame_{frame_count:06d}_yaw{v_i:02d}.png"
                Image.fromarray(pers).save(fname)
                frame_count += 1
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            fname = out_dir / f"frame_{frame_count:06d}.png"
            Image.fromarray(rgb).save(fname)
            frame_count += 1

    print(f"Saved {frame_count} RGB images to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=str, help="Input video file (Insta360 export, equirect or normal)")
    parser.add_argument("--images-dir", type=str, help="Folder of input images (instead of video)")
    parser.add_argument("--output", type=str, required=True, help="Output folder for RGB frames")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between extracted frames (video only)")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to extract")
    parser.add_argument("--equirect", action="store_true",
                        help="Treat input as equirectangular 360° and generate perspective views")
    parser.add_argument("--views", type=int, default=4,
                        help="Number of yaw views per equirect frame (e.g. 4 = 0°,90°,180°,270°)")
    parser.add_argument("--fov", type=float, default=90.0, help="Horizontal FOV for perspective views")
    parser.add_argument("--width", type=int, default=512, help="Output width (must be divisible by 16)")
    parser.add_argument("--height", type=int, default=288, help="Output height (must be divisible by 16)")

    args = parser.parse_args()

    if args.video and args.images_dir:
        parser.error("Provide only one of --video or --images-dir")
    if not args.video and not args.images_dir:
        parser.error("Provide --video or --images-dir")

    if args.equirect and not HAS_PY360:
        parser.error("--equirect requires py360convert. Run: pip install py360convert")

    if args.video:
        process_video(args)
    else:
        process_image_dir(args)


if __name__ == "__main__":
    main()
