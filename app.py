#!/usr/bin/env python3
"""
Zeitview Internal 3D — Streamlit app for internal structure mapping.

Prepares frames for LingBot-Map-v2 reconstruction.

Upload an Insta360 video (or a zip of RGB images), extract frames,
optionally convert 360° equirectangular to perspective views,
then prepare them for LingBot-Map streaming reconstruction.

Requirements (on a machine with the LingBot environment):
  pip install streamlit opencv-python-headless py360convert pillow
  # plus the full LingBot-Map-v2 install (CUDA GPU required for inference)

Run:
  streamlit run app.py
"""

import os
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from branding import APP_NAME, CREDIT_LINE, CREDIT_NOTICE

# Import the preprocessor functions
from preprocess_insta360 import (
    extract_frames_from_video,
    equirect_to_perspectives,
    HAS_PY360,
)

st.set_page_config(page_title=APP_NAME, layout="wide")
st.title(APP_NAME)
st.markdown("""
**Use case:** Feed Insta360 video frames (or other RGB sequences) into the
[LingBot-Map-v2](https://github.com/Robbyant/lingbot-map-v2) geometric streaming model
for online 3D reconstruction of wind turbine blade interiors (or any large construct).

This app is a **bolt-on preprocessor**. After you generate the frame folder,
run `infer.py` or `demo.py` from the LingBot-Map-v2 repo on a CUDA GPU machine.
""")

with st.sidebar:
    st.header("Input")
    mode = st.radio("Source", ["Upload Video", "Upload Image Zip"])
    equirect = st.checkbox("Input is 360° equirectangular", value=True)
    if equirect and not HAS_PY360:
        st.error("py360convert not installed. Disable equirect or install it.")

    interval = st.slider("Frame interval (seconds)", 0.2, 5.0, 1.0, 0.1)
    views = st.slider("Perspective views per frame", 1, 8, 4)
    fov = st.slider("FOV (degrees)", 60, 120, 90)
    max_frames = st.number_input("Max frames (0 = no limit)", 0, 2000, 100)

uploaded = None
if mode == "Upload Video":
    uploaded = st.file_uploader("Insta360 / video file", type=["mp4", "mov", "insv", "avi"])
else:
    uploaded = st.file_uploader("Zip of images", type=["zip"])

if uploaded and st.button("Process Frames"):
    with st.spinner("Extracting and converting frames..."):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            if mode == "Upload Video":
                video_path = tmp_path / uploaded.name
                video_path.write_bytes(uploaded.getvalue())
                # Extract
                frames = list(extract_frames_from_video(
                    str(video_path),
                    interval_sec=interval,
                    max_frames=max_frames if max_frames > 0 else None,
                ))
                st.info(f"Extracted {len(frames)} source frames")
                # Convert / save
                out_dir = tmp_path / "rgb_frames"
                out_dir.mkdir()
                count = 0
                preview_imgs = []
                for _, _, bgr in frames:
                    if equirect and HAS_PY360:
                        pers_list = equirect_to_perspectives(
                            bgr, views=views, fov=fov, out_size=(288, 512)
                        )
                        for p in pers_list:
                            if len(preview_imgs) < 6:
                                preview_imgs.append(p)
                            Image.fromarray(p).save(out_dir / f"frame_{count:06d}.png")
                            count += 1
                    else:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        if len(preview_imgs) < 6:
                            preview_imgs.append(rgb)
                        Image.fromarray(rgb).save(out_dir / f"frame_{count:06d}.png")
                        count += 1
            else:
                # Zip handling omitted for brevity in this demo skeleton
                st.warning("Zip mode: extract manually or extend the script.")
                count = 0

            st.success(f"Prepared {count} RGB frames ready for LingBot-Map-v2")

            if preview_imgs:
                st.subheader("Preview (first few perspective views)")
                cols = st.columns(3)
                for i, img in enumerate(preview_imgs[:6]):
                    cols[i % 3].image(img, use_container_width=True)

            # Offer download of the frames as zip
            zip_path = tmp_path / "frames.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for f in sorted(out_dir.glob("*.png")):
                    zf.write(f, f.name)
            with open(zip_path, "rb") as f:
                st.download_button(
                    "Download RGB frames (.zip)",
                    f.read(),
                    file_name="zeitview_internal_3d_frames.zip",
                    mime="application/zip",
                )

st.markdown("---")
st.subheader("Next: Run LingBot-Map-v2 inference")
st.code("""
# On a machine with CUDA 12.8 + the lingbot-map-v2 environment:

cd lingbot-map-v2
python download_model.py --source hf --output checkpoints/base-streaming

# Then:
python infer.py \\
    --checkpoint checkpoints/base-streaming/model_weights.pt \\
    --config checkpoints/base-streaming/config.json \\
    --images /path/to/your/rgb_frames \\
    --output outputs/blade_map \\
    --keyframe-interval 1

# Interactive 3D viewer:
python demo.py \\
    --checkpoint checkpoints/base-streaming/model_weights.pt \\
    --config checkpoints/base-streaming/config.json \\
    --images /path/to/your/rgb_frames \\
    --mask-sky \\
    --port 8080
# Open http://localhost:8080
""", language="bash")

st.info("""
**Tips for internal wind blade mapping**
- Export equirectangular video from Insta360 Studio (enable direction lock).
- Use a crawler or pole that moves steadily along the blade length so consecutive frames have good overlap.
- 4–6 perspective views per equirect frame give denser wall coverage.
- LingBot-Map-v2 is causal/streaming: it works online as frames arrive (ideal for a live crawler).
- Secondary RGB media (phone photos, drone exterior shots, etc.) can be added to the same ordered folder to help complete the construct.
- Model is CC BY-NC 4.0 (non-commercial). GPU with BF16 support recommended.
""")

st.markdown("---")
st.caption(CREDIT_LINE)
st.text(CREDIT_NOTICE)
