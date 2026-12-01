# Zeitview Internal 3D

Native GUI application for feeding **Insta360** (or any RGB) video frames into [LingBot-Map-v2](https://github.com/Robbyant/lingbot-map-v2) for streaming 3D reconstruction of wind turbine blade interiors and other large constructs.

No command-line steps required for normal use.

## Quick Start (GUI)

```bash
pip install -r requirements.txt
python blade_mapper_gui.py
```

The window opens with two tabs:

1. **Input & Process**  
   - Select an Insta360 video (or a folder of images).  
   - Enable “360° equirectangular” to generate multiple perspective views per frame.  
   - Choose an output folder and click **Process Frames**. The folder is created if it is missing. The default is a ZeitviewInternal3D folder in your home directory, and the last folder is remembered.  
   - The progress bar shows percent complete, frames done / total, and estimated time remaining. If a video does not report its length, the label counts saved frames and elapsed time until the run finishes at 100%.

2. **Run Reconstruction**  
   - Point to your LingBot-Map-v2 directory, the model checkpoint (`model_weights.pt`), and `config.json`.  
   - Click **Download model** to fetch the Geometric Streaming Base Model (`config.json` and `model_weights.pt`) from Hugging Face ([robbyant/lingbot-map-v2-base-streaming](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)). When the LingBot directory contains `download_model.py`, that script is used so the download is checked with its SHA-256. Otherwise the app downloads the two files directly and checks the published SHA-256. The default folder is `<LingBot directory>/checkpoints/base-streaming` (or a folder you pick). A download that already matches the checksum is kept. The checkpoint and config fields fill in when the download finishes. Progress shows percent, megabytes, and time remaining.  
   - Choose a reconstruction output folder. Each inference run writes a new subfolder of results there (poses, depth, and the run manifest). Viewer screenshots, GLB meshes, and videos are saved in a new subfolder of the same folder. The folder is created if it is missing.  
   - Click **Run Inference** or **Launch Interactive Viewer**.  
   - The viewer opens in your browser at `http://localhost:8080`. When a run finishes, the app shows the folder where results or exports were saved. The last frame folder and reconstruction folder are remembered.

## Requirements

- Python 3.10+
- For preprocessing: `opencv-python-headless`, `pillow`, `py360convert` (included in requirements.txt)
- For the model download: `huggingface_hub` (included in requirements.txt; the Download model button installs it with this Python if it is missing)
- For reconstruction: NVIDIA GPU with CUDA 12.8, the full LingBot-Map-v2 environment, and the downloaded base-model weights.

## Files

- `blade_mapper_gui.py` — Zeitview Internal 3D desktop application (recommended)
- `preprocess_insta360.py` — Underlying processing library (also usable from CLI if needed)
- `app.py` — Optional Streamlit web UI
- `requirements.txt`

## Tips for Internal Blade Mapping

- Export equirectangular video from Insta360 Studio with direction lock on.
- Move the camera steadily so consecutive frames overlap well.
- 4 perspective views per equirect frame usually give good wall coverage inside the cavity.
- Additional ordinary RGB images can be mixed into the same output folder (natural filename order).
- The model is causal/streaming and works well with a live crawler trajectory.

## License and attribution

Reconstruction powered by [LingBot-Map-v2](https://github.com/Robbyant/lingbot-map-v2) (CC BY-NC 4.0). Copyright 2026 The Robbyant Team Authors. The Robbyant Team licenses its original code and Geometric Streaming Base Model weights under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial use only. The model is provided as-is, without warranties. Zeitview Internal 3D does not modify the LingBot-Map-v2 model weights.

Model license: CC BY-NC 4.0 (non-commercial).
