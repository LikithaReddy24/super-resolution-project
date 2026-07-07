# HOW TO RUN — Super-Resolution 3D Pipeline

---

## ⬇️ DATA — Download DIV2K Images (if missing)

The pipeline needs input images to process. If the `data\raw\div2k\` folder is empty or missing, run this:

```bash
# Quick option — download only LR images (~480 MB). Enough to run everything.
python data/download_div2k.py --lr-only

# Full option — download LR + HR images (~10 GB total, needed for PSNR/SSIM scores)
python data/download_div2k.py --all
```

> **If you want to use your own image instead**, skip this entirely and just use `--input` flag:
> ```bash
> python pipeline.py --input "path\to\your\photo.jpg" --stem "my_photo"
> ```

A complete step-by-step guide. Follow from top to bottom.

---

## STEP 0 — Requirements

- Python 3.10 or 3.11 installed
- This project folder open in a terminal
- ~500 MB free disk space (for AI model + outputs)

---

## STEP 1 — Set Up the Environment

Create a virtual environment and install libraries:

```bash
# Create virtual environment
python -m venv .venv

# Activate it  (Windows)
.venv\Scripts\activate

# Install all required libraries
pip install -r requirements.txt
```

> If you already have `.venv/` set up (like this project does), just activate it:
> ```bash
> .venv\Scripts\activate
> ```

---

## STEP 2 — Get the AI Model Weights

The AI model weights are **auto-downloaded** the first time you run the pipeline.
They will be saved to `models\RealESRGAN_x4plus.pth` (63.9 MB).

Or download manually from:
https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
→ place the file in `models\` folder.

---

## STEP 3 — Run the Pipeline

### Option A — Run on a single image (full AI quality, ~40 seconds)

```bash
python pipeline.py --input "data\raw\div2k\DIV2K_train_LR_bicubic\X4\0001x4.png" --stem "my_test"
```

### Option B — Run on a single image (fast, no AI, bicubic only, ~2 seconds)

```bash
python pipeline.py --no-sr --input "data\raw\div2k\DIV2K_train_LR_bicubic\X4\0001x4.png" --stem "my_test"
```

### Option C — Run on your own image

```bash
python pipeline.py --input "path\to\your\photo.jpg" --stem "my_photo"
```

### Option D — Batch mode (process multiple images at once)

```bash
python pipeline.py --batch --limit 5
```

---

## STEP 4 — See Your Outputs

All outputs are saved inside `data\processed\`:

| File | What it is |
|------|-----------|
| `my_test_preprocessed.png` | Cleaned version of your input |
| `my_test_sr.png` | **Main output** — sharp 4× bigger image |
| `mesh\my_test.obj` | 3D model (open in Blender or MeshLab) |
| `renders\my_test_room_interior_render.png` | 3D mesh in room lighting |
| `renders\my_test_cityscape_render.png` | 3D mesh in city lighting |
| `renders\my_test_landscape_render.png` | 3D mesh in daylight |
| `renders\my_test_portrait_studio_render.png` | 3D mesh in studio lighting |
| `renders\my_test_macro_closeup_render.png` | 3D mesh close-up view |

---

## STEP 5 — Run the Evaluation Report (optional)

Checks all 27 requirements pass and measures timing + quality:

```bash
python -X utf8 evaluate.py
```

---

## All Pipeline Options (Reference)

```
--input         Path to input image  (default: data\raw\div2k\...0001x4.png)
--output        Output folder        (default: data\processed)
--stem          Output file prefix   (default: scene_0001)
--no-sr         Skip AI upscaling, use fast bicubic instead
--batch         Process multiple images
--limit N       How many images in batch mode (default: 5)
--max-corners N How many 3D points to use   (default: 2000)
--depth-scale F How deep the 3D bumps are   (default: 30.0)
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| Pipeline is slow | Normal on CPU — ESRGAN takes ~40s per image |
| Output looks grey/flat | The renders show 3D geometry, not the photo itself — check `*_sr.png` for the main result |
| Weights not loading | Make sure `models\RealESRGAN_x4plus.pth` exists (63.9 MB) |
