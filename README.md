# Super-Resolution 3D Virtual Scene Rendering Pipeline

> **Give it a small blurry photo → get a sharp HD image + 5 virtual scene renders from it.**

---

## What This Project Does

```
📷  Input: small low-quality photo  (e.g. 402 × 510 px)
        ↓
🧹  Stage 1 — Clean the photo         → removes noise, boosts contrast
        ↓
🔬  Stage 2 — Make it 4× sharper      → AI upscales to (1608 × 2040 px)
        ↓
🗿  Stage 3 — Build a 3D surface      → converts brightness into depth, creates mesh
        ↓
🎬  Stage 4 — Render 5 virtual scenes → same mesh, 5 different camera angles + lighting
```

You give **one image**. You get back **8 output files**: a cleaned image, a sharp HD image, a 3D model file, and 5 scene renders.

---

## Project Files (What Each File Does)

```
super_res_3d_project/
│
├── pipeline.py              ← Main script — runs all 4 stages end-to-end
├── evaluate.py              ← Check requirements + measure quality + time each stage
├── requirements.txt         ← Python libraries needed
├── HOWTORUN.md              ← Step-by-step guide to run the project
│
├── src/                     ← Source code (the 4 stages)
│   ├── stage1_preprocessing.py      Stage 1: clean the image
│   ├── stage2_super_resolution.py   Stage 2: AI super-resolution (ESRGAN)
│   ├── stage3_3d_model.py           Stage 3: build 3D mesh from image
│   └── stage4_rendering.py          Stage 4: render 5 virtual scenes
│
├── models/
│   └── RealESRGAN_x4plus.pth   ← AI model weights (63.9 MB, auto-downloaded)
│
└── data/
    ├── raw/div2k/               ← Input test images (DIV2K dataset)
    └── processed/               ← All output files go here
        ├── *_preprocessed.png       Cleaned image
        ├── *_sr.png                 Sharp 4× upscaled image  ← main output
        ├── mesh/
        │   ├── *.obj                3D model file (open in Blender/MeshLab)
        │   └── *.npz               3D model data (NumPy format)
        └── renders/
            ├── *_room_interior_render.png
            ├── *_cityscape_render.png
            ├── *_landscape_render.png
            ├── *_portrait_studio_render.png
            └── *_macro_closeup_render.png
```

---

## Requirements

- Python 3.10 or 3.11
- pip packages — see `requirements.txt`
- No GPU needed (runs on CPU)

---

## Quick Start

See **`HOWTORUN.md`** for full step-by-step instructions.

```bash
# Install dependencies
pip install -r requirements.txt

# Run on one image (fast, no AI weights needed)
python pipeline.py --no-sr

# Run with full ESRGAN AI quality (~40 seconds on CPU)
python pipeline.py

# Run the evaluation report
python -X utf8 evaluate.py
```

---

## Output Quality

| Output | Size | What it is |
|--------|------|-----------|
| `*_preprocessed.png` | same as input | Cleaned, noise-reduced, contrast-enhanced |
| `*_sr.png` | **4× bigger** | AI-sharpened HD image — the main result |
| `*.obj` | — | 3D mesh file (804 vertices, 1602 triangles) |
| `*_render.png` | 512×512 | 3D mesh rendered with different lighting |

---

## Libraries Used

| Library | Purpose |
|---------|---------|
| `opencv-python` | Image reading, filtering, rendering |
| `numpy` | All numerical operations |
| `scipy` | Delaunay triangulation (3D mesh) |
| `torch` + `torchvision` | ESRGAN AI model (Stage 2) |
| `Pillow` | Image file support |
