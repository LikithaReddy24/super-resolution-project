"""
Stage 1: Image Preprocessing
==============================
Steps:
  1. Grayscaling          – Linear YPQ luminance conversion (ITU-R BT.601 coefficients)
  2. Improved Median      – Salt-and-pepper (values 0 and 255) detection & removal
  3. Multi-scale Local    – CLAHE histogram equalization for local contrast enhancement
"""

import cv2
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Grayscaling – Linear YPQ / Luminance conversion
# ---------------------------------------------------------------------------
def grayscale_linear(img_bgr: np.ndarray) -> np.ndarray:
    """
    Convert a BGR image to grayscale using the linear luminance (YPQ) formula:
        Y = 0.2989*R + 0.5870*G + 0.1140*B
    This is equivalent to ITU-R BT.601 luma, matching the research specification.
    """
    img_float = img_bgr.astype(np.float32)
    # BGR channel order → [B, G, R]
    gray = (0.2989 * img_float[:, :, 2]
          + 0.5870 * img_float[:, :, 1]
          + 0.1140 * img_float[:, :, 0])
    return np.clip(gray, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Improved Median Filtering – Salt-and-Pepper Removal
# ---------------------------------------------------------------------------
def improved_median_filter(gray: np.ndarray,
                            kernel_size: int = 3,
                            threshold: float = 0.4) -> np.ndarray:
    """
    Improved median filter that detects salt-and-pepper noise pixels (values at
    the extremes: 0 or 255) and replaces only those pixels with the median of
    their neighbourhood, preserving clean edges and detail.

    Parameters
    ----------
    gray        : uint8 grayscale image
    kernel_size : window size (must be odd), default 3
    threshold   : noise detection threshold; controls how aggressively pixels
                  near 0 or 255 are treated as noisy (T >= 0.4 per research)
    """
    assert kernel_size % 2 == 1, "kernel_size must be odd"
    pad = kernel_size // 2
    result = gray.copy().astype(np.float32)
    padded = np.pad(gray.astype(np.float32), pad, mode='reflect')

    rows, cols = gray.shape
    for r in range(rows):
        for c in range(cols):
            pixel = gray[r, c]
            # Detect salt-and-pepper: values at or near extremes
            if pixel == 0 or pixel == 255:
                window = padded[r:r + kernel_size, c:c + kernel_size].flatten()
                # Exclude the noisy pixel itself and sort
                clean_pixels = window[(window > 0) & (window < 255)]
                if len(clean_pixels) > 0:
                    result[r, c] = np.median(clean_pixels)
                else:
                    result[r, c] = np.median(window)
    return np.clip(result, 0, 255).astype(np.uint8)


def fast_improved_median_filter(gray: np.ndarray,
                                 kernel_size: int = 3) -> np.ndarray:
    """
    Vectorised version of the improved median filter (much faster than the
    pure-Python loop above, used for batch processing).
    Only replaces pixels whose value is exactly 0 (pepper) or 255 (salt).
    """
    median = cv2.medianBlur(gray, kernel_size)
    mask = (gray == 0) | (gray == 255)
    result = gray.copy()
    result[mask] = median[mask]
    return result


# ---------------------------------------------------------------------------
# 3. Multi-scale Local Enhancement – CLAHE
# ---------------------------------------------------------------------------
def multiscale_local_enhancement(gray: np.ndarray,
                                  clip_limit: float = 2.0,
                                  tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply Contrast-Limited Adaptive Histogram Equalization (CLAHE) at the
    specified tile grid size for multi-scale local contrast enhancement.
    CLAHE prevents over-amplification of noise while boosting local contrast,
    making structural details more visible for 3D corner detection.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def preprocess_image(img_path: str,
                     output_path: str,
                     use_fast_filter: bool = True) -> np.ndarray:
    """
    Run the full Stage-1 preprocessing pipeline on a single image.

    Returns
    -------
    enhanced : uint8 grayscale numpy array (the processed image)
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    # Step 1 – Grayscaling
    gray = grayscale_linear(img_bgr)

    # Step 2 – Improved Median Filtering
    if use_fast_filter:
        filtered = fast_improved_median_filter(gray, kernel_size=3)
    else:
        filtered = improved_median_filter(gray, kernel_size=3, threshold=0.4)

    # Step 3 – Multi-scale Local Enhancement
    enhanced = multiscale_local_enhancement(filtered)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, enhanced)
    logger.info(f"Preprocessed → {output_path}")
    return enhanced


# ---------------------------------------------------------------------------
# Batch processing helper
# ---------------------------------------------------------------------------
def batch_preprocess(input_dir: str,
                     output_dir: str,
                     extensions: tuple = ('.png', '.jpg', '.jpeg')) -> list:
    """
    Preprocess every image in *input_dir* and write results to *output_dir*.
    Returns a list of output file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_paths = []

    files = [f for f in os.listdir(input_dir)
             if os.path.splitext(f)[1].lower() in extensions]
    files.sort()

    for fname in files:
        in_path = os.path.join(input_dir, fname)
        stem = os.path.splitext(fname)[0]
        out_path = os.path.join(output_dir, f"{stem}_preprocessed.png")
        try:
            preprocess_image(in_path, out_path)
            output_paths.append(out_path)
        except Exception as e:
            logger.warning(f"Skipping {fname}: {e}")

    return output_paths


# ---------------------------------------------------------------------------
# CLI entry‑point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Default: run on the single verified sample
    img_path = r'data\raw\div2k\DIV2K_train_LR_bicubic\X4\0001x4.png'
    out_path = r'data\processed\0001_preprocessed.png'

    if len(sys.argv) == 3:
        img_path, out_path = sys.argv[1], sys.argv[2]

    preprocess_image(img_path, out_path, use_fast_filter=True)
    print(f"Stage 1 Complete: Preprocessed image saved → {out_path}")
