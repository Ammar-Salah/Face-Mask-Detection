"""
Stage 1 (Part B) — Image Preprocessing:
  1. Resize image to 128x128
  2. Remove noise using Gaussian or Median filter
  3. Improve contrast using CLAHE (on the LAB L-channel so colors stay natural)

Owner: Mohamed Abdelaziz Mohamed Abdelfattah (ID: 412400601)
"""

import cv2

from src.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_GRID_SIZE,
    DENOISE_KSIZE,
    DENOISE_METHOD,
    IMAGE_SIZE,
)


def resize_face(image_bgr, size=IMAGE_SIZE):
    """Resize any image to a fixed width and height (default 128x128)."""
    return cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)


def remove_noise(image_bgr, method=DENOISE_METHOD, ksize=DENOISE_KSIZE):
    """Smooth out image noise using Gaussian blur or Median blur."""
    if method == "median":
        return cv2.medianBlur(image_bgr, ksize)
    # Default: Gaussian filter
    return cv2.GaussianBlur(image_bgr, (ksize, ksize), 0)


def apply_clahe(image_bgr, clip_limit=CLAHE_CLIP_LIMIT, grid_size=CLAHE_GRID_SIZE):
    """
    Apply CLAHE contrast enhancement only on the brightness (L) channel
    of LAB color space so skin and mask colors are not distorted.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l_enhanced = clahe.apply(l_channel)

    enhanced_lab = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def preprocess_image(image_bgr, denoise_method=DENOISE_METHOD, return_steps=False):
    """
    Run the full Stage 1 preprocessing pipeline:
      Resize (128x128) -> Denoise (Gaussian/Median) -> CLAHE.

    Set `return_steps=True` to also get intermediate images for visualization.
    """
    # Convert grayscale or RGBA images to standard 3-channel BGR
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.shape[2] == 4:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)

    resized = resize_face(image_bgr)
    denoised = remove_noise(resized, method=denoise_method)
    clahe_img = apply_clahe(denoised)

    if not return_steps:
        return clahe_img

    return {
        "resized": resized,
        "gaussian": remove_noise(resized, method="gaussian"),
        "median": remove_noise(resized, method="median"),
        "denoised": denoised,
        "clahe": clahe_img,
    }
