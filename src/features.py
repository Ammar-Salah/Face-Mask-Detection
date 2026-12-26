"""
Stage 3 — Classical Computer Vision Feature Extraction:
  1. HOG  (Histogram of Oriented Gradients — shape & edge directions)
  2. LBP  (Local Binary Patterns — fine surface texture)
  3. GLCM (Gray-Level Co-occurrence Matrix — Haralick texture stats)
  4. Color Histograms (HSV & YCrCb color distributions in the Nose/Mouth ROI)

All features are joined into ONE feature vector using `np.concatenate`.

Owner: Menna Ayman Gamil Mahmoud (ID: 412400740)
"""

import time
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from src.config import (
    COLOR_HIST_BINS,
    GLCM_ANGLES,
    GLCM_DISTANCES,
    GLCM_LEVELS,
    HOG_CELLS_PER_BLOCK,
    HOG_ORIENTATIONS,
    HOG_PIXELS_PER_CELL,
    LBP_POINTS,
    LBP_RADIUS,
)
from src.preprocessing import preprocess_image
from src.segmentation import crop_face_or_full, run_segmentation

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def extract_hog(face_bgr, visualize=False):
    """Extract HOG shape/gradient features from the 128x128 grayscale face."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    if visualize:
        features, hog_img = hog(
            gray,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm="L2-Hys",
            visualize=True,
        )
        return features.astype(np.float32), hog_img

    features = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=False,
    )
    return features.astype(np.float32), None


def extract_lbp(face_bgr, roi_bgr, return_map=False):
    """Extract uniform LBP texture histograms from both full face and Nose/Mouth ROI."""
    n_bins = LBP_POINTS + 2

    gray_face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    lbp_face = local_binary_pattern(gray_face, P=LBP_POINTS, R=LBP_RADIUS, method="uniform")
    hist_face, _ = np.histogram(lbp_face.ravel(), bins=n_bins, range=(0, n_bins))
    hist_face = hist_face.astype(np.float32) / (hist_face.sum() + 1e-6)

    gray_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    lbp_roi = local_binary_pattern(gray_roi, P=LBP_POINTS, R=LBP_RADIUS, method="uniform")
    hist_roi, _ = np.histogram(lbp_roi.ravel(), bins=n_bins, range=(0, n_bins))
    hist_roi = hist_roi.astype(np.float32) / (hist_roi.sum() + 1e-6)

    combined = np.concatenate([hist_face, hist_roi]).astype(np.float32)
    return combined, (lbp_face if return_map else None)


def extract_glcm(roi_bgr):
    """Extract Haralick GLCM texture statistics from the Nose/Mouth ROI."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    # Quantize 0..255 grayscale down to 32 levels for fast & compact GLCM
    quantized = (gray.astype(np.float32) * (GLCM_LEVELS - 1) / 255.0).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    values = []
    for prop in GLCM_PROPS:
        prop_matrix = graycoprops(glcm, prop)
        # Average across the 4 angles for each distance
        values.extend(np.mean(prop_matrix, axis=1).tolist())
    return np.array(values, dtype=np.float32)


def extract_color_histograms(face_bgr, roi_bgr):
    """Extract normalized HSV & YCrCb color histograms from full face and Nose/Mouth ROI."""
    histograms = []
    for img in (face_bgr, roi_bgr):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)

        # HSV channels (H: 0-180, S: 0-256, V: 0-256)
        for ch, max_val in [(0, 180), (1, 256), (2, 256)]:
            h = cv2.calcHist([hsv], [ch], None, [COLOR_HIST_BINS], [0, max_val]).ravel()
            histograms.append(h / (h.sum() + 1e-6))

        # YCrCb channels (all 0-256)
        for ch in (0, 1, 2):
            h = cv2.calcHist([ycrcb], [ch], None, [COLOR_HIST_BINS], [0, 256]).ravel()
            histograms.append(h / (h.sum() + 1e-6))

    return np.concatenate(histograms).astype(np.float32)


def extract_features_single_image(
    image_bgr, denoise_method="gaussian", use_haar_crop=True, visualize=False
):
    """
    Run Stages 1 -> 2 -> 3 on a single image and return:
      - features_dict: unified vector + individual feature vectors + optional HOG/LBP maps
      - seg_dict: Stage 2 segmentation outputs
      - prep_steps: Stage 1 preprocessing outputs
    """
    haar_found = False
    face_input = image_bgr
    if use_haar_crop:
        face_input, haar_found, _ = crop_face_or_full(image_bgr)

    if visualize:
        prep_steps = preprocess_image(face_input, denoise_method=denoise_method, return_steps=True)
        clean_face = prep_steps["clahe"]
    else:
        clean_face = preprocess_image(face_input, denoise_method=denoise_method, return_steps=False)
        prep_steps = {"clahe": clean_face}

    seg = run_segmentation(clean_face, haar_detected=haar_found)

    hog_vec, hog_img = extract_hog(seg["face_bgr"], visualize=visualize)
    lbp_vec, lbp_img = extract_lbp(seg["face_bgr"], seg["roi_bgr"], return_map=visualize)
    glcm_vec = extract_glcm(seg["roi_bgr"])
    color_vec = extract_color_histograms(seg["face_bgr"], seg["roi_bgr"])
    seg_vec = seg["stats"]

    # Merge all descriptors into one unified feature vector
    groups = {
        "hog": hog_vec,
        "lbp": lbp_vec,
        "glcm": glcm_vec,
        "color": color_vec,
        "seg_edge": seg_vec,
    }
    unified = np.concatenate(list(groups.values())).astype(np.float32)

    features_dict = {
        "vector": unified,
        "groups": groups,
        "hog_img": hog_img,
        "lbp_img": lbp_img,
    }
    return features_dict, seg, prep_steps


def extract_features_for_dataset(filepaths, denoise_method="gaussian", use_haar_crop=True):
    """Extract feature matrix X (shape: N x D) for a list of image file paths."""
    vectors = []
    feature_slices = {}
    t0 = time.perf_counter()

    for i, path in enumerate(filepaths):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot open image: {path}")

        feat, _, _ = extract_features_single_image(
            img, denoise_method=denoise_method, use_haar_crop=use_haar_crop, visualize=False
        )
        vectors.append(feat["vector"])

        # Record start/end column for each feature group (used in Feature Ablation)
        if i == 0:
            col = 0
            for name, vec in feat["groups"].items():
                feature_slices[name] = (col, col + len(vec))
                col += len(vec)

        if (i + 1) % 500 == 0 or (i + 1) == len(filepaths):
            elapsed = time.perf_counter() - t0
            print(f"  Processed {i + 1}/{len(filepaths)} images ({elapsed:.1f}s)...")

    elapsed_sec = time.perf_counter() - t0
    avg_ms = (elapsed_sec / max(1, len(filepaths))) * 1000.0
    X = np.vstack(vectors).astype(np.float32)
    return X, feature_slices, avg_ms
