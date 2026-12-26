"""
Stage 2 — Face Detection, Nose/Mouth ROI, Color Segmentation (HSV & YCrCb + Otsu),
Morphological Operations (Opening & Closing), and Canny Edge Detection.

Owner: Omar Gomaa Omar Radwan (ID: 412400405)
"""

import cv2
import numpy as np

from src.config import ROI_X_END, ROI_X_START, ROI_Y_END, ROI_Y_START

# Load OpenCV's built-in Haar Cascade face detector once
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _has_upper_face_skin(face_crop_bgr, min_skin_ratio=0.08):
    """
    Quick classical CV sanity check: even when wearing a mask, a real face
    shows skin in its upper half (forehead & around the eyes).
    False Haar boxes on hair or patterned shirts usually fail this check.
    """
    h = face_crop_bgr.shape[0]
    upper_half = face_crop_bgr[: max(1, h // 2), :]
    ycrcb = cv2.cvtColor(upper_half, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([35, 133, 77]), np.array([245, 173, 127]))
    skin_ratio = np.count_nonzero(skin) / float(skin.size)
    return skin_ratio >= min_skin_ratio


def detect_faces_haar(
    image_bgr, scale_factor=1.15, min_neighbors=7, min_size=None, filter_false_positives=True
):
    """
    Detect faces in an image using OpenCV Haar Cascade.
    Uses a stricter `min_neighbors`, proportional `min_size`, and an upper-face
    YCrCb skin check to reject false positives on hair and patterned clothes.
    """
    h, w = image_bgr.shape[:2]
    if min_size is None:
        side = max(55, min(h, w) // 8)
        min_size = (side, side)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )

    valid_boxes = []
    for (x, y, bw, bh) in faces:
        box = (int(x), int(y), int(bw), int(bh))
        if filter_false_positives:
            crop = image_bgr[box[1] : box[1] + box[3], box[0] : box[0] + box[2]]
            if not _has_upper_face_skin(crop):
                continue
        valid_boxes.append(box)

    # Remove tiny stray boxes (< 15% of the area of the largest detected face)
    if filter_false_positives and len(valid_boxes) > 1:
        max_area = max(bw * bh for (_, _, bw, bh) in valid_boxes)
        valid_boxes = [b for b in valid_boxes if (b[2] * b[3]) >= 0.15 * max_area]

    return valid_boxes


def crop_face_or_full(image_bgr):
    """
    Try to detect and crop the largest face using Haar Cascade.
    If Haar misses (common when a mask covers the lower face in cropped dataset images),
    keep the full image so no training/test image is lost.
    """
    h, w = image_bgr.shape[:2]

    # Downscale very large photos before Haar detection to keep training fast
    scale = 1.0
    if max(h, w) > 256:
        scale = 256.0 / max(h, w)
        small = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = image_bgr

    sh, sw = small.shape[:2]
    faces = detect_faces_haar(
        small,
        scale_factor=1.2,
        min_neighbors=4,
        min_size=(max(30, sw // 4), max(30, sh // 4)),
    )
    if len(faces) > 0:
        # Pick the biggest detected face and scale coordinates back to original size
        x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        x, y, fw, fh = int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)
        return image_bgr[y : y + fh, x : x + fw], True, (x, y, fw, fh)

    return image_bgr, False, (0, 0, w, h)


def crop_nose_mouth_roi(face_bgr):
    """Crop the lower central part of the face (Nose & Mouth region where masks sit)."""
    h, w = face_bgr.shape[:2]
    y1, y2 = int(h * ROI_Y_START), int(h * ROI_Y_END)
    x1, x2 = int(w * ROI_X_START), int(w * ROI_X_END)
    roi = face_bgr[y1:y2, x1:x2]
    return roi, (x1, y1, x2 - x1, y2 - y1)


def segment_skin_and_otsu(roi_bgr):
    """
    Color segmentation in HSV and YCrCb + Otsu automatic thresholding:
      - HSV skin mask
      - YCrCb skin mask (robust to lighting changes)
      - Combined skin mask (HSV AND YCrCb)
      - Otsu binary threshold on grayscale ROI
      - Non-skin mask candidate (regions in lower face that are NOT skin)
    """
    # 1. HSV color space skin thresholds
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    skin_hsv_low = cv2.inRange(hsv, np.array([0, 30, 45]), np.array([25, 225, 255]))
    skin_hsv_high = cv2.inRange(hsv, np.array([162, 30, 45]), np.array([179, 225, 255]))
    skin_hsv = cv2.bitwise_or(skin_hsv_low, skin_hsv_high)

    # 2. YCrCb color space skin thresholds
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    skin_ycrcb = cv2.inRange(ycrcb, np.array([35, 133, 77]), np.array([245, 173, 127]))

    # 3. Combine HSV and YCrCb skin masks
    skin_mask = cv2.bitwise_and(skin_hsv, skin_ycrcb)

    # 4. Otsu thresholding on grayscale ROI
    gray_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur_roi = cv2.GaussianBlur(gray_roi, (5, 5), 0)
    _, otsu_mask = cv2.threshold(blur_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5. Non-skin area in Nose/Mouth ROI is our mask candidate
    mask_candidate = cv2.bitwise_not(skin_mask)
    return skin_hsv, skin_ycrcb, skin_mask, otsu_mask, mask_candidate


def apply_morphology(binary_mask, kernel_size=5):
    """
    Clean up a binary mask using Morphological Operations:
      - Opening  (removes small white noise dots)
      - Closing  (fills small black holes inside the mask region)
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return opened, closed


def detect_edges_canny(image_bgr, low_thresh=50, high_thresh=150):
    """Find object and mask boundaries using the Canny edge detector."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low_thresh, high_thresh)


def run_segmentation(face_bgr, haar_detected=False):
    """Run all Stage 2 steps on a 128x128 preprocessed face and return a dictionary."""
    roi_bgr, roi_bbox = crop_nose_mouth_roi(face_bgr)
    skin_hsv, skin_ycrcb, skin_mask, otsu_mask, mask_raw = segment_skin_and_otsu(roi_bgr)
    opened, closed = apply_morphology(mask_raw)
    canny_face = detect_edges_canny(face_bgr)
    canny_roi = detect_edges_canny(roi_bgr)

    # 4 simple numerical summary ratios from Stage 2
    total_roi_pixels = float(roi_bgr.shape[0] * roi_bgr.shape[1])
    stats = np.array([
        np.count_nonzero(skin_mask) / total_roi_pixels,   # Skin percentage in lower face
        np.count_nonzero(otsu_mask) / total_roi_pixels,   # Otsu foreground percentage
        np.count_nonzero(closed) / total_roi_pixels,      # Morphological mask coverage
        np.count_nonzero(canny_roi) / total_roi_pixels,   # Edge density in lower face
    ], dtype=np.float32)

    return {
        "face_bgr": face_bgr,
        "roi_bgr": roi_bgr,
        "roi_bbox": roi_bbox,
        "haar_detected": haar_detected,
        "skin_mask": skin_mask,
        "otsu_mask": otsu_mask,
        "morph_opened": opened,
        "morph_closed": closed,
        "canny_face": canny_face,
        "canny_roi": canny_roi,
        "stats": stats,
    }
