"""
Stage 1 (Part A) — Dataset Loading, Stratified Split (70/15/15), and
Simple Demo Dataset Generator (used when Kaggle data is not downloaded yet).

Owner: Mohamed Abdelaziz Mohamed Abdelfattah (ID: 412400601)
"""

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEMO_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    SPLITS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_folders(root_dir):
    """
    Search inside `root_dir` for the two class folders: `with_mask` and `without_mask`.
    Returns a dictionary {"with_mask": Path, "without_mask": Path} or None.
    """
    if not root_dir.exists():
        return None

    found = {}
    for folder in [root_dir] + list(root_dir.rglob("*")):
        if folder.is_dir() and folder.name.lower() in CLASS_TO_IDX:
            images = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
            if len(images) > 0:
                found[folder.name.lower()] = folder

    if "with_mask" in found and "without_mask" in found:
        return found
    return None


def load_dataset_table(dataset_root, max_per_class=None):
    """Read all image paths and labels into a clean pandas DataFrame."""
    folders = find_dataset_folders(dataset_root)
    if folders is None:
        raise FileNotFoundError(f"Could not find 'with_mask' and 'without_mask' inside {dataset_root}")

    rows = []
    for class_name in CLASS_NAMES:
        img_files = sorted(
            f for f in folders[class_name].iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if max_per_class is not None:
            img_files = img_files[:max_per_class]

        for img_path in img_files:
            # Tag special conditions (useful for Error Analysis)
            name = img_path.stem.lower()
            if "lowlight" in name or "low_light" in name:
                condition = "low_light"
            elif "glasses" in name:
                condition = "glasses"
            elif "hand" in name:
                condition = "hand_occlusion"
            else:
                condition = "standard"

            rows.append({
                "filepath": str(img_path.resolve()),
                "class_name": class_name,
                "label": CLASS_TO_IDX[class_name],
                "condition": condition,
            })

    return pd.DataFrame(rows)


def split_dataset_stratified(df):
    """
    Split dataset into 70% Train, 15% Validation, and 15% Test.
    Stratified splitting keeps the same mask/no-mask ratio in every split.
    """
    # Step 1: Split 70% Train vs 30% Temp
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - TRAIN_RATIO),
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    # Step 2: Split the 30% Temp equally into 15% Validation and 15% Test
    test_fraction_of_temp = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_fraction_of_temp,
        stratify=temp_df["label"],
        random_state=RANDOM_STATE,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    all_splits = pd.concat([train_df, val_df, test_df], ignore_index=True)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    all_splits.to_csv(SPLITS_DIR / "dataset_splits.csv", index=False)
    return all_splits


def get_dataset_source(use_demo=False, demo_samples_per_class=250):
    """
    Automatically pick the real Kaggle dataset if it exists in `data/raw/`.
    Otherwise, generate the simple demo dataset in `data/demo/` so the
    project runs immediately without waiting for data.
    """
    if not use_demo and find_dataset_folders(RAW_DATA_DIR) is not None:
        return RAW_DATA_DIR, "kaggle"

    if find_dataset_folders(DEMO_DATA_DIR) is None:
        generate_demo_dataset(DEMO_DATA_DIR, samples_per_class=demo_samples_per_class)
    return DEMO_DATA_DIR, "demo"


# ---------------------------------------------------------------------------
# Simple Synthetic Demo Generator (using basic OpenCV drawing functions)
# ---------------------------------------------------------------------------
def draw_demo_face(rng, with_mask=True, condition="standard", size=160):
    """Draw a simple synthetic face image with optional mask, low light, glasses, or hand."""
    # 1. Plain noisy background
    bg_color = rng.integers(50, 210, size=3)
    img = np.full((size, size, 3), bg_color, dtype=np.uint8)

    cx = size // 2 + int(rng.integers(-8, 9))
    cy = size // 2 + int(rng.integers(-6, 7))
    rx, ry = int(size * 0.29), int(size * 0.37)

    # 2. Pick a random skin color (BGR format)
    skin_tones = [(170, 198, 235), (130, 168, 215), (95, 132, 180), (65, 98, 145)]
    skin = skin_tones[int(rng.integers(0, len(skin_tones)))]
    hair = (35, 40, 50)

    # 3. Draw face oval, hair, eyes, nose, and mouth
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, skin, -1)
    cv2.ellipse(img, (cx, cy - int(ry * 0.22)), (rx, int(ry * 0.8)), 0, 185, 355, hair, -1)

    eye_y = cy - int(ry * 0.15)
    eye_dx = int(rx * 0.40)
    for side in (-1, 1):
        cv2.circle(img, (cx + side * eye_dx, eye_y), 7, (240, 240, 240), -1)
        cv2.circle(img, (cx + side * eye_dx, eye_y), 3, (30, 30, 35), -1)

    # Nose & mouth
    cv2.line(img, (cx, eye_y + 10), (cx, cy + 12), (90, 100, 130), 2)
    mouth_y = cy + int(ry * 0.48)
    cv2.ellipse(img, (cx, mouth_y), (16, 5), 0, 0, 360, (70, 75, 185), -1)

    # 4. Draw mask covering nose & mouth if `with_mask=True`
    if with_mask:
        mask_colors = [(225, 190, 120), (235, 235, 235), (50, 50, 55), (165, 205, 165)]
        mask_color = mask_colors[int(rng.integers(0, len(mask_colors)))]
        border = tuple(max(10, c - 40) for c in mask_color)

        top_y = cy + 2
        bot_y = cy + int(ry * 0.88)
        half_w = int(rx * 0.90)
        cv2.rectangle(img, (cx - half_w, top_y), (cx + half_w, bot_y), mask_color, -1)
        cv2.rectangle(img, (cx - half_w, top_y), (cx + half_w, bot_y), border, 2)
        # Mask horizontal pleats
        for frac in (0.33, 0.66):
            py = int(top_y + (bot_y - top_y) * frac)
            cv2.line(img, (cx - half_w + 4, py), (cx + half_w - 4, py), border, 1)

    # 5. Add challenging test cases mentioned in the proposal
    if condition == "glasses":
        cv2.circle(img, (cx - eye_dx, eye_y), 12, (25, 25, 30), 2)
        cv2.circle(img, (cx + eye_dx, eye_y), 12, (25, 25, 30), 2)
        cv2.line(img, (cx - eye_dx + 12, eye_y), (cx + eye_dx - 12, eye_y), (25, 25, 30), 2)

    if condition == "hand_occlusion" and not with_mask:
        # A skin-colored oval near the mouth simulating a hand
        cv2.ellipse(img, (cx + 5, mouth_y + 4), (20, 12), 10, 0, 360, skin, -1)
        cv2.ellipse(img, (cx + 5, mouth_y + 4), (20, 12), 10, 0, 360, (80, 90, 110), 1)

    # 6. Brightness & camera noise
    if condition == "low_light":
        img = (img.astype(np.float32) * 0.40).astype(np.uint8)

    noise = rng.normal(0, 10, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def generate_demo_dataset(output_dir=DEMO_DATA_DIR, samples_per_class=250):
    """Create a balanced synthetic dataset inside `data/demo/`."""
    rng = np.random.default_rng(RANDOM_STATE)
    for class_name in CLASS_NAMES:
        cls_dir = output_dir / class_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        with_mask = (class_name == "with_mask")

        for i in range(samples_per_class):
            r = rng.random()
            if r < 0.15:
                cond = "low_light"
            elif r < 0.30:
                cond = "glasses"
            elif (not with_mask) and r < 0.40:
                cond = "hand_occlusion"
            else:
                cond = "standard"

            img = draw_demo_face(rng, with_mask=with_mask, condition=cond)
            cv2.imwrite(str(cls_dir / f"{class_name}_{i:04d}_{cond}.jpg"), img)
    return output_dir
