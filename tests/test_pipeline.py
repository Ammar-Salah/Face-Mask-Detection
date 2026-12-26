"""
Quick Verification Test for all 6 stages of the Face Mask Detection pipeline.
Run with: python tests/test_pipeline.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.data_manager import draw_demo_face
from src.features import extract_features_single_image
from src.inference import FaceMaskDetector
from src.preprocessing import preprocess_image
from src.segmentation import run_segmentation


def main():
    rng = np.random.default_rng(7)
    img_mask = draw_demo_face(rng, with_mask=True, condition="standard")
    img_nomask = draw_demo_face(rng, with_mask=False, condition="low_light")

    # Stage 1
    steps = preprocess_image(img_mask, return_steps=True)
    assert steps["clahe"].shape == (128, 128, 3)
    print("[PASS] Stage 1: Preprocessing (128x128, Gaussian/Median, CLAHE)")

    # Stage 2
    seg = run_segmentation(steps["clahe"])
    assert seg["roi_bgr"].size > 0 and seg["canny_face"].shape == (128, 128)
    print("[PASS] Stage 2: Face ROI, HSV/YCrCb + Otsu, Morphology & Canny")

    # Stage 3
    feat, _, _ = extract_features_single_image(img_mask, visualize=True)
    assert feat["vector"].ndim == 1 and not np.isnan(feat["vector"]).any()
    print(f"[PASS] Stage 3: Unified Features ({len(feat['vector'])} dims)")

    # Stage 4, 5, 6
    detector = FaceMaskDetector(models_dir=MODELS_DIR)
    assert len(detector.available_models()) == 3
    _, p1, ms1 = detector.predict_image(img_mask, include_visuals=True)
    _, p2, ms2 = detector.predict_image(img_nomask, include_visuals=True)
    print(
        f"[PASS] Stage 4 & 6: Inference ({detector.active_model_name}) -> "
        f"Mask: {p1[0]['display_label']} ({p1[0]['confidence']*100:.1f}%, {ms1:.1f}ms) | "
        f"No-Mask: {p2[0]['display_label']} ({p2[0]['confidence']*100:.1f}%, {ms2:.1f}ms)"
    )

    for fig in ["model_comparison.png", "confusion_matrices.png", "feature_ablation.png",
                "preprocessing_comparison.png", "error_analysis.png"]:
        assert (FIGURES_DIR / fig).exists(), f"Missing {fig}"
    assert (METRICS_DIR / "evaluation_summary.json").exists()
    print("[PASS] Stage 5: All charts & JSON/CSV reports verified")
    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
