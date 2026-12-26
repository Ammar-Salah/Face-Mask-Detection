"""
Stage 6 — System Integration & Prediction Engine for Images, Webcam, and Video.

Owner: Sohaila Gomaa Abdelhalim Kotb (ID: 412400279)
"""

import time
import cv2
import numpy as np

from src.config import CLASS_LABELS, IDX_TO_CLASS, MODELS_DIR
from src.features import extract_features_single_image
from src.segmentation import detect_faces_haar
from src.training import load_saved_model


class FaceMaskDetector:
    """Combines Haar Cascade face detection with our trained classical ML classifier."""

    def __init__(self, model_name=None, models_dir=MODELS_DIR):
        self.models_dir = models_dir
        self.model, self.metadata = load_saved_model(model_name, models_dir)
        self.active_model_name = model_name or self.metadata.get("best_model_name", "SVM")

    def available_models(self):
        mapping = {
            "SVM": "svm_model.joblib",
            "Random Forest": "random_forest_model.joblib",
            "K-NN": "knn_model.joblib",
        }
        return [name for name, fname in mapping.items() if (self.models_dir / fname).exists()]

    def switch_model(self, model_name):
        """Switch live between SVM, Random Forest, and K-NN."""
        self.model, _ = load_saved_model(model_name, self.models_dir)
        self.active_model_name = model_name

    def _classify_face(self, crop_bgr, bbox, haar_found, denoise_method="gaussian", include_visuals=False):
        """Run Stages 1 -> 2 -> 3 -> ML Model on one face crop."""
        t0 = time.perf_counter()
        feat, seg, prep = extract_features_single_image(
            crop_bgr,
            denoise_method=denoise_method,
            use_haar_crop=False,
            visualize=include_visuals,
        )

        X = feat["vector"].reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
        else:
            pred_idx = int(self.model.predict(X)[0])
            confidence = 1.0

        label = IDX_TO_CLASS[pred_idx]
        ms = (time.perf_counter() - t0) * 1000.0

        return {
            "bbox": bbox,
            "label": label,
            "display_label": CLASS_LABELS[label],
            "confidence": confidence,
            "haar_detected": haar_found,
            "ms": ms,
            "prep": prep if include_visuals else None,
            "seg": seg if include_visuals else None,
            "feat": feat if include_visuals else None,
        }

    @staticmethod
    def draw_boxes(image_bgr, predictions):
        """Draw Green box for 'With Mask' and Red box for 'Without Mask'."""
        output = image_bgr.copy()
        multi = len(predictions) > 1
        for i, p in enumerate(predictions, start=1):
            x, y, w, h = p["bbox"]
            color = (60, 195, 50) if p["label"] == "with_mask" else (50, 50, 230)  # Green / Red (BGR)
            prefix = f"#{i} " if multi else ""
            text = f"{prefix}{p['display_label']} ({p['confidence']*100:.1f}%)"

            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            label_y = max(24, y - 8)
            cv2.putText(output, text, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return output

    def predict_image(
        self,
        image_bgr,
        detect_faces=True,
        fallback_full=True,
        denoise_method="gaussian",
        include_visuals=False,
    ):
        """Detect faces (if enabled) and classify each as With Mask / Without Mask."""
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        predictions = []

        boxes = detect_faces_haar(image_bgr) if detect_faces else []
        boxes = sorted(boxes, key=lambda b: b[0])  # Order faces left-to-right (#1, #2, ...)

        if len(boxes) > 0:
            for (x, y, bw, bh) in boxes:
                crop = image_bgr[y : y + bh, x : x + bw]
                predictions.append(
                    self._classify_face(crop, (x, y, bw, bh), True, denoise_method, include_visuals)
                )
        elif fallback_full:
            predictions.append(
                self._classify_face(image_bgr, (0, 0, w, h), False, denoise_method, include_visuals)
            )

        annotated = self.draw_boxes(image_bgr, predictions)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return annotated, predictions, total_ms

    def process_video(self, input_path, output_path, frame_skip=2, max_frames=180):
        """Process a video file frame-by-frame and save an annotated MP4."""
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps / frame_skip, (width, height))

        frame_idx = 0
        processed = 0
        mask_count = 0
        nomask_count = 0
        total_ms = 0.0

        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            annotated, preds, ms = self.predict_image(frame, detect_faces=True, fallback_full=False)
            total_ms += ms
            for p in preds:
                if p["label"] == "with_mask":
                    mask_count += 1
                else:
                    nomask_count += 1

            writer.write(annotated)
            processed += 1
            frame_idx += 1

        cap.release()
        writer.release()

        avg_ms = total_ms / max(1, processed)
        return {
            "processed_frames": processed,
            "with_mask": mask_count,
            "without_mask": nomask_count,
            "avg_ms": round(avg_ms, 1),
            "fps": round(1000.0 / max(avg_ms, 0.1), 1),
        }
