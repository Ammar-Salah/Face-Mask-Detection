"""
Simple Live Webcam Demo using OpenCV + Haar Cascade + Classical ML.
Controls: [1] SVM | [2] Random Forest | [3] K-NN | [q] Quit

Usage:
  python scripts/webcam_demo.py
"""

import sys
import time
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference import FaceMaskDetector


def main():
    detector = FaceMaskDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam (index 0).")
        return

    print("Live webcam started! Press [1] SVM, [2] Random Forest, [3] K-NN, [q] Quit.")
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break

        annotated, preds, ms = detector.predict_image(frame, detect_faces=True, fallback_full=False)
        fps = 1.0 / max(1e-4, time.perf_counter() - t0)

        hud = f"Model: {detector.active_model_name} | Faces: {len(preds)} | {fps:.1f} FPS | [1/2/3] Switch [q] Quit"
        cv2.putText(annotated, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        cv2.imshow("Face Mask Detection", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("1"):
            detector.switch_model("SVM")
        elif key == ord("2"):
            detector.switch_model("Random Forest")
        elif key == ord("3"):
            detector.switch_model("K-NN")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
