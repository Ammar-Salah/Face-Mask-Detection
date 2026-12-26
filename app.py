"""
Stage 6 — Clean & Interactive Streamlit Web App for Face Mask Detection.

Tabs:
  1. Image Detection & Step-by-Step CV Pipeline Inspector
  2. Live Camera Snapshot
  3. Video Detection
  4. Evaluation & Benchmarks Dashboard
  5. Team & Project Info (6 Members)

Owner: Sohaila Gomaa Abdelhalim Kotb (ID: 412400279)
Run with: streamlit run app.py
"""

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, TEAM_MEMBERS
from src.inference import FaceMaskDetector

st.set_page_config(page_title="Face Mask Detection", page_icon="😷", layout="wide")


# --- Cached Helper Functions ---
@st.cache_resource
def load_detector():
    try:
        return FaceMaskDetector(models_dir=MODELS_DIR)
    except FileNotFoundError:
        return None


@st.cache_data
def load_summary():
    path = METRICS_DIR / "evaluation_summary.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def scale_uint8(arr):
    """Normalize a float visualization (like HOG or LBP) to 0..255 for display."""
    arr = arr.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)


def show_pipeline_steps(pred):
    """Display every classical CV stage visually for a single prediction."""
    prep, seg, feat = pred["prep"], pred["seg"], pred["feat"]
    if prep is None or seg is None or feat is None:
        return

    st.subheader("Step-by-Step Classical Computer Vision Pipeline")

    st.markdown("**Stage 1 — Preprocessing (128×128 → Denoise → CLAHE)**")
    c1, c2, c3, c4 = st.columns(4)
    c1.image(to_rgb(prep["resized"]), caption="Resized (128×128)", width="stretch")
    c2.image(to_rgb(prep["gaussian"]), caption="Gaussian Filter", width="stretch")
    c3.image(to_rgb(prep["median"]), caption="Median Filter", width="stretch")
    c4.image(to_rgb(prep["clahe"]), caption="CLAHE Contrast", width="stretch")

    st.markdown("**Stage 2 — Nose/Mouth ROI, HSV & YCrCb + Otsu, Morphology & Canny Edges**")
    roi_overlay = seg["face_bgr"].copy()
    rx, ry, rw, rh = seg["roi_bbox"]
    cv2.rectangle(roi_overlay, (rx, ry), (rx + rw, ry + rh), (0, 220, 255), 2)

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.image(to_rgb(roi_overlay), caption="Nose/Mouth ROI", width="stretch")
    s2.image(seg["skin_mask"], caption="HSV ∩ YCrCb Skin", width="stretch")
    s3.image(seg["otsu_mask"], caption="Otsu Threshold", width="stretch")
    s4.image(seg["morph_closed"], caption="Opening + Closing", width="stretch")
    s5.image(seg["canny_face"], caption="Canny Edges", width="stretch")

    st.markdown("**Stage 3 — Feature Extraction Visuals (HOG & LBP)**")
    f1, f2, f3 = st.columns([1, 1, 1.5])
    if feat["hog_img"] is not None:
        f1.image(scale_uint8(feat["hog_img"]), caption="HOG Gradients", width="stretch")
    if feat["lbp_img"] is not None:
        f2.image(scale_uint8(feat["lbp_img"]), caption="Uniform LBP Map", width="stretch")

    stats = seg["stats"]
    with f3:
        st.metric("Lower-Face Skin Ratio", f"{stats[0] * 100:.1f}%")
        st.metric("Morphological Mask Coverage", f"{stats[2] * 100:.1f}%")
        st.metric("Unified Feature Vector Length", f"{len(feat['vector'])} features")


# --- Main App ---
st.title("😷 Face Mask Detection System")
st.caption("Menoufia University | Faculty of Artificial Intelligence | Classical Computer Vision & Traditional ML")

detector = load_detector()
summary = load_summary()

if detector is None:
    st.error("No trained models found yet. Run `python run_pipeline.py --fast` first!")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    best_model = detector.metadata.get("best_model_name", "SVM")
    avail = detector.available_models()
    chosen_model = st.selectbox("ML Classifier", avail, index=avail.index(best_model) if best_model in avail else 0)
    detector.switch_model(chosen_model)

    denoise = st.radio("Denoising Filter", ["gaussian", "median"], horizontal=True)
    use_haar = st.checkbox("Detect Faces (Haar Cascade)", value=True)
    fallback_full = st.checkbox("Fallback to Full Image", value=True)
    show_steps = st.checkbox("Show CV Pipeline Steps", value=True)

# 5 Main Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🖼️ Image Detection",
    "📷 Live Camera",
    "🎬 Video Detection",
    "📈 Benchmarks & Results",
    "👥 Team (6 Members)",
])

# --- TAB 1: Image Detection ---
with tab1:
    uploaded = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp"])

    img_bgr = None
    if uploaded is not None:
        img_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if img_bgr is not None:
        annotated, preds, total_ms = detector.predict_image(
            img_bgr,
            detect_faces=use_haar,
            fallback_full=fallback_full,
            denoise_method=denoise,
            include_visuals=show_steps,
        )

        left, right = st.columns(2)
        left.image(to_rgb(img_bgr), caption="Original Image", width="stretch")
        right.image(to_rgb(annotated), caption=f"Prediction ({chosen_model} — {total_ms:.1f} ms)", width="stretch")

        for i, p in enumerate(preds, start=1):
            msg = f"Face #{i}: **{p['display_label']}** — Confidence: **{p['confidence']*100:.1f}%** ({p['ms']:.1f} ms)"
            if p["label"] == "with_mask":
                st.success("✅ " + msg)
            else:
                st.error("⚠️ " + msg)

        if show_steps and preds:
            st.divider()
            if len(preds) > 1:
                face_idx = st.selectbox(
                    "Choose a detected face to inspect:",
                    options=list(range(len(preds))),
                    format_func=lambda i: f"Face #{i + 1} — {preds[i]['display_label']} ({preds[i]['confidence']*100:.1f}%)",
                    key="image_face_selector",
                )
            else:
                face_idx = 0
            show_pipeline_steps(preds[face_idx])
    else:
        st.info("Upload a photo above to detect face masks and inspect every Computer Vision stage.")

# --- TAB 2: Live Camera ---
with tab2:
    st.subheader("📷 Live Camera Detection & Photo Capture")

    if "last_live_frame" not in st.session_state:
        st.session_state["last_live_frame"] = None
    if "captured_frame" not in st.session_state:
        st.session_state["captured_frame"] = None

    def _capture_current_frame():
        # Save the latest live frame and pause live stream to inspect it
        if st.session_state.get("last_live_frame") is not None:
            st.session_state["captured_frame"] = st.session_state["last_live_frame"].copy()
            st.session_state["live_cam_toggle"] = False

    def _clear_captured_frame():
        st.session_state["captured_frame"] = None

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.2, 1.0])
    run_live = ctrl1.toggle("🎥 Turn Camera ON (Live Detection)", value=False, key="live_cam_toggle")
    ctrl2.button("📸 Capture Photo", type="primary", on_click=_capture_current_frame)
    ctrl3.button("🗑️ Clear Photo", on_click=_clear_captured_frame)

    # Live video stream placeholders
    live_metrics = st.empty()
    live_frame_box = st.empty()

    if run_live:
        # Open default laptop webcam (CAP_DSHOW starts fast on Windows)
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Could not open webcam (camera index 0). Make sure no other app is using it.")
        else:
            try:
                while st.session_state.get("live_cam_toggle", False):
                    t0 = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        st.warning("Camera frame could not be read.")
                        break

                    frame = cv2.flip(frame, 1)  # Mirror view feels natural on webcams
                    st.session_state["last_live_frame"] = frame

                    ann, preds, ms = detector.predict_image(
                        frame,
                        detect_faces=True,
                        fallback_full=False,
                        denoise_method=denoise,
                        include_visuals=False,
                    )

                    fps = 1.0 / max(1e-4, time.perf_counter() - t0)
                    mask_n = sum(1 for p in preds if p["label"] == "with_mask")
                    nomask_n = len(preds) - mask_n

                    with live_metrics.container():
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Faces", len(preds))
                        m2.metric("With Mask", mask_n)
                        m3.metric("Without Mask", nomask_n)
                        m4.metric("Live Speed", f"{fps:.1f} FPS ({ms:.0f} ms)")

                    live_frame_box.image(to_rgb(ann), width="stretch")
            finally:
                cap.release()
    elif st.session_state["captured_frame"] is None:
        st.info("Toggle **Turn Camera ON** above for live detection, then click **📸 Capture Photo** anytime to freeze and inspect the full CV pipeline.")

    # Display captured photo & full pipeline breakdown
    if st.session_state["captured_frame"] is not None:
        st.divider()
        st.markdown("### 📸 Captured Photo Analysis")
        cap_bgr = st.session_state["captured_frame"]
        ann, preds, ms = detector.predict_image(
            cap_bgr,
            detect_faces=use_haar,
            fallback_full=fallback_full,
            denoise_method=denoise,
            include_visuals=show_steps,
        )

        c_left, c_right = st.columns(2)
        c_left.image(to_rgb(cap_bgr), caption="Captured Original", width="stretch")
        c_right.image(to_rgb(ann), caption=f"Detection ({chosen_model} — {ms:.1f} ms)", width="stretch")

        ok_enc, png_buf = cv2.imencode(".png", ann)
        if ok_enc:
            st.download_button(
                "⬇ Download Captured Result (PNG)",
                data=png_buf.tobytes(),
                file_name="captured_mask_detection.png",
                mime="image/png",
            )

        for i, p in enumerate(preds, start=1):
            (st.success if p["label"] == "with_mask" else st.error)(
                f"Face #{i}: {p['display_label']} ({p['confidence']*100:.1f}%)"
            )

        if show_steps and preds:
            st.divider()
            if len(preds) > 1:
                cam_face_idx = st.selectbox(
                    "Choose a detected face to inspect:",
                    options=list(range(len(preds))),
                    format_func=lambda i: f"Face #{i + 1} — {preds[i]['display_label']} ({preds[i]['confidence']*100:.1f}%)",
                    key="live_capture_face_selector",
                )
            else:
                cam_face_idx = 0
            show_pipeline_steps(preds[cam_face_idx])

# --- TAB 3: Video Detection ---
with tab3:
    st.subheader("🎬 Video Mask Detection")
    v_file = st.file_uploader("Upload Video (MP4 / AVI / MOV)", type=["mp4", "avi", "mov"])
    frame_skip = st.slider("Process every N-th frame", 1, 8, 2)

    if v_file is not None and st.button("▶ Run Video Detection", type="primary"):
        with st.spinner("Processing video frames..."):
            with tempfile.TemporaryDirectory() as tmp:
                in_p = Path(tmp) / v_file.name
                out_p = Path(tmp) / "output.mp4"
                in_p.write_bytes(v_file.read())
                stats = detector.process_video(in_p, out_p, frame_skip=frame_skip)
                out_bytes = out_p.read_bytes()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames Processed", stats["processed_frames"])
        c2.metric("With Mask", stats["with_mask"])
        c3.metric("Without Mask", stats["without_mask"])
        c4.metric("Speed", f"{stats['avg_ms']} ms/frame ({stats['fps']} FPS)")
        st.download_button("⬇ Download Annotated Video", out_bytes, "mask_detection_output.mp4", "video/mp4")

# --- TAB 4: Benchmarks & Results ---
with tab4:
    if summary is None:
        st.warning("Run `python run_pipeline.py` to generate evaluation results.")
    else:
        best_m = summary["best_model_name"]
        best_r = summary["test_results"][best_m]

        st.subheader(f"Held-Out Test Results — Best Classifier: {best_m}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{best_r['accuracy']*100:.2f}%", "Goal ≥ 90%")
        k2.metric("Test F1-Score", f"{best_r['f1_score']:.4f}", "Goal ≥ 0.90")
        k3.metric("Precision / Recall", f"{best_r['precision']*100:.1f}% / {best_r['recall']*100:.1f}%")
        k4.metric("Speed per Image", f"{best_r['total_ms_per_image']} ms")

        comp_csv = METRICS_DIR / "model_comparison.csv"
        if comp_csv.exists():
            st.markdown("#### 1. Model Comparison (SVM vs. Random Forest vs. K-NN)")
            st.dataframe(pd.read_csv(comp_csv), width="stretch", hide_index=True)

        for title, fname in [
            ("2. Model Comparison Chart", "model_comparison.png"),
            ("3. Confusion Matrices", "confusion_matrices.png"),
            ("4. Feature Comparison (HOG vs. LBP vs. GLCM vs. Color vs. Combined)", "feature_ablation.png"),
            ("5. Before vs. After Preprocessing & Segmentation", "preprocessing_comparison.png"),
            ("6. Error & Challenging Cases Analysis", "error_analysis.png"),
        ]:
            img_path = FIGURES_DIR / fname
            if img_path.exists():
                st.markdown(f"#### {title}")
                st.image(str(img_path), width="stretch")

# --- TAB 5: Team ---
with tab5:
    st.subheader("Menoufia University — Faculty of AI — Project Team")
    st.dataframe(pd.DataFrame(TEAM_MEMBERS), width="stretch", hide_index=True)
