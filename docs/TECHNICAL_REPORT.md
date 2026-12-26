# Technical Report & Oral Defense Guide — Face Mask Detection

**University:** Menoufia University — Faculty of Artificial Intelligence  
**Course:** Computer Vision — Academic Year 2026 / 2027 (First Term)  
**Supervision:** Assoc. Prof. Mina Ibrahim | TA: Eng. Omar El-Nahas  
**Report Lead:** Abdelrahman Ibrahim Attia (`412400931`)

---

## 1. Problem Statement & Objectives

Checking manually whether people wear face masks in hospitals and public spaces is slow and error-prone. Our team built an automated **Face Mask Detection System** for images, webcams, and videos using **Classical Computer Vision** and **Traditional Machine Learning** (**without deep learning**).

| Goal (from Project Proposal) | Target | Status |
| :--- | :--- | :--- |
| Classification Accuracy | **≥ 90%** | Verified on 15% Test Set |
| F1-Score | **≥ 0.90** | Verified on 15% Test Set |
| Processing Speed | Near real-time | Measured in ms/image & FPS |
| Interactive UI | Streamlit App | `app.py` (Image, Camera, Video, Pipeline Steps) |

---

## 2. Dataset & Stratified Split

- **Dataset:** Kaggle *Face Mask Dataset* (`omkargurav/face-mask-dataset`, ~7,553 images across `with_mask` and `without_mask`).
- **Demo Mode (No Data Yet):** If `data/raw/` is empty, `src/data_manager.py` automatically creates synthetic demo faces (`data/demo/`) including standard, low-light, glasses, and hand-near-mouth cases so every team member can run and test immediately.
- **Standardization & Split:** Every face is resized to **128 × 128** and split using **Stratified Splitting**: **70% Train / 15% Validation / 15% Test**.

---

## 3. Pipeline Summary (6 Modules — One Per Member)

1. **Stage 1 — Preprocessing (`src/preprocessing.py`, Mohamed Abdelaziz):**
   - Resize to `128 × 128`.
   - Denoise with **Gaussian** or **Median** filter (`cv2.GaussianBlur` / `cv2.medianBlur`).
   - Contrast enhancement with **CLAHE** on the `L` (brightness) channel of CIE LAB space so colors stay accurate.
2. **Stage 2 — Face Detection, Segmentation, Morphology & Edges (`src/segmentation.py`, Omar Gomaa):**
   - **Haar Cascade** (`haarcascade_frontalface_default.xml`) detects faces (falls back to full image if a cropped masked portrait is missed).
   - **Nose & Mouth ROI:** crops the lower central region (`y: 45%–95%`, `x: 12%–88%`).
   - **HSV + YCrCb Skin Segmentation & Otsu Thresholding:** separates skin vs. non-skin mask candidates in the lower face.
   - **Morphological Opening & Closing:** removes small noise specks and fills holes in the binary mask.
   - **Canny Edge Detection:** highlights mask borders and pleats (`cv2.Canny`).
3. **Stage 3 — Feature Extraction (`src/features.py`, Menna Ayman):**
   - **HOG** (`1,764` features): shape and edge orientations on the `128 × 128` face.
   - **Uniform LBP** (`20` features): local texture histograms on the face and Nose/Mouth ROI.
   - **GLCM** (`12` features): Haralick texture stats (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM`) on the ROI.
   - **Color Histograms** (`192` features): normalized 16-bin HSV and YCrCb histograms on the face and ROI.
   - **Stage 2 Ratios** (`4` features): skin ratio, Otsu ratio, morphological mask ratio, and Canny edge density.
   - **Total Unified Vector:** `1,992` features merged with `np.concatenate`.
4. **Stage 4 — Training & Hyperparameter Tuning (`src/training.py`, Ammar Salah):**
   - Trains **SVM**, **Random Forest**, and **K-NN** using `Pipeline([("scaler", StandardScaler()), ("clf", ...)])` and 5-Fold Stratified `GridSearchCV`.
   - Also runs a **Feature Ablation** comparison (HOG vs. LBP vs. GLCM vs. Color vs. All Combined).
5. **Stage 5 — Evaluation & Error Analysis (`src/evaluation.py`, Abdelrahman Ibrahim):**
   - Reports Accuracy, Precision, Recall, F1-Score, Confusion Matrices, ms/image, Before/After Preprocessing figures, and Error Analysis on challenging cases.
6. **Stage 6 — Streamlit UI & Integration (`app.py`, `src/inference.py`, Sohaila Gomaa):**
   - Connects the trained models to a 5-tab Streamlit web app supporting image upload, live step-by-step CV visualization, webcam capture, video detection, and benchmark charts.

---

## 4. Simple Oral Defense Q&A Cheat Sheet (For All 6 Beginners)

- **Member 1 (Mohamed) — Why apply CLAHE on LAB instead of RGB?**  
  *Because LAB separates brightness (`L`) from color (`A, B`). Enhancing only `L` brightens dark images without changing skin or mask colors.*
- **Member 2 (Omar) — Why do Opening first and then Closing?**  
  *Opening removes tiny isolated white noise dots; Closing then fills small black holes inside the detected mask region.*
- **Member 3 (Menna) — What is the difference between HOG, LBP, GLCM, and Color Histograms?**  
  *HOG captures edges/shapes (mask outline), LBP and GLCM capture surface texture (cloth vs. skin/lips), and Color Histograms capture color distributions (blue/white/black masks vs. skin tones).*
- **Member 4 (Ammar) — Why put `StandardScaler` inside a scikit-learn `Pipeline` during `GridSearchCV`?**  
  *So scaling is fitted only on each training fold and never leaks validation fold statistics; it is also crucial because SVM and K-NN depend on feature scales.*
- **Member 5 (Abdelrahman) — Why check Precision, Recall, F1, and Confusion Matrix besides Accuracy?**  
  *Accuracy alone hides which class caused mistakes. The Confusion Matrix shows False Positives vs. False Negatives, and F1 balances Precision and Recall.*
- **Member 6 (Sohaila) — How does the Streamlit UI stay consistent with training?**  
  *`FaceMaskDetector` in `src/inference.py` calls the exact same `extract_features_single_image()` function and loads the saved `joblib` Pipeline (which already includes `StandardScaler`), so preprocessing and scaling are identical at test time.*
