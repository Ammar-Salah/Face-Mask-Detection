# 😷 Face Mask Detection System (Classical Computer Vision & ML)

> **Menoufia University — Faculty of Artificial Intelligence — Machine Intelligence Program**  
> **Course:** Computer Vision | **Academic Year:** 2026 / 2027 (First Term)  
> **Supervision:** Assoc. Prof. Mina Ibrahim | TA: Eng. Omar El-Nahas

An end-to-end, modular **Face Mask Detection System** for images, videos, and live webcams built strictly with **Classical Computer Vision** and **Traditional Machine Learning** — **no deep learning models**.

---

## ✨ Key Highlights

- **100% Aligned with the Official Project Proposal**:
  - **Stage 1 (Preprocessing):** 128×128 resize, Gaussian & Median denoising, CLAHE contrast enhancement (CIE LAB L-channel), and Stratified **70% / 15% / 15%** train/val/test split.
  - **Stage 2 (Detection & Segmentation):** Haar Cascade face detection (with eye-pair geometric fallback + IoU NMS), Nose & Mouth ROI extraction, HSV & YCrCb skin segmentation + Otsu thresholding, Morphological Opening & Closing, and Adaptive Canny Edge Detection.
  - **Stage 3 (Feature Extraction):** Unified feature vector merging **HOG**, **Uniform LBP**, **GLCM (Haralick)**, **HSV/YCrCb Color Histograms**, and Stage 2 segmentation/edge descriptors — plus a full **Feature Ablation Study**.
  - **Stage 4 (Classical ML + GridSearchCV):** 5-Fold Stratified Cross-Validation comparing **SVM**, **Random Forest**, and **K-NN** inside leakage-free `StandardScaler` pipelines.
  - **Stage 5 (Evaluation & Error Analysis):** Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrices, per-image latency (ms/img & FPS), Before/After Preprocessing figures, and Automated Error Analysis (low light, glasses, hand-near-mouth).
  - **Stage 6 (Streamlit UI & Webcam):** Interactive web app (`app.py`) with Image Detection, Step-by-Step CV Pipeline Inspector, Webcam Snapshot, Video Processing, Live Model Switcher, and Evaluation Dashboard — plus a real-time desktop OpenCV webcam demo (`scripts/webcam_demo.py`).
- **Works Immediately Without Data**: Includes a built-in realistic synthetic demo dataset generator (`data/demo/`) so you can train, evaluate, and demo right away, and seamlessly switches to the real ~7,553-image **Kaggle Face Mask Dataset** the moment you place it in `data/raw/`.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (Instant Demo Mode OR Real Kaggle Data)
```bash
# Auto-detects Kaggle dataset in data/raw/; if absent, generates & runs on Demo data:
python run_pipeline.py --fast
```
*(Omit `--fast` when training final production models on the Kaggle dataset for the full hyperparameter search grid.)*

### 3. Launch the Interactive Streamlit Web App
```bash
streamlit run app.py
```

### 4. (Optional) Live Desktop Webcam Demo (Great for Oral Defense!)
```bash
python scripts/webcam_demo.py
```
Press `1` (SVM), `2` (Random Forest), `3` (K-NN), or `q` (Quit).

---

## 📦 Switching to the Real Kaggle Face Mask Dataset (~7,553 Images)

When you are ready to train on the real Kaggle dataset (`omkargurav/face-mask-dataset`):

1. **Manual option:**
   - Download from: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
   - Extract the ZIP into `data/raw/` (any folder structure containing `with_mask/` and `without_mask/` is auto-detected).
2. **Retrain everything with one command:**
   ```bash
   python run_pipeline.py
   ```
   All models in `models/`, figures in `outputs/figures/`, metrics in `outputs/metrics/`, and the Streamlit dashboard will update automatically!

---

## 🗂️ Project Structure & Team Ownership (6 Members)

```text
CV_Project/
├── app.py                                      # Member 6: Streamlit Interactive Web App
├── run_pipeline.py                             # End-to-End Training, Ablation & Evaluation CLI
├── requirements.txt                            # Python Dependencies
├── src/
│   ├── config.py                               # Member 4: Central Config, Paths & Team Metadata
│   ├── data_manager.py                         # Member 1: Kaggle Loader, 70/15/15 Split & Demo Generator
│   ├── preprocessing.py                        # Member 1: Resize (128x128), Gaussian/Median, CLAHE
│   ├── segmentation.py                         # Member 2: Haar Cascade, ROI, HSV/YCrCb+Otsu, Morphology, Canny
│   ├── features.py                             # Member 3: HOG, LBP, GLCM, Color Histograms & Unified Vector
│   ├── training.py                             # Member 4: GridSearchCV (SVM, Random Forest, K-NN) & Ablation
│   ├── evaluation.py                           # Member 5: Metrics, Confusion Matrix, ROC, Figures & Error Analysis
│   └── inference.py                            # Member 6: Image/Video Inference Engine & Live Model Switching
├── scripts/
│   └── webcam_demo.py                          # Real-Time OpenCV Webcam Demo
├── notebooks/
│   └── Face_Mask_Detection_Pipeline.ipynb      # Jupyter / Google Colab Walkthrough Notebook
├── docs/
│   └── TECHNICAL_REPORT.md                     # Technical Report & Oral Defense Q&A Guide (All 6 Members)
├── data/                                       # Dataset (`raw/` or `demo/`) + `splits/dataset_splits.csv`
├── models/                                     # Saved Classifiers (`best_model.joblib`, SVM, RF, K-NN, metadata)
└── outputs/                                    # Publication-Ready Figures & CSV/JSON Evaluation Reports
```

| # | Team Member | Academic ID | Role | Owned Modules |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Mohamed Abdelaziz Mohamed Abdelfattah** | `412400601` | Data Preparation & Preprocessing | `src/data_manager.py`, `src/preprocessing.py` |
| 2 | **Omar Gomaa Omar Radwan** | `412400405` | Face Detection, Segmentation, Morphology & Edges | `src/segmentation.py` |
| 3 | **Menna Ayman Gamil Mahmoud** | `412400740` | Feature Extraction (HOG, LBP, GLCM, Color) | `src/features.py` |
| 4 | **Ammar Salah Ahmed Saleh** *(Leader)* | `412400394` | Model Training & Hyperparameter Tuning | `src/training.py`, `src/config.py` |
| 5 | **Abdelrahman Ibrahim Attia** | `412400931` | Evaluation, Testing & Technical Documentation | `src/evaluation.py`, `docs/TECHNICAL_REPORT.md` |
| 6 | **Sohaila Gomaa Abdelhalim Kotb** | `412400279` | Streamlit UI & System Integration | `app.py`, `src/inference.py` |
