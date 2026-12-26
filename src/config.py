"""
Project settings, paths, and team info for Face Mask Detection.
Simple dictionary-based configuration (easy to read and modify).

Owner: Ammar Salah Ahmed Saleh (ID: 412400394) — Team Leader
"""

from pathlib import Path

# --- Project Folders ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"       # Put Kaggle dataset here (with_mask / without_mask)
DEMO_DATA_DIR = DATA_DIR / "demo"     # Auto-generated demo images when Kaggle data is missing
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"

# --- Class Labels ---
CLASS_NAMES = ["without_mask", "with_mask"]
CLASS_LABELS = {"without_mask": "Without Mask", "with_mask": "With Mask"}
CLASS_TO_IDX = {"without_mask": 0, "with_mask": 1}
IDX_TO_CLASS = {0: "without_mask", 1: "with_mask"}

# --- Pipeline Settings (matching the Project Proposal) ---
IMAGE_SIZE = (128, 128)      # Standard face size
DENOISE_METHOD = "gaussian"  # "gaussian" or "median"
DENOISE_KSIZE = 3            # Kernel size (odd number: 3 or 5)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)

TRAIN_RATIO = 0.70           # 70% Train
VAL_RATIO = 0.15             # 15% Validation
TEST_RATIO = 0.15            # 15% Test
RANDOM_STATE = 42

# Nose & Mouth Region of Interest (lower half of the face)
ROI_Y_START = 0.45
ROI_Y_END = 0.95
ROI_X_START = 0.12
ROI_X_END = 0.88

# Feature Extraction Parameters
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)

LBP_RADIUS = 1
LBP_POINTS = 8

GLCM_DISTANCES = [1, 2]
GLCM_ANGLES = [0, 0.7854, 1.5708, 2.3562]  # 0, 45, 90, 135 degrees
GLCM_LEVELS = 32

COLOR_HIST_BINS = 16
CV_FOLDS = 5

# --- Team Info (Menoufia University — Faculty of AI) ---
TEAM_MEMBERS = [
    {
        "id": "412400601",
        "name": "Mohamed Abdelaziz Mohamed Abdelfattah",
        "name_ar": "محمد عبد العزيز محمد عبد الفتاح",
        "role": "Data Preparation & Preprocessing",
        "files": "src/data_manager.py, src/preprocessing.py",
    },
    {
        "id": "412400405",
        "name": "Omar Gomaa Omar Radwan",
        "name_ar": "عمر جمعة عمر رضوان",
        "role": "Face Detection, Segmentation, Morphology & Edge Detection",
        "files": "src/segmentation.py",
    },
    {
        "id": "412400740",
        "name": "Menna Ayman Gamil Mahmoud",
        "name_ar": "منه ايمن جميل محمود",
        "role": "Feature Extraction (HOG, LBP, GLCM & Color Histograms)",
        "files": "src/features.py",
    },
    {
        "id": "412400394",
        "name": "Ammar Salah Ahmed Saleh",
        "name_ar": "عمار صلاح احمد صالح",
        "role": "Team Leader + Model Training & Hyperparameter Tuning",
        "files": "src/training.py, src/config.py",
    },
    {
        "id": "412400931",
        "name": "Abdelrahman Ibrahim Attia",
        "name_ar": "عبد الرحمن ابراهيم عطية",
        "role": "Performance Evaluation, Testing & Technical Documentation",
        "files": "src/evaluation.py, docs/TECHNICAL_REPORT.md",
    },
    {
        "id": "412400279",
        "name": "Sohaila Gomaa Abdelhalim Kotb",
        "name_ar": "سهيلة جمعة عبد الحليم قطب",
        "role": "Streamlit UI & System Integration",
        "files": "app.py, src/inference.py",
    },
]


def create_project_folders():
    """Create all needed folders automatically if they do not exist."""
    for folder in [DATA_DIR, RAW_DATA_DIR, SPLITS_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR, METRICS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
