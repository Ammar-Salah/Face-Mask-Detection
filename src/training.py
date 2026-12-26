"""
Stage 4 — Classical Machine Learning Training & Hyperparameter Tuning:
  - SVM (Support Vector Machine)
  - Random Forest
  - K-NN (K-Nearest Neighbors)

Each model is wrapped in a Pipeline (StandardScaler -> Classifier) and tuned
using GridSearchCV with 5-Fold Stratified Cross-Validation.

Owner: Ammar Salah Ahmed Saleh (ID: 412400394) — Team Leader
"""

import json
import time
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import CV_FOLDS, MODELS_DIR, RANDOM_STATE


def get_model_grids(fast=False):
    """Define the 3 classical ML pipelines and their GridSearchCV parameter grids."""
    models = {
        "SVM": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(random_state=RANDOM_STATE))]),
            [{"clf__kernel": ["rbf"], "clf__C": [1.0, 10.0]}, {"clf__kernel": ["linear"], "clf__C": [0.1]}]
            if fast
            else {"clf__C": [0.1, 1.0, 10.0], "clf__kernel": ["rbf", "linear"], "clf__gamma": ["scale", "auto"]},
        ),
        "Random Forest": (
            Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 20]}
            if fast
            else {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [None, 15, 30]},
        ),
        "K-NN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_jobs=-1))]),
            {"clf__n_neighbors": [3, 5, 7], "clf__weights": ["uniform", "distance"]}
            if fast
            else {"clf__n_neighbors": [3, 5, 7, 11], "clf__weights": ["uniform", "distance"], "clf__metric": ["euclidean", "manhattan"]},
        ),
    }
    return models


def train_and_compare_models(X_train, y_train, X_val, y_val, fast=False):
    """
    Train SVM, Random Forest, and K-NN using 5-Fold Stratified GridSearchCV,
    evaluate each on the Validation set, and pick the best classifier.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    model_grids = get_model_grids(fast=fast)

    trained_models = {}
    val_summary = {}

    for name, (pipe, param_grid) in model_grids.items():
        print(f"  Tuning {name} with {CV_FOLDS}-Fold GridSearchCV...")
        t0 = time.perf_counter()

        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        # Refit winning SVM once with probability=True so we can show confidence scores
        if name == "SVM":
            best_model.set_params(clf__probability=True)
            best_model.fit(X_train, y_train)

        elapsed = time.perf_counter() - t0
        val_pred = best_model.predict(X_val)

        trained_models[name] = best_model
        val_summary[name] = {
            "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
            "cv_f1": round(float(grid.best_score_), 4),
            "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
            "val_f1": round(float(f1_score(y_val, val_pred)), 4),
            "train_sec": round(elapsed, 1),
        }
        print(
            f"    -> {name}: Val Acc={val_summary[name]['val_accuracy']*100:.2f}%, "
            f"Val F1={val_summary[name]['val_f1']:.4f} ({elapsed:.1f}s)"
        )

    # Select winning model by Validation F1-score (tie-break by CV F1)
    best_name = max(val_summary, key=lambda m: (val_summary[m]["val_f1"], val_summary[m]["cv_f1"]))
    print(f"  Best Model Selected: {best_name}")
    return trained_models, val_summary, best_name


def run_feature_ablation(X_train, y_train, X_test, y_test, feature_slices):
    """Compare each individual feature family (HOG, LBP, GLCM, Color) vs. All Combined."""
    labels = {
        "hog": "HOG Only",
        "lbp": "LBP Only",
        "glcm": "GLCM Only",
        "color": "Color Histograms Only",
        "seg_edge": "Seg + Morph + Canny Only",
    }

    subsets = [(labels[k], list(range(s, e))) for k, (s, e) in feature_slices.items()]
    subsets.append(("All Combined (Unified)", list(range(X_train.shape[1]))))

    results = {}
    for title, cols in subsets:
        clf = Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=10.0, kernel="rbf", random_state=RANDOM_STATE))])
        clf.fit(X_train[:, cols], y_train)
        pred = clf.predict(X_test[:, cols])

        results[title] = {
            "n_features": len(cols),
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        }
        print(f"    [Feature Check] {title:25s} ({len(cols):4d} dims) -> Acc={results[title]['accuracy']*100:.1f}%, F1={results[title]['f1_score']:.4f}")

    return results


def save_models(trained_models, best_name, metadata, models_dir=MODELS_DIR):
    """Save all 3 trained models, the best model, and metadata JSON."""
    models_dir.mkdir(parents=True, exist_ok=True)
    file_map = {
        "SVM": "svm_model.joblib",
        "Random Forest": "random_forest_model.joblib",
        "K-NN": "knn_model.joblib",
    }
    for name, model in trained_models.items():
        joblib.dump(model, models_dir / file_map[name])

    joblib.dump(trained_models[best_name], models_dir / "best_model.joblib")
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_saved_model(model_name=None, models_dir=MODELS_DIR):
    """Load a saved model (default: best_model.joblib) and its metadata."""
    meta_path = models_dir / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError("No trained models found. Run `python run_pipeline.py` first.")

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    file_map = {
        "SVM": "svm_model.joblib",
        "Random Forest": "random_forest_model.joblib",
        "K-NN": "knn_model.joblib",
    }
    fname = file_map.get(model_name, "best_model.joblib")
    model = joblib.load(models_dir / fname)
    return model, metadata
