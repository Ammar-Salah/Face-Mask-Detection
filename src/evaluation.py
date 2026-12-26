"""
Stage 5 — Model Evaluation, Visual Comparisons & Error Analysis:
  - Accuracy, Precision, Recall, F1-Score, Confusion Matrix & Execution Time (ms/img)
  - Model Comparison Chart (SVM vs. Random Forest vs. K-NN)
  - Feature Ablation Chart (HOG vs. LBP vs. GLCM vs. Color vs. Combined)
  - Before vs. After Preprocessing Visual Comparison
  - Error & Challenging Cases Analysis (Low Light, Glasses, Hand near Mouth)

Owner: Abdelrahman Ibrahim Attia (ID: 412400931)
"""

import json
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.config import CLASS_LABELS, FIGURES_DIR, IDX_TO_CLASS, METRICS_DIR
from src.features import extract_features_single_image


def evaluate_models(trained_models, X_test, y_test, avg_extract_ms):
    """Evaluate SVM, Random Forest, and K-NN on the unseen Test set."""
    results = {}
    predictions = {}
    n = max(1, len(y_test))

    for name, model in trained_models.items():
        t0 = time.perf_counter()
        y_pred = model.predict(X_test)
        pred_ms = ((time.perf_counter() - t0) / n) * 1000.0

        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred.astype(float)
        cm = confusion_matrix(y_test, y_pred)
        total_ms = avg_extract_ms + pred_ms

        results[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "confusion_matrix": cm.tolist(),
            "total_ms_per_image": round(float(total_ms), 2),
            "estimated_fps": round(float(1000.0 / max(total_ms, 0.1)), 1),
        }
        predictions[name] = {"y_pred": y_pred, "y_proba": y_proba}

        print(
            f"  [Test] {name:14s} | Acc={results[name]['accuracy']*100:5.2f}% | "
            f"F1={results[name]['f1_score']:.4f} | Time={total_ms:.1f} ms/img"
        )

    return results, predictions


def plot_model_comparison(test_results):
    """Bar chart comparing SVM, Random Forest, and K-NN with the 90% target line."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    models = list(test_results.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#2563EB", "#0EA5E9", "#10B981", "#8B5CF6"]

    x = np.arange(len(models))
    width = 0.19
    fig, ax = plt.subplots(figsize=(9.5, 5))

    for i, (key, label, color) in enumerate(zip(metric_keys, metric_names, colors)):
        scores = [test_results[m][key] * 100 for m in models]
        bars = ax.bar(x + (i - 1.5) * width, scores, width, label=label, color=color)
        for bar, val in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.1f}%", ha="center", fontsize=8.5)

    ax.axhline(90, color="#EF4444", linestyle="--", linewidth=1.5, label="90% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Classical ML Models Comparison (Test Set)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrices(test_results):
    """Side-by-side Confusion Matrices for all 3 models."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    models = list(test_results.keys())
    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 4.2))
    labels = ["Without Mask", "With Mask"]

    for ax, name in zip(axes, models):
        cm = np.array(test_results[name]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"size": 13, "weight": "bold"})
        ax.set_title(f"{name} (Acc: {test_results[name]['accuracy']*100:.1f}%)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Test Set Confusion Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def plot_feature_ablation(ablation_results):
    """Horizontal bar chart comparing HOG, LBP, GLCM, Color Histograms, and All Combined."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    names = list(ablation_results.keys())
    accs = [ablation_results[n]["accuracy"] * 100 for n in names]
    f1s = [ablation_results[n]["f1_score"] * 100 for n in names]
    dims = [ablation_results[n]["n_features"] for n in names]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.barh(y + 0.18, accs, 0.35, label="Accuracy (%)", color="#2563EB")
    ax.barh(y - 0.18, f1s, 0.35, label="F1-Score (%)", color="#10B981")

    for yi, a, f in zip(y, accs, f1s):
        ax.text(a + 0.8, yi + 0.18, f"{a:.1f}%", va="center", fontsize=8.5, fontweight="bold")
        ax.text(f + 0.8, yi - 0.18, f"{f:.1f}%", va="center", fontsize=8.5, color="#047857")

    ax.axvline(90, color="#EF4444", linestyle="--", label="90% Target")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n} ({d} dims)" for n, d in zip(names, dims)], fontweight="bold")
    ax.set_xlabel("Test Score (%)")
    ax.set_xlim(0, 112)
    ax.set_title("Feature Comparison (HOG vs. LBP vs. GLCM vs. Color vs. Combined)", fontweight="bold", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_ablation.png", dpi=160)
    plt.close(fig)


def plot_preprocessing_comparison(test_df):
    """Visual Before vs. After gallery showing all CV pipeline steps on 2 test faces."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    samples = []
    for cls in ("with_mask", "without_mask"):
        sub = test_df[test_df["class_name"] == cls]
        if not sub.empty:
            samples.append((CLASS_LABELS[cls], sub.iloc[0]["filepath"]))

    titles = ["1. Original\n(128x128)", "2. Gaussian\nDenoise", "3. CLAHE\nContrast",
              "4. Nose/Mouth\nROI", "5. HSV+YCrCb\nSkin Mask", "6. Otsu +\nMorphology",
              "7. Canny\nEdges", "8. HOG\nGradients"]

    fig, axes = plt.subplots(len(samples), len(titles), figsize=(17, 4.8))
    for row, (label, fpath) in enumerate(samples):
        img = cv2.imread(fpath)
        feat, seg, prep = extract_features_single_image(img, visualize=True)

        roi_box_img = seg["face_bgr"].copy()
        rx, ry, rw, rh = seg["roi_bbox"]
        cv2.rectangle(roi_box_img, (rx, ry), (rx + rw, ry + rh), (0, 220, 255), 2)

        panels = [
            (cv2.cvtColor(prep["resized"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(prep["gaussian"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(prep["clahe"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(roi_box_img, cv2.COLOR_BGR2RGB), None),
            (seg["skin_mask"], "gray"),
            (seg["morph_closed"], "gray"),
            (seg["canny_face"], "gray"),
            (feat["hog_img"], "inferno"),
        ]
        for col, (panel, cmap) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=9.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold")

    fig.suptitle("Before vs. After Preprocessing, Segmentation & Feature Extraction", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "preprocessing_comparison.png", dpi=160)
    plt.close(fig)


def analyze_errors(test_df, y_test, y_pred, y_proba, best_name):
    """Find misclassified (or lowest-confidence) test images and save Error Analysis grid."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    wrong_idx = np.where(y_pred != y_test)[0]
    confidences = np.where(y_pred == 1, y_proba, 1.0 - y_proba)

    # Accuracy grouped by condition (standard, low_light, glasses, hand_occlusion)
    condition_stats = {}
    for cond, grp in test_df.groupby("condition"):
        idx = test_df.index.get_indexer(grp.index)
        condition_stats[str(cond)] = {
            "count": int(len(idx)),
            "errors": int(np.sum(y_test[idx] != y_pred[idx])),
            "accuracy": round(float(accuracy_score(y_test[idx], y_pred[idx])), 4),
        }

    # Pick up to 8 images to show (wrong predictions first, then most uncertain cases)
    show_list = [(int(i), True) for i in wrong_idx[:8]]
    if len(show_list) < min(4, len(y_test)):
        uncertain = np.argsort(np.abs(y_proba - 0.5))
        seen = {i for i, _ in show_list}
        for i in uncertain:
            if int(i) not in seen:
                show_list.append((int(i), False))
                seen.add(int(i))
            if len(show_list) >= min(8, len(y_test)):
                break

    cols = min(4, len(show_list))
    rows = int(np.ceil(len(show_list) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 4.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (idx, is_wrong) in zip(axes_flat, show_list):
        row = test_df.iloc[idx]
        img_bgr = cv2.imread(row["filepath"])
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img)

        # Auto-detect lighting / contrast difficulty on real photos
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cond = str(row["condition"])
        if cond == "standard":
            if gray.mean() < 80:
                cond_text = "Low Light"
            elif gray.std() < 35:
                cond_text = "Low Contrast"
            else:
                cond_text = "Pose / Occlusion / Glasses"
        else:
            cond_text = cond.replace("_", " ").title()

        t_lbl = CLASS_LABELS[IDX_TO_CLASS[int(y_test[idx])]]
        p_lbl = CLASS_LABELS[IDX_TO_CLASS[int(y_pred[idx])]]
        tag = "WRONG" if is_wrong else "LOW CONFIDENCE"
        ax.set_title(
            f"[{tag}]\nTrue: {t_lbl} | Pred: {p_lbl} ({confidences[idx]*100:.1f}%)\nFactor: {cond_text}",
            fontsize=8.5,
            color="#DC2626" if is_wrong else "#D97706",
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes_flat[len(show_list):]:
        ax.axis("off")

    fig.suptitle(f"Error & Challenging Cases Analysis — {best_name} ({len(wrong_idx)}/{len(y_test)} errors)", fontweight="bold")
    fig.tight_layout(h_pad=1.8)
    fig.savefig(FIGURES_DIR / "error_analysis.png", dpi=160)
    plt.close(fig)

    return {
        "total_test": int(len(y_test)),
        "total_errors": int(len(wrong_idx)),
        "condition_breakdown": condition_stats,
    }


def save_reports(test_results, ablation_results, error_summary, best_name, dataset_info):
    """Save CSV tables and a summary JSON file for the report and Streamlit UI."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Model Comparison CSV
    pd.DataFrame([
        {
            "Model": name,
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
            "Precision (%)": round(r["precision"] * 100, 2),
            "Recall (%)": round(r["recall"] * 100, 2),
            "F1-Score": round(r["f1_score"], 4),
            "Time (ms/img)": r["total_ms_per_image"],
            "Est. FPS": r["estimated_fps"],
            "Best": "YES" if name == best_name else "",
        }
        for name, r in test_results.items()
    ]).to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    # Feature Ablation CSV
    pd.DataFrame([
        {
            "Feature Set": fname,
            "Dimensions": r["n_features"],
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
            "F1-Score": round(r["f1_score"], 4),
        }
        for fname, r in ablation_results.items()
    ]).to_csv(METRICS_DIR / "feature_ablation.csv", index=False)

    # Full JSON Summary
    with open(METRICS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model_name": best_name,
                "dataset_info": dataset_info,
                "test_results": test_results,
                "feature_ablation": ablation_results,
                "error_analysis": error_summary,
            },
            f,
            indent=2,
        )
