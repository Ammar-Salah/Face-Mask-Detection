"""
Main Runner Script — Runs the complete Face Mask Detection pipeline:
  1. Load Kaggle dataset (if in data/raw/) OR auto-generate Demo dataset
  2. Split dataset 70% Train / 15% Validation / 15% Test (Stratified)
  3. Preprocess (128x128, Gaussian/Median, CLAHE) + Segment (Haar, HSV/YCrCb+Otsu, Morphology, Canny)
     + Extract Features (HOG + LBP + GLCM + Color Histograms)
  4. Train & Tune SVM, Random Forest, and K-NN with 5-Fold GridSearchCV
  5. Evaluate on Test set, run Feature Ablation, and generate all figures & reports

Usage:
  python run_pipeline.py             # Full training (auto-picks Kaggle if available, else Demo)
  python run_pipeline.py --fast      # Faster GridSearchCV (great for quick runs)
  python run_pipeline.py --demo      # Force demo dataset
"""

import argparse
import time
from datetime import datetime

from src.config import (
    DENOISE_METHOD,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    create_project_folders,
)
from src.data_manager import (
    get_dataset_source,
    load_dataset_table,
    split_dataset_stratified,
)
from src.evaluation import (
    analyze_errors,
    evaluate_models,
    plot_confusion_matrices,
    plot_feature_ablation,
    plot_model_comparison,
    plot_preprocessing_comparison,
    save_reports,
)
from src.features import extract_features_for_dataset
from src.training import (
    run_feature_ablation,
    save_models,
    train_and_compare_models,
)


def main():
    parser = argparse.ArgumentParser(description="Classical CV Face Mask Detection")
    parser.add_argument("--demo", action="store_true", help="Use synthetic demo dataset")
    parser.add_argument("--fast", action="store_true", help="Use smaller GridSearchCV grid")
    parser.add_argument("--denoise", choices=["gaussian", "median"], default=DENOISE_METHOD)
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional limit per class")
    args = parser.parse_args()

    t_start = time.perf_counter()
    create_project_folders()

    print("=" * 72)
    print("  FACE MASK DETECTION (CLASSICAL COMPUTER VISION + ML)")
    print("  Menoufia University | Faculty of Artificial Intelligence")
    print("=" * 72)

    # --- Stage 1: Load & Split Dataset (70/15/15 Stratified) ---
    print("\n[1/5] Preparing Dataset & Stratified 70/15/15 Split...")
    dataset_root, dataset_mode = get_dataset_source(use_demo=args.demo)
    df = load_dataset_table(dataset_root, max_per_class=args.max_per_class)
    splits_df = split_dataset_stratified(df)

    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    print(f"  Mode: {dataset_mode.upper()} | Total: {len(splits_df)} (Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)})")

    # --- Stages 2 & 3: Preprocessing, Segmentation & Feature Extraction ---
    print(f"\n[2 & 3/5] Extracting Features (HOG + LBP + GLCM + Color Histograms | Denoise={args.denoise})...")
    X_train, feature_slices, _ = extract_features_for_dataset(train_df["filepath"].tolist(), args.denoise)
    X_val, _, _ = extract_features_for_dataset(val_df["filepath"].tolist(), args.denoise)
    X_test, _, avg_extract_ms = extract_features_for_dataset(test_df["filepath"].tolist(), args.denoise)

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    print(f"  Feature Vector Size: {X_train.shape[1]} features | Avg Extraction Time: {avg_extract_ms:.1f} ms/img")

    # --- Stage 4: Train & Tune Classical ML Classifiers ---
    print("\n[4/5] Training SVM, Random Forest & K-NN (5-Fold GridSearchCV)...")
    trained_models, val_summary, best_name = train_and_compare_models(
        X_train, y_train, X_val, y_val, fast=args.fast
    )
    print("\n  Running Feature Ablation (comparing individual features vs. combined)...")
    ablation_results = run_feature_ablation(X_train, y_train, X_test, y_test, feature_slices)

    # --- Stage 5: Evaluate on Test Set & Save Figures ---
    print("\n[5/5] Evaluating on Test Set & Saving Charts...")
    test_results, test_preds = evaluate_models(trained_models, X_test, y_test, avg_extract_ms)
    error_summary = analyze_errors(
        test_df, y_test, test_preds[best_name]["y_pred"], test_preds[best_name]["y_proba"], best_name
    )

    plot_model_comparison(test_results)
    plot_confusion_matrices(test_results)
    plot_feature_ablation(ablation_results)
    plot_preprocessing_comparison(test_df)

    dataset_info = {
        "mode": dataset_mode,
        "total_images": int(len(splits_df)),
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "test_images": int(len(test_df)),
        "feature_dimensions": int(X_train.shape[1]),
        "denoise_method": args.denoise,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    metadata = {
        "best_model_name": best_name,
        "dataset_mode": dataset_mode,
        "dataset_info": dataset_info,
        "val_summary": val_summary,
        "test_results": test_results,
    }
    save_models(trained_models, best_name, metadata)
    save_reports(test_results, ablation_results, error_summary, best_name, dataset_info)

    best_stats = test_results[best_name]
    print("\n" + "=" * 72)
    print(f"  DONE in {time.perf_counter() - t_start:.1f}s!")
    print(f"  Best Model    : {best_name}")
    print(f"  Test Accuracy : {best_stats['accuracy']*100:.2f}% (Goal >= 90%)")
    print(f"  Test F1-Score : {best_stats['f1_score']:.4f} (Goal >= 0.90)")
    print(f"  Speed         : {best_stats['total_ms_per_image']:.1f} ms/img (~{best_stats['estimated_fps']:.1f} FPS)")
    print(f"  Models -> {MODELS_DIR} | Figures -> {FIGURES_DIR} | Metrics -> {METRICS_DIR}")
    print("  Run the app: streamlit run app.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
