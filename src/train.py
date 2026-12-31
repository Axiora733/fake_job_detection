"""
Phase 2: Model training, comparison, calibration, and saving.

Workflow (strictly follows SRS FR-05 to FR-12):
1. Load cleaned, de-duplicated data using src/preprocess.py.
2. Perform a stratified 80/20 train/test split BEFORE fitting anything.
3. Compare four classifiers using 5-fold stratified cross-validation on
   training data only, with TF-IDF (unigrams + bigrams) inside a Pipeline:
     - Logistic Regression   (class_weight="balanced")
     - Naive Bayes           (sample_weight="balanced" inside each fold)
     - Linear SVM            (class_weight="balanced")
     - Random Forest         (class_weight="balanced")
4. Select the best model by mean F1-score (and Recall as tie-breaker) on the
   Fake class (label = 1) — NOT accuracy, because the dataset is imbalanced.
5. Wrap the winning classifier in CalibratedClassifierCV (sigmoid / Platt
   scaling) and fit on TRAINING DATA ONLY.
6. Evaluate once on the untouched test set and print precision, recall, F1,
   and confusion matrix.
7. Save:
     - models/model.joblib   (calibrated TF-IDF + classifier Pipeline)
     - models/metrics.joblib (selected model name, CV table, test metrics)
"""

from datetime import datetime, timezone
import math
from pathlib import Path
import statistics
import sys

import joblib
from urllib.request import urlretrieve
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight


# Allow running as either `python3 src/train.py` or `python3 -m src.train`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import DEFAULT_DATA_PATH, TARGET_COLUMN, load_data


# Fixed settings for reproducibility (SRS NFR-07).
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

# Default paths for saving outputs (SRS Section 10.2).
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.joblib"


def make_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF vectorizer (unigrams and bigrams).

    Why these settings?
    - ngram_range=(1, 2): captures single words ("deposit") and two-word
      phrases ("registration fee").
    - max_features=20000: keeps the model compact and fast on a laptop.
    - min_df=2: ignores one-off typos that appear in only a single posting.
    - sublinear_tf=True: uses 1 + log(tf) so repeated words do not dominate.
    """
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        sublinear_tf=True,
    )


def get_candidate_models() -> dict:
    """Return the four classifiers to compare on the training set.

    Class imbalance (~5% Fake in EMSCAD) is handled using:
    - class_weight="balanced" for Logistic Regression, Linear SVM, Random Forest
    - sample weights computed per training fold for Naive Bayes (since
      MultinomialNB does not accept a class_weight parameter)
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Naive Bayes": MultinomialNB(alpha=1.0),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            dual="auto",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _fit_pipeline(pipeline: Pipeline, model_name: str, X_fit, y_fit) -> Pipeline:
    """Fit a TF-IDF + classifier pipeline, adding sample weights for Naive Bayes."""
    if model_name == "Naive Bayes":
        # Compute weights from THIS training data only to avoid leakage.
        weights = compute_sample_weight(class_weight="balanced", y=y_fit)
        pipeline.fit(X_fit, y_fit, classifier__sample_weight=weights)
    else:
        pipeline.fit(X_fit, y_fit)
    return pipeline


def compare_models(X_train, y_train, n_splits: int = CV_SPLITS) -> dict:
    """Compare all candidate models with stratified cross-validation.

    Using an explicit StratifiedKFold loop makes it easy to see that:
    - Each fold fits a brand-new TF-IDF vectorizer on the training fold only.
    - Naive Bayes sample weights are computed from the training fold only.
    - Precision, recall, and F1 are measured on the Fake class (pos_label=1).

    Returns:
        Dictionary mapping model name -> summary dict of mean/std CV scores.
    """
    X_series = X_train.reset_index(drop=True)
    y_series = y_train.reset_index(drop=True)

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = {}
    for name in get_candidate_models():
        fold_precisions = []
        fold_recalls = []
        fold_f1s = []

        for train_idx, val_idx in splitter.split(X_series, y_series):
            X_fold_train = X_series.iloc[train_idx]
            y_fold_train = y_series.iloc[train_idx]
            X_fold_val = X_series.iloc[val_idx]
            y_fold_val = y_series.iloc[val_idx]

            # Build a fresh pipeline inside each fold so TF-IDF never sees val_idx.
            fold_pipeline = Pipeline(
                [
                    ("tfidf", make_vectorizer()),
                    ("classifier", get_candidate_models()[name]),
                ]
            )
            _fit_pipeline(fold_pipeline, name, X_fold_train, y_fold_train)
            preds = fold_pipeline.predict(X_fold_val)

            fold_precisions.append(
                precision_score(y_fold_val, preds, pos_label=1, zero_division=0)
            )
            fold_recalls.append(
                recall_score(y_fold_val, preds, pos_label=1, zero_division=0)
            )
            fold_f1s.append(
                f1_score(y_fold_val, preds, pos_label=1, zero_division=0)
            )

        results[name] = {
            "precision_mean": float(statistics.fmean(fold_precisions)),
            "precision_std": float(statistics.pstdev(fold_precisions)),
            "recall_mean": float(statistics.fmean(fold_recalls)),
            "recall_std": float(statistics.pstdev(fold_recalls)),
            "f1_mean": float(statistics.fmean(fold_f1s)),
            "f1_std": float(statistics.pstdev(fold_f1s)),
        }

    return results


def select_best_model(cv_results: dict) -> str:
    """Pick the winner by Fake-class F1-score, using Fake-class Recall as tie-breaker."""
    return max(
        cv_results,
        key=lambda name: (
            cv_results[name]["f1_mean"],
            cv_results[name]["recall_mean"],
        ),
    )


def train_and_save(
    best_model_name: str,
    X_train,
    y_train,
    X_test,
    y_test,
    cv_results: dict,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> tuple[Pipeline, dict]:
    """Calibrate the chosen model on training data, test once, and save artifacts.

    Probability calibration notes:
    - Linear SVM outputs margins (no predict_proba) and class weights shift
      raw probabilities upward for the minority class.
    - CalibratedClassifierCV with method="sigmoid" (Platt scaling) adjusts
      probabilities using internal stratified folds of TRAINING DATA ONLY,
      so the test set remains completely unseen until evaluation.
    """
    candidates = get_candidate_models()
    if best_model_name not in candidates:
        raise ValueError(f"Unknown model name: '{best_model_name}'")

    base_model = candidates[best_model_name]
    cal_cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    calibrated_classifier = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=cal_cv,
    )

    final_pipeline = Pipeline(
        [
            ("tfidf", make_vectorizer()),
            ("classifier", calibrated_classifier),
        ]
    )

    # Fit on training data only (never touch X_test or y_test here).
    _fit_pipeline(final_pipeline, best_model_name, X_train, y_train)

    # Single final evaluation on the held-out test set.
    y_pred = final_pipeline.predict(X_test)
    precision = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    metrics = {
        "model_name": best_model_name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "cv_results": cv_results,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_genuine_count": int((y_test == 0).sum()),
        "test_fake_count": int((y_test == 1).sum()),
        "cv_folds": CV_SPLITS,
        "test_split_ratio": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "calibration_method": "sigmoid",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    # Ensure output directory exists and save both artifacts atomically with joblib.
    import os
    import tempfile

    def _atomic_dump(obj, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            joblib.dump(obj, tmp_path)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    _atomic_dump(final_pipeline, model_path)
    _atomic_dump(metrics, metrics_path)

    return final_pipeline, metrics


def print_cv_table(cv_results: dict, best_model_name: str) -> None:
    """Print cross-validation comparison results (Fake class metrics)."""
    print("\nCross-Validation Results on Training Set (Fake Class = 1):")
    print("-" * 78)
    print(f"{'Model':<22} {'Precision':<15} {'Recall':<15} {'F1-Score':<15} {'Note'}")
    print("-" * 78)
    for name, scores in cv_results.items():
        note = "<-- SELECTED" if name == best_model_name else ""
        p_col = f"{scores['precision_mean']:.3f} ± {scores['precision_std']:.3f}"
        r_col = f"{scores['recall_mean']:.3f} ± {scores['recall_std']:.3f}"
        f_col = f"{scores['f1_mean']:.3f} ± {scores['f1_std']:.3f}"
        print(f"{name:<22} {p_col:<15} {r_col:<15} {f_col:<15} {note}")
    print("-" * 78)


def print_test_report(
    metrics: dict,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    """Print the final held-out test set evaluation report."""
    tn, fp = metrics["confusion_matrix"][0]
    fn, tp = metrics["confusion_matrix"][1]

    print("\nFinal Held-Out Test Set Report (Calibrated Model):")
    print("-" * 60)
    print(f"Selected model : {metrics['model_name']}")
    print(f"Calibration    : {metrics['calibration_method']} (training data only)")
    print(f"Train / Test   : {metrics['train_size']:,} / {metrics['test_size']:,}")
    print(
        f"Test classes   : {metrics['test_genuine_count']:,} Genuine, "
        f"{metrics['test_fake_count']:,} Fake"
    )
    print(f"\nPrecision (Fake): {metrics['precision']:.4f}")
    print(f"Recall (Fake)   : {metrics['recall']:.4f}")
    print(f"F1-Score (Fake) : {metrics['f1']:.4f}")

    print("\nConfusion Matrix (rows = Actual, cols = Predicted):")
    print("                  Predicted Genuine   Predicted Fake")
    print(f"  Actual Genuine  {tn:>17,}   {fp:>14,}")
    print(f"  Actual Fake     {fn:>17,}   {tp:>14,}")
    print("-" * 60)
    print(f"Saved model   : {model_path}")
    print(f"Saved metrics : {metrics_path}")


def _validate_training_data(y) -> None:
    """Ensure both classes exist with enough rows for stratified split and CV."""
    if len(y) == 0:
        raise ValueError("Dataset is empty after preprocessing; cannot train model.")
    class_counts = y.value_counts().to_dict()
    if set(class_counts.keys()) != {0, 1}:
        raise ValueError(
            f"Dataset must contain both classes 0 and 1 for training. Found: {class_counts}"
        )
    min_needed = math.ceil(CV_SPLITS / (1.0 - TEST_SIZE))
    for label, count in class_counts.items():
        if count < min_needed:
            raise ValueError(
                f"Class {label} has only {count} row(s); at least {min_needed} are "
                f"required for a stratified split and {CV_SPLITS}-fold CV."
            )


def main(csv_path: str | Path = DEFAULT_DATA_PATH) -> None:
    """Run the full Phase 2 training pipeline end to end."""
    print("=" * 60)
    print("PHASE 2: MODEL TRAINING, COMPARISON & CALIBRATION")
    print("=" * 60)

    csv_path = Path(csv_path)

    if not csv_path.exists():
         csv_path.parent.mkdir(parents=True, exist_ok=True)
         dataset_url = "https://huggingface.co/datasets/thamarai07/fake_job_postings/resolve/main/fake_job_postings.csv"
         print("Downloading dataset from Hugging Face...")
         urlretrieve(dataset_url, csv_path)
         print("Dataset downloaded successfully.")

    df = load_data(csv_path)
    X = df["text"]
    y = df[TARGET_COLUMN]
    _validate_training_data(y)

    # Step 1: Stratified split BEFORE fitting anything (SRS FR-05).
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"Split complete: {len(X_train):,} train rows, {len(X_test):,} test rows "
        f"(stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)})."
    )

    # Step 2: Compare all 4 models with stratified CV on training data only.
    print(f"Running {CV_SPLITS}-fold stratified cross-validation on 4 models...")
    cv_results = compare_models(X_train, y_train, n_splits=CV_SPLITS)

    # Step 3: Pick winner by Fake-class F1 (Recall tie-breaker).
    best_model_name = select_best_model(cv_results)
    print_cv_table(cv_results, best_model_name)

    # Step 4: Calibrate on training data only, evaluate once on test set, save.
    print(f"\nCalibrating '{best_model_name}' on training data and evaluating on test set...")
    _, metrics = train_and_save(
        best_model_name=best_model_name,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        cv_results=cv_results,
    )
    print_test_report(metrics, model_path=MODEL_PATH, metrics_path=METRICS_PATH)


if __name__ == "__main__":
    data_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    try:
        main(data_arg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
