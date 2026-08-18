"""
==================================================================================
CREDIT DEFAULT RISK PREDICTION (INSOLVENCY MODELING)
==================================================================================
Dataset : "Give Me Some Credit" (Kaggle)
          https://www.kaggle.com/c/GiveMeSomeCredit/data
          -> download cs-training.csv and place it in the same folder as this
             script (or update DATA_PATH below).

Goal    : Predict probability that a borrower will experience 90+ days
          past due delinquency in the next 2 years (SeriousDlqin2yrs = target).

Pipeline:
    1. Load & clean data (missing value imputation, outlier capping)
    2. Feature engineering
    3. Train/test split (stratified, since target is highly imbalanced ~6.7% defaults)
    4. Class imbalance handling:
         (a) SMOTE oversampling (imbalanced-learn)
         (b) class_weight / scale_pos_weight (algorithm-native)
    5. Models: Logistic Regression (baseline), Random Forest,
               XGBoost, LightGBM
    6. Evaluation: ROC-AUC, PR-AUC (Average Precision), confusion matrix,
               ROC curve + Precision-Recall curve plots
    7. Feature importance (from tree-based models)

Tech stack: scikit-learn, xgboost, lightgbm, imbalanced-learn, pandas, numpy,
            matplotlib

Author: (add your name) | IIT Madras — Chemical Engineering
==================================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RANDOM_STATE = 42
DATA_PATH = r"D:\Placement Application\Projects\Credit Default Risk Model\data\cs-training.csv"

# ----------------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    # Standardize column name for target
    df = df.rename(columns={"SeriousDlqin2yrs": "target"})
    return df


# ----------------------------------------------------------------------------
# 2. CLEANING + FEATURE ENGINEERING
# ----------------------------------------------------------------------------
def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Missing value imputation ---
    # MonthlyIncome: impute with median (heavily right-skewed)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())

    # NumberOfDependents: impute with mode (usually 0)
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(
        df["NumberOfDependents"].mode()[0]
    )

    # --- Outlier capping (winsorization at 1st/99th percentile) ---
    # Known data-quality issues in this dataset: age=0, huge values in
    # "RevolvingUtilizationOfUnsecuredLines" and the "NumberOfTime*" columns (96/98 codes)
    outlier_cols = [
        "RevolvingUtilizationOfUnsecuredLines",
        "DebtRatio",
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ]
    for col in outlier_cols:
        upper = df[col].quantile(0.99)
        df[col] = np.where(df[col] > upper, upper, df[col])

    # Fix impossible age values
    df = df[df["age"] > 0]

    # --- Engineered features ---
    df["DebtToIncome"] = df["DebtRatio"] * df["MonthlyIncome"]
    df["IncomePerDependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    df["TotalPastDueEvents"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"]
        + df["NumberOfTime60-89DaysPastDueNotWorse"]
        + df["NumberOfTimes90DaysLate"]
    )
    df["CreditLinesPerAge"] = df["NumberOfOpenCreditLinesAndLoans"] / df["age"]

    return df


# ----------------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train shape: {X_train.shape} | Default rate: {y_train.mean():.4f}")
    print(f"Test  shape: {X_test.shape} | Default rate: {y_test.mean():.4f}")
    return X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------------
# 4. MODEL PIPELINES (with imbalance handling)
# ----------------------------------------------------------------------------
def build_pipelines(y_train):
    """
    Two strategies for imbalance are demonstrated:
      (a) SMOTE inside an imblearn Pipeline (applied ONLY to training folds,
          never to validation/test data — avoids data leakage)
      (b) class_weight='balanced' / scale_pos_weight for algorithms that
          support cost-sensitive learning natively
    """
    neg, pos = np.bincount(y_train)
    scale_pos_weight = neg / pos  # for XGBoost

    pipelines = {
        # --- Baseline: Logistic Regression + SMOTE ---
        "LogisticRegression_SMOTE": ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),

        # --- Random Forest with class_weight (no resampling) ---
        "RandomForest_ClassWeight": ImbPipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=8, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1
            )),
        ]),

        # --- XGBoost with scale_pos_weight (cost-sensitive, no resampling) ---
        "XGBoost_ScalePosWeight": ImbPipeline([
            ("clf", XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="auc", random_state=RANDOM_STATE, n_jobs=-1
            )),
        ]),

        # --- LightGBM + SMOTE ---
        "LightGBM_SMOTE": ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", LGBMClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
            )),
        ]),
    }
    return pipelines


# ----------------------------------------------------------------------------
# 5. TRAIN + EVALUATE
# ----------------------------------------------------------------------------
def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test, results):
    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print(f"\n===== {name} =====")
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"PR-AUC  : {pr_auc:.4f}")
    print(classification_report(y_test, y_pred, digits=3))

    results[name] = {
        "pipeline": pipeline,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "y_proba": y_proba,
        "y_pred": y_pred,
    }
    return results


def cross_validate_model(name, pipeline, X_train, y_train, cv_folds=5):
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1)
    print(f"{name} | {cv_folds}-Fold CV ROC-AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")
    return scores


# ----------------------------------------------------------------------------
# 6. PLOTS
# ----------------------------------------------------------------------------
def plot_roc_pr_curves(results, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC curves
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves")
    axes[0].legend(fontsize=8)

    # Precision-Recall curves
    for name, res in results.items():
        precision, recall, _ = precision_recall_curve(y_test, res["y_proba"])
        axes[1].plot(recall, precision, label=f"{name} (AP={res['pr_auc']:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("roc_pr_curves.png", dpi=150)
    print("\nSaved plot: roc_pr_curves.png")


def plot_confusion_matrix(name, y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Default", "Default"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix — {name}")
    plt.savefig(f"confusion_matrix_{name}.png", dpi=150)
    plt.close()


def plot_feature_importance(name, pipeline, feature_names, top_n=15):
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(clf.feature_importances_, index=feature_names)
        importances = importances.sort_values(ascending=False).head(top_n)

        plt.figure(figsize=(8, 6))
        importances.sort_values().plot(kind="barh")
        plt.title(f"Top {top_n} Feature Importances — {name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(f"feature_importance_{name}.png", dpi=150)
        plt.close()
        print(f"Saved plot: feature_importance_{name}.png")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Cleaning & engineering features...")
    df = clean_and_engineer(df)

    X_train, X_test, y_train, y_test = split_data(df)

    pipelines = build_pipelines(y_train)
    results = {}

    for name, pipeline in pipelines.items():
        cross_validate_model(name, pipeline, X_train, y_train)
        results = evaluate_model(name, pipeline, X_train, y_train, X_test, y_test, results)

    # Rank models by ROC-AUC
    ranked = sorted(results.items(), key=lambda kv: kv[1]["roc_auc"], reverse=True)
    print("\n===== MODEL LEADERBOARD (by ROC-AUC) =====")
    for name, res in ranked:
        print(f"{name:30s} ROC-AUC={res['roc_auc']:.4f}  PR-AUC={res['pr_auc']:.4f}")

    # Plots for best model + comparison curves
    plot_roc_pr_curves(results, y_test)
    best_name, best_res = ranked[0]
    plot_confusion_matrix(best_name, y_test, best_res["y_pred"])
    plot_feature_importance(best_name, best_res["pipeline"], X_train.columns)

    print(f"\nBest model: {best_name}")


if __name__ == "__main__":
    main()