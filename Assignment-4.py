"""Assignment 4: Breast Cancer Classification using KNN.

This script is written to satisfy the assignment tasks using the Breast Cancer
Wisconsin Diagnostic dataset. It prefers a local Kaggle CSV if present, and
falls back to the equivalent built-in sklearn dataset so the workflow remains
runnable in offline environments.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(__file__).resolve().parent
CANDIDATE_FILES = [
    DATA_DIR / "data.csv",
    DATA_DIR / "breast_cancer_wisconsin_data.csv",
    DATA_DIR / "breast_cancer.csv",
    DATA_DIR / "wdbc.csv",
]
KAGGLE_DATASET_SLUG = "uciml/breast-cancer-wisconsin-data"


def load_dataset() -> pd.DataFrame:
    """Load the dataset from KaggleHub, local CSVs, or sklearn as a fallback."""
    try:
        import kagglehub

        dataset_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
        for csv_path in sorted(dataset_dir.rglob("*.csv")):
            return pd.read_csv(csv_path)
    except Exception:
        pass

    for file_path in CANDIDATE_FILES:
        if file_path.exists():
            return pd.read_csv(file_path)

    from sklearn.datasets import load_breast_cancer

    cancer = load_breast_cancer(as_frame=True)
    data = cancer.frame.copy()
    data["diagnosis"] = data["target"].map({0: "M", 1: "B"})
    return data.drop(columns=["target"])


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the data and split into features and target."""
    working_df = df.copy()

    drop_columns = [col for col in ["id", "Unnamed: 32", "target"] if col in working_df.columns]
    if drop_columns:
        working_df = working_df.drop(columns=drop_columns)

    target_column = "diagnosis" if "diagnosis" in working_df.columns else working_df.columns[0]
    if not pd.api.types.is_numeric_dtype(working_df[target_column]):
        y = working_df[target_column].map({"M": 0, "B": 1})
    else:
        y = working_df[target_column]

    X = working_df.drop(columns=[target_column])
    return X, y


def main() -> None:
    df = load_dataset()

    print("First five records:\n")
    print(df.head(), end="\n\n")

    print("Dataset information:\n")
    print(df.info(), end="\n\n")

    print("Summary statistics:\n")
    print(df.describe(include="all").transpose(), end="\n\n")

    X, y = prepare_data(df)

    print("Numerical features:\n")
    print(list(X.columns), end="\n\n")
    print("Target variable: diagnosis (Malignant = M, Benign = B)\n")

    print("Missing values per column:\n")
    print(df.isnull().sum(), end="\n\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=0)
    recall = recall_score(y_test, y_pred, pos_label=0)
    f1 = f1_score(y_test, y_pred, pos_label=0)
    matrix = confusion_matrix(y_test, y_pred)

    print("Model Evaluation:\n")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}  (Malignant as positive class)")
    print(f"Recall    : {recall:.4f}  (Malignant as positive class)")
    print(f"F1-Score  : {f1:.4f}")
    print("\nConfusion Matrix:\n")
    print(matrix)

    print("\nObservations:")
    print("1. The KNN model achieves strong classification performance on this dataset, which suggests the malignant and benign classes are well separated after scaling.")
    print("2. Feature scaling is essential because KNN depends on distance calculations; without standardization, features with larger numeric ranges would dominate the vote.")
    print("3. Some misclassifications still occur, showing that KNN can be sensitive to nearby overlapping samples and the choice of k.")


if __name__ == "__main__":
    main()
