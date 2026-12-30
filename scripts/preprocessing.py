
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(data_path):
    """Load the raw liver disease dataset."""
    return pd.read_csv(data_path)


def prepare_data(df):
    """Remove duplicate records and separate features and target."""
    df_clean = df.drop_duplicates().copy()

    X = df_clean.drop(columns=["Dataset"])
    y = df_clean["Dataset"]

    return X, y


def split_data(X, y):
    """Split dataset using stratified sampling."""
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def build_preprocessor(X_train):
    """Build preprocessing pipelines for numerical and categorical data."""

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return preprocessor


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    data_path = (
        project_root / "data" / "raw" /
        "indian_liver_patient.csv"
    )

    df = load_data(data_path)

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor(X_train)

    print("Preprocessing completed successfully!")
    print("Original dataset:", df.shape)
    print("Features:", X.shape)
    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)
    print("Numeric features:", len(
        X_train.select_dtypes(include=["number"]).columns
    ))
    print("Categorical features:", len(
        X_train.select_dtypes(include=["object", "str", "category"]).columns
    ))

