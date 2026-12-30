
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    ConfusionMatrixDisplay,
)

from preprocessing import load_data, prepare_data, split_data, build_preprocessor


def main():
    project_root = Path(__file__).resolve().parents[1]

    data_path = project_root / "data/raw/indian_liver_patient.csv"
    metrics_dir = project_root / "outputs/metrics"
    figures_dir = project_root / "outputs/figures"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load and prepare dataset
    df = load_data(data_path)
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor(X_train)

    # Define six model configurations
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "Logistic Regression Balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "Decision Tree Balanced": DecisionTreeClassifier(
            random_state=42, class_weight="balanced"
        ),
        "Random Forest Balanced": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
    }

    test_results = []
    cv_results = []

    for name, model in models.items():
        print(f"\nRunning: {name}")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model),
        ])

        # Cross-validation on training data
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        cv_row = {"Model": name}
        for metric in scoring:
            cv_row[f"Mean {metric}"] = scores[f"test_{metric}"].mean()

        cv_results.append(cv_row)

        # Fit and evaluate on held-out test data
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        test_results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision Macro": precision_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "Recall Macro": recall_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "F1 Macro": f1_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        })

        # Save confusion matrix
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, ax=ax, cmap="Blues"
        )
        ax.set_title(f"Confusion Matrix - {name}")
        fig.tight_layout()

        filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
        fig.savefig(figures_dir / filename, dpi=300)
        plt.close(fig)

    # Save evaluation results
    test_df = pd.DataFrame(test_results)
    cv_df = pd.DataFrame(cv_results)

    test_df.to_csv(metrics_dir / "test_results.csv", index=False)
    cv_df.to_csv(metrics_dir / "cross_validation_results.csv", index=False)

    print("\n=== TEST SET RESULTS ===")
    print(test_df.round(3).to_string(index=False))

    print("\n=== CROSS-VALIDATION RESULTS ===")
    print(cv_df.round(3).to_string(index=False))

    print("\nModeling completed successfully!")
    print(f"Metrics saved in: {metrics_dir}")
    print(f"Figures saved in: {figures_dir}")


if __name__ == "__main__":
    main()
