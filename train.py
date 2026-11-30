from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from main import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    TARGET_COLUMN,
    make_eda_plots,
    prepare_order_data,
)


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"


def make_preprocessor():
    """Fit missing-value handling, encoding and scaling inside each model."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def make_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
    }


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    data = prepare_order_data()
    make_eda_plots(data)
    features = data[FEATURE_COLUMNS].copy()
    target = data[TARGET_COLUMN]

    # Splitting before fit keeps imputation, scaling and encoding within training data.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    print(f"Training rows: {len(x_train)}")
    print(f"Testing rows: {len(x_test)}")
    print(f"Return rate in eligible orders: {target.mean():.1%}")

    results = []
    confusion_matrices = {}
    roc_curves = {}
    fitted_models = {}

    for model_name, classifier in make_models().items():
        model = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor()),
                ("classifier", classifier),
            ]
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]

        results.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1_score": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )
        confusion_matrices[model_name] = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )
        roc_curves[model_name] = roc_curve(y_test, probabilities)
        fitted_models[model_name] = model

    results_table = pd.DataFrame(results).sort_values(
        by=["roc_auc", "f1_score"], ascending=False
    )
    results_table.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison (best ROC-AUC first):")
    print(results_table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, (model_name, matrix) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Keep", "Return"],
            yticklabels=["Keep", "Return"],
            ax=axis,
        )
        axis.set_title(model_name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
    figure.suptitle("Confusion matrices on the held-out test data")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    for model_name, (false_positive_rate, true_positive_rate, _) in roc_curves.items():
        auc = results_table.loc[
            results_table["model"] == model_name, "roc_auc"
        ].iloc[0]
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{model_name} (AUC {auc:.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(
        title="ROC curves on the held-out test data",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "roc_curves.png", dpi=150)
    plt.close(figure)

    best_name = results_table.iloc[0]["model"]
    best_metrics = results_table.iloc[0].drop("model").to_dict()
    artifact = {
        "pipeline": fitted_models[best_name],
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": best_metrics,
        "categories": sorted(data["category"].dropna().unique().tolist()),
        "states": sorted(data["state"].dropna().unique().tolist()),
        "payment_methods": sorted(data["payment_method"].dropna().unique().tolist()),
        "channels": sorted(data["channel"].dropna().unique().tolist()),
        "months": sorted(data["order_month"].dropna().unique().tolist()),
        "data_rows": len(data),
        "return_rate": float(data[TARGET_COLUMN].mean()),
        "observation_cutoff": "2026-09-30",
        "data_note": (
            "Kaggle ReturnIQ simulated demo records; predictions reflect "
            "simulator patterns, not measured retailer behavior."
        ),
    }
    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(artifact, model_path)

    print(f"\nBest model by ROC-AUC: {best_name}")
    print(f"Saved trained pipeline: {model_path}")
    print(f"Saved comparison and evaluation charts: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
