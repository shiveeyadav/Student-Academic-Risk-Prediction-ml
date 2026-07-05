import os
import joblib
import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


os.makedirs("artifacts", exist_ok=True)


def load_dataset():
    student_performance = fetch_ucirepo(id=320)

    X = student_performance.data.features
    y = student_performance.data.targets

    df = pd.concat([X, y], axis=1)

    return df


def create_target(df):
    df = df.copy()

    df["risk_status"] = df["G3"].apply(lambda marks: "At Risk" if marks < 10 else "Not At Risk")

    return df


def prepare_features(df):
    selected_features = [
        "school",
        "sex",
        "age",
        "address",
        "famsize",
        "Pstatus",
        "Medu",
        "Fedu",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "traveltime",
        "studytime",
        "failures",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences"
    ]

    X = df[selected_features]
    y = df["risk_status"]

    return X, y, selected_features


def build_preprocessor(X):
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numerical_cols)
        ]
    )

    return preprocessor


def evaluate_model(model_name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="At Risk", zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label="At Risk", zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label="At Risk", zero_division=0)

    print("\nModel:", model_name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_at_risk": precision,
        "recall_at_risk": recall,
        "f1_at_risk": f1
    }


def get_feature_importance(best_model, selected_features):
    try:
        preprocessor = best_model.named_steps["preprocessor"]
        classifier = best_model.named_steps["classifier"]

        cat_features = preprocessor.named_transformers_["cat"].get_feature_names_out()
        num_features = preprocessor.transformers_[1][2]

        all_features = list(cat_features) + list(num_features)

        if hasattr(classifier, "feature_importances_"):
            importance_values = classifier.feature_importances_

            feature_importance_df = pd.DataFrame({
                "feature": all_features,
                "importance": importance_values
            }).sort_values(by="importance", ascending=False)

            feature_importance_df.to_csv("artifacts/feature_importance.csv", index=False)

            print("\nTop 10 Important Features:")
            print(feature_importance_df.head(10))

    except Exception as e:
        print("Feature importance could not be created:", e)


def main():
    print("Loading dataset...")
    df = load_dataset()

    print("Dataset shape:", df.shape)

    df = create_target(df)

    print("\nTarget Distribution:")
    print(df["risk_status"].value_counts())

    X, y, selected_features = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessor = build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    results = []
    trained_models = {}

    for model_name, classifier in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        pipeline.fit(X_train, y_train)

        result = evaluate_model(model_name, pipeline, X_test, y_test)
        results.append(result)
        trained_models[model_name] = pipeline

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="f1_at_risk", ascending=False)

    print("\nModel Comparison:")
    print(results_df)

    results_df.to_csv("artifacts/model_metrics.csv", index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]

    print("\nBest Model:", best_model_name)

    joblib.dump(best_model, "artifacts/student_risk_model.pkl")
    joblib.dump(selected_features, "artifacts/selected_features.pkl")

    get_feature_importance(best_model, selected_features)

    print("\nModel saved successfully in artifacts/student_risk_model.pkl")


if __name__ == "__main__":
    main()