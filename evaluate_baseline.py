"""Train a fresh benchmark without modifying the saved dashboard model."""
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    data = pd.read_csv(Path(__file__).parent / "data" / "cleaned_dataset.csv")
    y = data.pop("churn")
    if set(y.unique()) != {"Yes", "No"}:
        raise ValueError("Expected Yes and No in the churn column")
    data = data.drop(columns=["customerid"])
    train, test, labels, truth = train_test_split(
        data, y == "Yes", stratify=y, test_size=0.2, random_state=42
    )
    numeric = train.select_dtypes(include="number").columns.tolist()
    categorical = [col for col in train if col not in numeric]
    features = make_column_transformer(
        (StandardScaler(), numeric),
        (OneHotEncoder(handle_unknown="ignore"), categorical),
    )
    models = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Logistic": make_pipeline(features, LogisticRegression(max_iter=1000)),
    }
    print(f"{len(train)} training rows, {len(test)} test rows, {truth.sum()} positives")
    print("Model       Accuracy  Precision  Recall  F1")
    for name, model in models.items():
        pred = model.fit(train, labels).predict(test)
        print(f"{name:10}  {accuracy_score(truth, pred):.3f}     "
              f"{precision_score(truth, pred, zero_division=0):.3f}      "
              f"{recall_score(truth, pred):.3f}   {f1_score(truth, pred):.3f}")


if __name__ == "__main__":
    main()
