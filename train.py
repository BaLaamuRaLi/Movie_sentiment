import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import TextCleaner


def train():
    # 1. Load dataset
    data_path = "data/IMDB Dataset.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. Please place 'IMDB Dataset.csv' inside the data/ folder."
        )

    print("Loading IMDb dataset...")
    df = pd.read_csv(data_path)
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # 2. Hyperparameters (easy to tweak and compare in MLflow)
    params = {
        "max_features": 50000,
        "ngram_range": (1, 2),  # Captures unigrams ("good") AND bigrams ("not good")
        "C": 1.0,
        "max_iter": 1000,
    }

    # 3. Set up MLflow experiment
    mlflow.set_experiment("IMDB_Sentiment_Analysis")

    with mlflow.start_run(run_name="LogReg_TFIDF_Baseline"):
        print("Building and training unified pipeline...")
        pipeline = Pipeline(
            [
                ("cleaner", TextCleaner()),
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=params["max_features"],
                        ngram_range=params["ngram_range"],
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=params["C"], max_iter=params["max_iter"], random_state=42
                    ),
                ),
            ]
        )

        # Train the entire pipeline
        pipeline.fit(X_train, y_train)

        # 4. Evaluate on test set
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        }

        print(f"Training complete! Metrics: {metrics}")

        # 5. Log parameters, metrics & versioned model to MLflow
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="sentiment_pipeline",
            registered_model_name="IMDBSentimentClassifier",
            serialization_format="cloudpickle",
        )

        # 6. Export local .pkl artifact for Streamlit & Pytest
        os.makedirs("models", exist_ok=True)
        model_path = "models/sentiment_pipeline.pkl"
        joblib.dump(pipeline, model_path)
        print(f"Saved complete pipeline to '{model_path}'")


if __name__ == "__main__":
    train()
