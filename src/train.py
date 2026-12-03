
import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "artifacts" / "model.joblib"

# MongoDB configuration
load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")

DATABASE_NAME = "Proj1"
COLLECTION_NAME = "Proj1-Data"


def load_data():

    if not MONGODB_URI:
        raise ValueError("MONGODB_URI not found in environment")

    client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=10000
    )

    try:
        client.admin.command("ping")

        collection = client[DATABASE_NAME][COLLECTION_NAME]

        projection = {
            "_id": 0,
            "id": 1,
            "Gender": 1,
            "Age": 1,
            "Driving_License": 1,
            "Region_Code": 1,
            "Previously_Insured": 1,
            "Vehicle_Age": 1,
            "Vehicle_Damage": 1,
            "Annual_Premium": 1,
            "Policy_Sales_Channel": 1,
            "Vintage": 1,
            "Response": 1
        }

        cursor = collection.find(
            {},
            projection
        ).batch_size(5000)

        df = pd.DataFrame.from_records(cursor)

        print(f"Loaded {len(df)} records from MongoDB")

        return df

    finally:
        client.close()


def train_model():

    # Load dataset
    df = load_data()

    # Separate features and target
    X = df.drop(columns=["id", "Response"])
    y = df["Response"]

    # Identify categorical and numerical columns
    categorical_features = [
        "Gender",
        "Vehicle_Age",
        "Vehicle_Damage"
    ]

    numerical_features = [
        col for col in X.columns
        if col not in categorical_features
    ]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    # Model pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced"
            )
        )
    ])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train
    pipeline.fit(X_train, y_train)

    # Evaluate
    predictions = pipeline.predict(X_test)

    print(classification_report(y_test, predictions))

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
