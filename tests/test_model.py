
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "artifacts" / "model.joblib"


def test_model_exists():
    assert MODEL_PATH.exists()


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "Gender": "Male",
        "Age": 35,
        "Driving_License": 1,
        "Region_Code": 28.0,
        "Previously_Insured": 0,
        "Vehicle_Age": "1-2 Year",
        "Vehicle_Damage": "Yes",
        "Annual_Premium": 35000.0,
        "Policy_Sales_Channel": 124.0,
        "Vintage": 150
    }])

    prediction = model.predict(sample)

    assert prediction[0] in [0, 1]
