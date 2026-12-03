
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "artifacts" / "model.joblib"


def predict():

    model = joblib.load(MODEL_PATH)

    customer = pd.DataFrame([{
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

    prediction = model.predict(customer)
    probability = model.predict_proba(customer)

    print("Prediction:", prediction[0])
    print("Probability of positive response:", probability[0][1])


if __name__ == "__main__":
    predict()
