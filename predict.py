import joblib
import pandas as pd

model = joblib.load("model/pipeline.joblib")
row = pd.read_json("model/sample.json")  # values badalne ke liye: row["tenure"] = 2

print("Churn probability:", round(model.predict_proba(row)[0][1], 3))
print("Prediction:", "Will leave" if model.predict(row)[0] == 1 else "Will stay")
