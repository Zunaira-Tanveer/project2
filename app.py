import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
folder = Path(__file__).parent / "model"
model = joblib.load(folder / "pipeline.joblib")
sample = json.loads((folder / "sample.json").read_text())[0]

# Dropdown options saved encoder se
prep = model.named_steps["preprocess"]
columns = prep.transformers_[1][2]  # categorical column names
encoder = prep.named_transformers_["cat"].named_steps["encoder"]
options = {c: list(v) for c, v in zip(columns, encoder.categories_)}


@app.get("/")
def home():
    return render_template("index.html", sample=sample, options=options)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or any(c not in data for c in sample):
        return jsonify(error=f"Send JSON with: {list(sample)}"), 400
    try:
        row = pd.DataFrame([{c: data[c] for c in sample}])
        for c in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
            row[c] = pd.to_numeric(row[c])
        prob = float(model.predict_proba(row)[0][1])
    except (ValueError, TypeError):
        return jsonify(error="Invalid value"), 400
    return jsonify(churn=int(prob >= 0.5), probability=round(prob, 3))


if __name__ == "__main__":
    app.run(debug=True)
