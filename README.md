# Telecom Customer Churn Prediction

## Run (Python 3.11 or newer)
    pip install -r requirements.txt
    python train.py
    python predict.py
    python app.py        # http://127.0.0.1:5000

## API (Postman)
POST http://127.0.0.1:5000/predict, Body > raw > JSON: copy the object inside model/sample.json

## Results (test set)
F1 0.614, ROC-AUC 0.841, accuracy 0.738 (CV F1 0.633)

Data: IBM Telco Customer Churn (github.com/IBM/telco-customer-churn-on-icp4d)
## Why this project matters?
This project matters because it helps businesses identify customers who are likely to leave their services. By understanding customer behavior and churn patterns, companies can improve their services, keep existing customers satisfied, and reduce customer loss.
