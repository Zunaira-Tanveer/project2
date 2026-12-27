import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load aur cleaning
df = pd.read_csv("data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blank -> NaN
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn"])
numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
categorical = [c for c in X.columns if c not in numeric]
print("Rows:", len(df), "| Churn rate:", round(y.mean(), 3))

# 2. Sab se pehle test set alag
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Baseline accuracy:", accuracy_score(y_test, base.predict(X_test)))

# 3. Preprocessing
preprocess = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
pipe = Pipeline([("preprocess", preprocess), ("model", LogisticRegression())])

# 4. Do models ka comparison: 8 + 4 = 12 combinations x 5 folds = 60 fits
params = [
    {"model": [LogisticRegression(max_iter=1000)],
     "model__C": [0.01, 0.1, 1, 10],
     "model__class_weight": [None, "balanced"]},
    {"model": [RandomForestClassifier(n_estimators=100, random_state=42)],
     "model__max_depth": [5, 10],
     "model__class_weight": [None, "balanced"]},
]
search = GridSearchCV(pipe, params, cv=5, scoring="f1")  # classifier: stratified folds
search.fit(X_train, y_train)
print("Best params:", search.best_params_)
print("Best CV F1:", search.best_score_)

# 5. Test set sirf ek baar
pred = search.predict(X_test)
prob = search.predict_proba(X_test)[:, 1]
print("Test F1:", f1_score(y_test, pred))
print("Test ROC-AUC:", roc_auc_score(y_test, prob))
print("Test accuracy:", accuracy_score(y_test, pred))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

joblib.dump(search.best_estimator_, "model/pipeline.joblib", compress=3)
# Web form ke liye ek sample customer
X_train.head(1).to_json("model/sample.json", orient="records")
print("Saved: model/pipeline.joblib")
