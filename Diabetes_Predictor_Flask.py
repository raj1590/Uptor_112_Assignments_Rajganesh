from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

app = Flask(__name__)

# ============================
# Step 1: Load and preprocess dataset
# ============================
DATA_PATH = "diabetes_prediction_dataset.csv"  # <-- place your dataset here
df = pd.read_csv(DATA_PATH)

# Target column is 'diabetes'
target_col = "diabetes"

# One-hot encode categorical columns
df_encoded = pd.get_dummies(df, columns=["gender", "smoking_history"], drop_first=True)

X = df_encoded.drop(target_col, axis=1)
y = df_encoded[target_col]

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ============================
# Step 2: Train models
# ============================
models = {
    "logistic": LogisticRegression(max_iter=1000),
    "decision_tree": DecisionTreeClassifier(),
    "random_forest": RandomForestClassifier(n_estimators=100),
    "svm": SVC(probability=True),
    "knn": KNeighborsClassifier(n_neighbors=5),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    joblib.dump(model, f"{name}_model.pkl")

# Save scaler and feature names
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "features.pkl")

# ============================
# Step 3: Load models for API
# ============================
loaded_models = {}
for name in models.keys():
    try:
        loaded_models[name] = joblib.load(f"{name}_model.pkl")
    except FileNotFoundError:
        print(f" {name}_model.pkl not found")

scaler = joblib.load("scaler.pkl")
expected_features = joblib.load("features.pkl")
def validate_input(data):
    try:
        # Convert input dict to DataFrame
        df_input = pd.DataFrame([data])
        # Encode categorical variables same as training
        df_input_encoded = pd.get_dummies(df_input, columns=["gender", "smoking_history"], drop_first=True)
        # Align columns with training features
        df_input_encoded = df_input_encoded.reindex(columns=expected_features, fill_value=0)
        values_scaled = scaler.transform(df_input_encoded)
        return values_scaled, None
    except Exception as e:
        return None, f"Invalid input: {e}"

# ============================
# Step 4: Flask Routes
# ============================

@app.route("/predict/<model_name>", methods=["POST"])
def predict(model_name):
    if model_name not in loaded_models:
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    data = request.get_json()
    if not data:
        return jsonify({"error": "No input data provided"}), 400

    X, error = validate_input(data)
    if error:
        return jsonify({"error": error}), 400

    model = loaded_models[model_name]
    prediction = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0].tolist() if hasattr(model, "predict_proba") else None

    return jsonify({
        "model": model_name,
        "prediction": prediction,
        "probability": proba
    })

@app.route("/metrics/<model_name>", methods=["GET"])
def metrics(model_name):
    if model_name not in loaded_models:
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    model = loaded_models[model_name]
    y_pred = model.predict(X_test)

    metrics_result = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }
    return jsonify({
        "model": model_name,
        "metrics": metrics_result
    })

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "Diabetes Prediction API",
        "available_models": list(loaded_models.keys()),
        "usage_predict": "POST to /predict/<model_name> with JSON input",
        "usage_metrics": "GET to /metrics/<model_name> for evaluation metrics"
    })

if __name__ == "__main__":
    app.run(debug=True)
