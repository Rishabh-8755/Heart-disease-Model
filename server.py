from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import base64

from model import predict, compare_models

app = Flask(__name__)
CORS(app)

# ===============================
# SERVER STARTUP & MODEL TRAINING
# ===============================

print("Initializing server and training models...")
print("This may take a few minutes for hyperparameter tuning...")

# CSV file must be in SAME directory as server.py
CSV_PATH = "uci_heart_disease_cleaned.csv"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

# Train and select best model
model, scaler, metrics, feature_names = compare_models(CSV_PATH)

print("\n===================================")
print(f"Server ready with {metrics['model_type']} model")
print(f"Accuracy : {metrics['accuracy']:.4f}")
print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
print("===================================\n")


# ==========
# API ROUTES
# ==========

@app.route("/metrics", methods=["GET"])
def get_metrics():
    return jsonify(metrics)


@app.route("/predict", methods=["POST"])
def make_prediction():
    data = request.json

    user_input = [[
        data["age"],
        data["sex"],
        data["cp"],
        data["trestbps"],
        data["chol"],
        data["fbs"],
        data["restecg"],
        data["thalach"],
        data["exang"],
        data["oldpeak"],
        data["slope"],
        data["ca"],
        data["thal"]
    ]]

    pred, prob, confidence = predict(model, scaler, user_input)

    return jsonify({
        "prediction": int(pred),
        "probability": float(prob),
        "confidence": float(confidence)
    })


@app.route("/analytics", methods=["GET"])
def get_analytics():
    analytics_path = "model_analytics.png"

    if not os.path.exists(analytics_path):
        return jsonify({"error": "Analytics image not found"}), 404

    with open(analytics_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

    return jsonify({
        "image": f"data:image/png;base64,{img_base64}"
    })


@app.route("/feature_importance", methods=["GET"])
def feature_importance():
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])

    indices = np.argsort(importances)[::-1]

    return jsonify([
        {
            "feature": feature_names[i],
            "importance": float(importances[i])
        }
        for i in indices
    ])


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_type": metrics["model_type"],
        "accuracy": metrics["accuracy"]
    })


# ==========
# RUN SERVER
# ==========
if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
