import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

# =====================
# GLOBAL CONFIG
# =====================
sns.set_style("whitegrid")
IMAGE_PATH = "model_analytics.png"


# =====================
# VISUALIZATIONS
# =====================
def create_visualizations(model, X_train, X_test, y_train, y_test, feature_names):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    fig = plt.figure(figsize=(20, 12))

    # Confusion Matrix
    ax1 = plt.subplot(2, 4, 1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax1)
    ax1.set_title("Confusion Matrix")

    # ROC Curve
    ax2 = plt.subplot(2, 4, 2)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax2.plot([0, 1], [0, 1], "--")
    ax2.legend()
    ax2.set_title("ROC Curve")

    # Precision Recall
    ax3 = plt.subplot(2, 4, 3)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ax3.plot(recall, precision)
    ax3.set_title("Precision-Recall Curve")

    # Feature Importance
    ax4 = plt.subplot(2, 4, 4)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])

    idx = np.argsort(importances)[::-1][:10]
    ax4.barh(range(len(idx)), importances[idx])
    ax4.set_yticks(range(len(idx)))
    ax4.set_yticklabels([feature_names[i] for i in idx])
    ax4.invert_yaxis()
    ax4.set_title("Top Features")

    # Metrics text
    ax5 = plt.subplot(2, 4, 5)
    ax5.axis("off")

    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = accuracy_score(y_test, y_pred)

    text = f"""
Accuracy : {accuracy:.4f}
ROC-AUC  : {roc_auc:.4f}

Class 1 Precision : {report['1']['precision']:.4f}
Class 1 Recall    : {report['1']['recall']:.4f}
F1 Score          : {report['1']['f1-score']:.4f}
"""
    ax5.text(0.1, 0.5, text, fontsize=11, family="monospace")

    plt.tight_layout()
    plt.savefig(IMAGE_PATH, dpi=150)
    plt.close()

    cv_scores = cross_val_score(model, X_train, y_train, cv=5)

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "f1_score": float(report["1"]["f1-score"]),
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std())
    }


# =====================
# TRAIN MODEL
# =====================
def train_model(csv_path="uci_heart_disease_cleaned.csv", model_type="logistic"):

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    X = df.drop("target", axis=1)
    y = df["target"]

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if model_type == "logistic":
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
        params = {"C": [0.01, 0.1, 1, 10]}

    elif model_type == "random_forest":
        model = RandomForestClassifier(class_weight="balanced")
        params = {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20]
        }

    else:
        model = GradientBoostingClassifier()
        params = {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1]
        }

    grid = GridSearchCV(
        model,
        params,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    metrics = create_visualizations(
        best_model,
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names
    )

    metrics["best_params"] = grid.best_params_
    metrics["model_type"] = model_type

    return best_model, scaler, metrics, feature_names


# =====================
# PREDICTION
# =====================
def predict(model, scaler, user_input):

    user_input = np.array(user_input, dtype=float)
    user_input = scaler.transform(user_input)

    prob = model.predict_proba(user_input)[0][1]
    prob = float(np.clip(prob, 0.01, 0.99))

    pred = 1 if prob >= 0.6 else 0
    confidence = abs(prob - 0.5) * 2

    return pred, prob, confidence


# =====================
# COMPARE MODELS
# =====================
def compare_models(csv_path="uci_heart_disease_cleaned.csv"):

    results = {}
    models = ["logistic", "random_forest", "gradient_boosting"]

    for m in models:
        model, scaler, metrics, features = train_model(csv_path, m)
        results[m] = (model, scaler, metrics, features)

    best = max(results, key=lambda k: results[k][2]["roc_auc"])
    return results[best]
