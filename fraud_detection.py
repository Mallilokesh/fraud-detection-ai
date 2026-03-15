# ===============================
# IMPORT LIBRARIES
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from imblearn.combine import SMOTETomek


# ===============================
# LOAD DATASET
# ===============================

df = pd.read_csv("synthetic_transaction_dataset.csv")

print("\nDataset Preview")
print(df.head())

print("\nDataset Shape:", df.shape)


# ===============================
# CLASS DISTRIBUTION
# ===============================

print("\nClass Distribution Before Balancing:")
print(df["is_fraud"].value_counts())


# ===============================
# FEATURE ENGINEERING
# ===============================

if "transaction_amount" in df.columns and "account_balance" in df.columns:
    df["amount_ratio"] = df["transaction_amount"] / (df["account_balance"] + 1)


# ===============================
# ENCODE CATEGORICAL FEATURES
# ===============================

categorical_cols = ["geolocation", "device_id", "merchant_type", "payment_method"]

encoder = LabelEncoder()

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])


# ===============================
# FEATURES & TARGET
# ===============================

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]


# ===============================
# HANDLE CLASS IMBALANCE
# ===============================

smote = SMOTETomek(random_state=42)

X_res, y_res = smote.fit_resample(X, y)

print("\nAfter Balancing:")
print(pd.Series(y_res).value_counts())


# ===============================
# FEATURE SELECTION
# ===============================

selector = SelectKBest(score_func=f_classif, k=5)

X_res = selector.fit_transform(X_res, y_res)


# ===============================
# FEATURE SCALING
# ===============================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_res)


# ===============================
# POLYNOMIAL FEATURES
# ===============================

poly = PolynomialFeatures(degree=2, include_bias=False)

X_scaled = poly.fit_transform(X_scaled)


# ===============================
# TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y_res,
    test_size=0.2,
    random_state=42
)


# ===============================
# MODEL EVALUATION FUNCTION
# ===============================

def evaluate_model(name, model):

    print(f"\n🚀 Training {name} ...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:,1]
    else:
        y_prob = y_pred

    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print(
        f"{name}: Accuracy={acc:.4f}, Precision={pre:.4f}, Recall={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}"
    )

    return [name, acc, pre, rec, f1, auc]


# ===============================
# TRAIN MODELS
# ===============================

results = []

# Improved Logistic Regression

lr = LogisticRegression(
    max_iter=5000,
    solver="liblinear",
    class_weight="balanced",
    C=10
)

results.append(evaluate_model("Logistic Regression", lr))


# Gradient Boosting

gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3
)

results.append(evaluate_model("Gradient Boosting", gb))


# Neural Network

nn = MLPClassifier(
    hidden_layer_sizes=(64,32),
    max_iter=500
)

results.append(evaluate_model("Neural Network", nn))


# ===============================
# ENSEMBLE MODEL
# ===============================

print("\n🚀 Training Ensemble Model ...")

ensemble = VotingClassifier(
    estimators=[
        ("lr", lr),
        ("gb", gb),
        ("nn", nn)
    ],
    voting="soft"
)

ensemble.fit(X_train, y_train)

y_pred = ensemble.predict(X_test)
y_prob = ensemble.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
pre = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_prob)

print(
    f"Ensemble: Accuracy={acc:.4f}, Precision={pre:.4f}, Recall={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}"
)

results.append(["Ensemble", acc, pre, rec, f1, auc])


# ===============================
# RESULTS TABLE
# ===============================

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"]
)

print("\n📊 Model Comparison Summary:\n")

print(results_df)


# ===============================
# VISUALIZATION
# ===============================

plt.figure(figsize=(8,5))

sns.barplot(
    x="Model",
    y="F1",
    data=results_df
)

plt.title("Model F1 Score Comparison (Fast Version)")

plt.tight_layout()

plt.show()


# ===============================
# SAVE MODELS
# ===============================

joblib.dump(lr, "logistic_regression_model.pkl")
joblib.dump(gb, "gradient_boosting_model.pkl")
joblib.dump(nn, "neural_network_model.pkl")

print("\nModels saved successfully!")
