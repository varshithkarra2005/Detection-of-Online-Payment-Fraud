import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
import joblib

# Load dataset
data = pd.read_csv('filtered_new_file.csv')

# One-hot encode 'type'
data = pd.concat([data, pd.get_dummies(data['type'], drop_first=True)], axis=1)

# Define features and target
X = data.drop(['isFraud', 'type', 'nameOrig', 'nameDest'], axis=1)
y = data['isFraud']

# Models dictionary
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "CatBoost": CatBoostClassifier(verbose=0),
    "LightGBM": LGBMClassifier()
}

def get_proba(model, X, model_name):
    if model_name == "Isolation Forest":
        scores = model.decision_function(X)
        return (scores - scores.min()) / (scores.max() - scores.min())
    elif hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    else:
        return model.predict(X).astype(float)

def print_detailed_metrics(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    print(f"Precision: {precision:.9f}")
    print(f"Recall:    {recall:.9f}")
    print(f"F1 Score:  {f1:.9f}")
    print(f"Accuracy:  {acc:.9f}")

# Cross-validation setup
skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=42)

model_train_preds = {name: [] for name in models}
model_test_preds = {name: [] for name in models}
true_labels = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    true_labels.append(y_test)

    for name, model in models.items():
        print(f"Training {name} on fold {fold + 1}...")

        if name == "Logistic Regression":
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            model.fit(X_train_scaled, y_train)
            y_test_proba = get_proba(model, X_test_scaled, name)
        else:
            model.fit(X_train, y_train)
            y_test_proba = get_proba(model, X_test, name)

        model_test_preds[name].extend(y_test_proba)

        # Fold-wise confusion matrix
        y_pred_binary = (np.array(y_test_proba) > 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred_binary)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap='Blues')
        plt.title(f"{name} - Fold {fold + 1} Confusion Matrix")
        plt.show()

# Final evaluation of each model
y_all = pd.concat(true_labels).reset_index(drop=True)

for name, preds in model_test_preds.items():
    print(f"\n{name}:")
    y_pred_binary = (np.array(preds) > 0.5).astype(int)
    cm = confusion_matrix(y_all, y_pred_binary)
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(cmap='Blues')
    plt.title(f"{name} - Confusion Matrix")
    plt.show()

    roc_auc = roc_auc_score(y_all, preds)
    print("ROC AUC:", roc_auc)

    print("\nDetailed Classification Metrics:")
    print_detailed_metrics(y_all, y_pred_binary)

# Ensemble model
ensemble_inputs = np.vstack([model_test_preds[name] for name in models]).T
ensemble_model = RandomForestClassifier(random_state=42)
ensemble_model.fit(ensemble_inputs, y_all)
ensemble_preds = ensemble_model.predict(ensemble_inputs)

ensemble_cm = confusion_matrix(y_all, ensemble_preds)
ConfusionMatrixDisplay(confusion_matrix=ensemble_cm).plot(cmap='Blues')
plt.title("Ensemble Model - Confusion Matrix")
plt.show()

print("\nEnsemble Model - Detailed Classification Metrics:")
ensemble_roc_auc = roc_auc_score(y_all, ensemble_preds)
print("Ensemble ROC AUC:", ensemble_roc_auc)
print_detailed_metrics(y_all, ensemble_preds)

# Save individual models
for name, model in models.items():
    joblib.dump(model, f"{name.replace(' ', '_')}.pkl")

# Save ensemble model and scaler (if used)
joblib.dump(ensemble_model, "ensemble_model.pkl")

if 'scaler' in locals():
    joblib.dump(scaler, "scaler.pkl")

# Save model input columns
joblib.dump(X.columns.tolist(), "model_columns.pkl")
