import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix

# Load saved models and metadata
model_columns = joblib.load("model_columns.pkl")
ensemble_model = joblib.load("ensemble_model.pkl")
scaler = joblib.load("scaler.pkl")

models = {
    "Logistic_Regression": joblib.load("Logistic_Regression.pkl"),
    "XGBoost": joblib.load("XGBoost.pkl"),
    "CatBoost": joblib.load("CatBoost.pkl"),
    "LightGBM": joblib.load("LightGBM.pkl")
}

def get_proba(model, X, model_name):
    if model_name == "Isolation_Forest":
        scores = model.decision_function(X)
        return (scores - scores.min()) / (scores.max() - scores.min())
    elif hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    else:
        return model.predict(X).astype(float)

# Load the dataset
sample_df = pd.read_csv("sampled_dataset.csv")

# Keep the target column ('isFraud') for later comparison but don't use it for prediction
true_labels = sample_df['isFraud']

# Drop the 'isFraud' column for model prediction
sample_df = sample_df.drop(columns=['isFraud'], errors='ignore')

# One-hot encode 'type'
sample_df = pd.concat([sample_df, pd.get_dummies(sample_df['type'], drop_first=True)], axis=1)

# Drop other unnecessary columns for prediction
sample_df = sample_df.drop(['type', 'nameOrig', 'nameDest'], axis=1, errors='ignore')

# Align input with training features
sample_df = sample_df.reindex(columns=model_columns, fill_value=0)

# Apply scaling to the features
input_scaled = scaler.transform(sample_df)

# Get base model probabilities
base_model_outputs = []
for name, model in models.items():
    if name == "Logistic_Regression":
        proba = get_proba(model, input_scaled, name)
    else:
        proba = get_proba(model, sample_df, name)
    base_model_outputs.append(proba)

# Predict with the ensemble model
ensemble_input = np.array(base_model_outputs).T  # Transpose to have features as rows
ensemble_predictions = ensemble_model.predict(ensemble_input)
ensemble_predicted_probs = ensemble_model.predict_proba(ensemble_input)[:, 1]

# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(true_labels, ensemble_predictions).ravel()

# Print results
print(f"\nEnsemble Model Performance on All Rows:")
print(f"True Positives (TP): {tp}")
print(f"True Negatives (TN): {tn}")
print(f"False Positives (FP): {fp}")
print(f"False Negatives (FN): {fn}")
print(f"Accuracy: {(tp + tn) / (tp + tn + fp + fn):.4f}")
print(f"Fraud Probability (mean): {ensemble_predicted_probs.mean():.4f}")