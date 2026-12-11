
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import StratifiedGroupKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import make_scorer, roc_auc_score

# Load training data
train = pd.read_csv("dataset/dataset/train_data.txt", header=None)

X = train.iloc[:, 1:27]
y = train.iloc[:, 28]
groups = train.iloc[:, 0]

# Create SVM pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="rbf", class_weight="balanced"))
])

# Parameters to test
parameters = {
    "model__C": [0.1, 1, 10, 100],
    "model__gamma": ["scale", 0.01, 0.1, 1]
}

# Participant-based validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Tune SVM
search = GridSearchCV(
    pipeline,
    parameters,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

search.fit(X, y, groups=groups)

best_model = search.best_estimator_

# Evaluate selected model
scores = cross_validate(
    best_model,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    n_jobs=-1
)

print("\nIMPROVED SVM MODEL RESULTS")
print("Best Parameters:", search.best_params_)
print("Accuracy:", round(scores["test_accuracy"].mean(), 4))
print("Precision:", round(scores["test_precision"].mean(), 4))
print("Recall:", round(scores["test_recall"].mean(), 4))
print("F1 Score:", round(scores["test_f1"].mean(), 4))
print("ROC-AUC:", round(scores["test_roc_auc"].mean(), 4))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/improved_svm_model.joblib")

print("\nImproved SVM model saved successfully!")
