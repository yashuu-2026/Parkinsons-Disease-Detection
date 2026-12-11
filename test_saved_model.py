
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/best_model.joblib")

# Load training data for a temporary prediction check
data = pd.read_csv(
    "dataset/dataset/train_data.txt",
    header=None
)

# Select one sample
X_sample = data.iloc[0:1, 1:27]

# Make prediction
prediction = model.predict(X_sample)

print("Predicted class:", prediction[0])
print("Actual class:", data.iloc[0, 28])

print("\nModel loaded and prediction completed successfully!")
