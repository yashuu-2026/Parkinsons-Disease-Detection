
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/best_model.joblib")

# Load testing dataset
test = pd.read_csv("dataset/test_data.txt", header=None)

# Select the 26 acoustic features
X_test = test.iloc[:, 1:27]

# Make predictions
predictions = model.predict(X_test)

# Display predictions
print("PREDICTION RESULTS\n")

for i, prediction in enumerate(predictions[:10]):
    if prediction == 1:
        result = "Parkinson's Disease"
    else:
        result = "Healthy"

    print(f"Record {i+1}: {result}")

print("\nTotal records:", len(predictions))
print("Predictions completed successfully!")
