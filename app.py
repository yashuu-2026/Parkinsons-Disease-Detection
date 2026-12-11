
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/best_model.joblib")

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        try:
            features = []

            for i in range(26):
                value = float(request.form[f"feature{i+1}"])
                features.append(value)

            prediction = model.predict([features])[0]

            if prediction == 1:
                result = "Parkinson's Disease"
            else:
                result = "Healthy"

        except ValueError:
            result = "Please enter valid numerical values."

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
