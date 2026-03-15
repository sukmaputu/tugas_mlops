from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
encoders = joblib.load("mapping.pkl")


@app.route("/")
def home():
    return "FraudShield API Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    df = pd.DataFrame([data])

    for col in encoders:

        if col in df.columns:

            le = encoders[col]

            def safe_encode(x):
                if x in le.classes_:
                    return le.transform([x])[0]
                else:
                    return -1

            df[col] = df[col].apply(safe_encode)

    prediction = model.predict(df)[0]

    result = "Fraud" if prediction == 1 else "Normal"

    return jsonify({"prediction": result})


if __name__ == "__main__":
    app.run(debug=True)