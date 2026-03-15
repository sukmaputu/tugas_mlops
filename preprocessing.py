import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


df = pd.read_csv("FraudShield_Banking_Data.csv")

df = df.drop(columns=["Transaction_ID", "Customer_ID"])

for col in df.columns:
    
    if df[col].dtype == "object":
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

label_encoders = {}

for col in df.select_dtypes(include=['object']).columns:

    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

    label_encoders[col] = le

joblib.dump(label_encoders, "mapping.pkl")

X = df.drop(columns=["Fraud_Label"])
y = df["Fraud_Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

joblib.dump(model, "model.pkl")

print("Training selesai!")