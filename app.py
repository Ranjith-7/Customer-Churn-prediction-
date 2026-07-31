from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model/xgboost_churn_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

# Constants computed from the original training data (IBM Telco Customer
# Churn dataset). These MUST match the values used when the model was
# trained, since HighMonthlyCharge / HighValueCustomer are threshold
# features derived from them.
MEDIAN_MONTHLY_CHARGES = 70.35
MEDIAN_TOTAL_CHARGES = 1397.475


def build_feature_row(form):
    """Turn raw form input into the exact 34-column feature vector the
    model was trained on (same order/encoding as feature_names.pkl)."""

    # --- raw numeric inputs ---
    tenure = float(form.get("tenure") or 0)
    monthly_charges = float(form.get("MonthlyCharges") or 0)
    total_charges = float(form.get("TotalCharges") or 0)

    # --- raw categorical inputs (as submitted by the form) ---
    gender = form.get("gender", "Female")
    senior_citizen = int(form.get("SeniorCitizen", 0))
    partner = form.get("Partner", "No")
    dependents = form.get("Dependents", "No")
    phone_service = form.get("PhoneService", "No")
    paperless_billing = form.get("PaperlessBilling", "No")
    internet_service = form.get("InternetService", "No")
    contract = form.get("Contract", "Month-to-month")
    payment_method = form.get("PaymentMethod", "Mailed check")
    multiple_lines = form.get("MultipleLines", "No phone service")
    online_security = form.get("OnlineSecurity", "No internet service")
    online_backup = form.get("OnlineBackup", "No internet service")
    device_protection = form.get("DeviceProtection", "No internet service")
    tech_support = form.get("TechSupport", "No internet service")
    streaming_tv = form.get("StreamingTV", "No internet service")
    streaming_movies = form.get("StreamingMovies", "No internet service")

    row = {name: 0 for name in feature_names}

    # --- binary columns (Yes/No, Male/Female -> 1/0), same mapping used
    #     in training ---
    row["gender"] = 1 if gender == "Male" else 0
    row["SeniorCitizen"] = senior_citizen
    row["Partner"] = 1 if partner == "Yes" else 0
    row["Dependents"] = 1 if dependents == "Yes" else 0
    row["PhoneService"] = 1 if phone_service == "Yes" else 0
    row["PaperlessBilling"] = 1 if paperless_billing == "Yes" else 0

    # --- numeric columns ---
    row["tenure"] = tenure
    row["MonthlyCharges"] = monthly_charges
    row["TotalCharges"] = total_charges

    # --- engineered features (must mirror training notebook exactly) ---
    row["AvgMonthlySpend"] = (total_charges / tenure) if tenure > 0 else 0
    row["LongTermCustomer"] = 1 if tenure >= 24 else 0
    row["HighMonthlyCharge"] = 1 if monthly_charges > MEDIAN_MONTHLY_CHARGES else 0
    row["HighValueCustomer"] = 1 if total_charges > MEDIAN_TOTAL_CHARGES else 0

    # --- one-hot encoded columns (pd.get_dummies(..., drop_first=True)) ---
    if internet_service == "Fiber optic":
        row["InternetService_Fiber optic"] = 1
    elif internet_service == "No":
        row["InternetService_No"] = 1
    # else "DSL" -> both stay 0 (dropped reference category)

    if contract == "One year":
        row["Contract_One year"] = 1
    elif contract == "Two year":
        row["Contract_Two year"] = 1
    # else "Month-to-month" -> reference category

    if payment_method == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1
    elif payment_method == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1
    elif payment_method == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1
    # else "Bank transfer (automatic)" -> reference category

    if multiple_lines == "No phone service":
        row["MultipleLines_No phone service"] = 1
    elif multiple_lines == "Yes":
        row["MultipleLines_Yes"] = 1
    # else "No" -> reference category

    for field_value, col_prefix in [
        (online_security, "OnlineSecurity"),
        (online_backup, "OnlineBackup"),
        (device_protection, "DeviceProtection"),
        (tech_support, "TechSupport"),
        (streaming_tv, "StreamingTV"),
        (streaming_movies, "StreamingMovies"),
    ]:
        if field_value == "No internet service":
            row[f"{col_prefix}_No internet service"] = 1
        elif field_value == "Yes":
            row[f"{col_prefix}_Yes"] = 1
        # else "No" -> reference category

    # Return as a single-row DataFrame in the exact column order the
    # model expects.
    return pd.DataFrame([row], columns=feature_names)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    df = build_feature_row(request.form)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    if prediction == 1:
        result = "Customer is likely to Churn"
    else:
        result = "Customer is likely to Stay"

    return render_template(
        "result.html",
        prediction=result,
        probability=round(probability * 100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)
