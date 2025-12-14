from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open('customer_loan_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

FEATURES = [
  "Age",
  "Customer_Segment",
  "Region",
  "Preferred_Channel",
  "Employment_Status",
  "Annual_Income",
  "Spending_Score",
  "Savings_Amount",
  "Loan_Amount",
  "Years_with_Bank",
  "Transaction_Count",
  "Online_Purchases",
  "In_Person_Purchases",
  "Customer_Tenure",
  "Credit_Score",
  "Avg_Transaction_Value",
  "Num_Bounced_Checks",
  "Account_Balance",
  "Referral_Count",
  "Loyalty_Score",
  "Has_Credit_Card",
  "Has_Loan",
  "Total_Wealth",
  "Digital_Ratio"
]

@app.route('/')
def home():
    return "Loan Prediction API is running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    df = pd.DataFrame([data])
    df_scaled = scaler.transform(df)
    prob = model.predict_proba(df_scaled)[0][1]
    prediction = 1 if prob >= 0.5 else 0

    return jsonify({
        "Prediction": prediction,
        "Risk_Probability": round(float(prob), 3)
    })

if __name__ == '__main__':
    app.run(debug=True)