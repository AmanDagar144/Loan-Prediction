# 📊 Customer Loan Prediction – End-to-End Machine Learning Pipeline

## 📌 Project Overview
This project implements a **complete end-to-end Machine Learning pipeline**, starting from raw data preprocessing to model deployment using **Flask**.  
The objective is to predict a customer-related target (loan/credit decision) based on demographic, financial, and behavioral attributes.

The project follows a **production-like workflow** and satisfies all requirements of an end-to-end ML assignment.

---

### Sample Features
- Demographic: Age, Region, Employment_Status  
- Financial: Annual_Income, Loan_Amount, Savings_Amount, Credit_Score  
- Behavioral: Transaction_Count, Online_Purchases, Loyalty_Score  

---

## 🔧 Technologies Used
- **Programming Language**: Python 3
- **Libraries**:
  - pandas, numpy
  - matplotlib, seaborn
  - scikit-learn
  - Flask
- **Model Storage**: Pickle
- **API Testing**: Postman / cURL

---

## 🧹 Data Cleaning
The following preprocessing steps were applied:
- Removed duplicate records
- Handled missing values:
  - Categorical features → Mode imputation
  - Numerical features → Median imputation
- Corrected data types
- Ensured the target variable remained binary and unscaled

---

## 📊 Exploratory Data Analysis (EDA)
EDA was performed to understand data distribution and relationships.

### Visualizations
- Target variable distribution
- Income distribution (Histogram)
- Loan Amount vs Target (Box plot)
- Correlation heatmap

### Key Insights
- Financial features such as income and credit score strongly influence the target
- Some numerical features show strong correlations
- Outliers exist in monetary variables

---

## 🧠 Feature Engineering
The following feature engineering techniques were applied:
- Label Encoding for categorical variables
- Feature Scaling using StandardScaler (excluding target)
- New feature creation:
  - `Total_Wealth = Annual_Income + Savings_Amount`
  - `Digital_Ratio = Online_Purchases / Transaction_Count`

---

## 🤖 Model Training
Two classification models were trained:

1. **Logistic Regression**
2. **Random Forest Classifier**

### Train-Test Split
- Training set: 80%
- Testing set: 20%

---

## 📈 Model Evaluation
Models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

### Best Model
**Random Forest Classifier** was selected due to:
- Higher F1-score
- Better ROC-AUC
- Ability to capture non-linear relationships

---

## 🚀 Model Deployment (Flask)
The trained model was deployed using **Flask**.

