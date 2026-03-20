# Customer Churn Prediction – Data Preprocessing & Feature Engineering

## Overview

This project focuses on preparing customer churn data for machine learning by applying preprocessing techniques and feature engineering.

The workflow includes:
- Data exploration
- Encoding categorical variables
- Feature scaling
- Outlier handling
- Feature engineering
- Correlation analysis

---

## Dataset

Dataset used: **customer_churn.csv**

The dataset contains:
- Customer_ID
- PaymentMethod
- Contract
- MonthlyCharges
- TotalCharges
- Tenure
- PaperlessBilling
- SeniorCitizen
- Churn (Target Variable)

---

## Project Workflow

### 1. Data Exploration
- Used `df.info()`, `df.describe()`, and `df.isnull().sum()`
- Visualized churn distribution using count plots

### 2. Encoding
- Label Encoding → PaymentMethod
- One-Hot Encoding → Contract
- Manual Encoding → Churn, PaperlessBilling

### 3. Feature Scaling
- StandardScaler → MonthlyCharges
- MinMaxScaler → Tenure

### 4. Outlier Handling
- Used IQR method to remove extreme values

### 5. Feature Engineering
Created new features:
- RevenuePerMonth
- TenureGroup
- IsLongTerm
- AvgMonthlySpend
- HighValueCustomer

### 6. Correlation Analysis
- Used heatmap to analyze relationships between features
- Identified redundant and important features

---

## Project Structure

```
Week10_ChurnPrediction
│
├── churn_prediction_pipeline.ipynb
├── customer_churn.csv
├── preprocessing_report.md
├── feature_engineering_documentation.md
├── requirements.txt
└── README.md
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## Conclusion

This project demonstrates a complete preprocessing pipeline for machine learning.

Feature engineering and data transformation improved dataset quality and prepared it for predictive modeling.
