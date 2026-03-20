# Customer Churn Prediction – Preprocessing Report

## Project Overview

This project focuses on preparing customer churn data for machine learning by applying structured preprocessing techniques.

The workflow includes data exploration, encoding categorical variables, scaling numerical features, handling outliers, and preparing a clean dataset for modeling.

---

# Dataset Description

Dataset: **customer_churn.csv**

The dataset contains customer-related attributes such as:

* Customer_ID
* PaymentMethod
* Contract type
* MonthlyCharges
* TotalCharges
* Tenure
* PaperlessBilling
* SeniorCitizen
* Churn (Target Variable)

---

# Data Exploration

Initial data analysis was performed using:

* `df.info()` to check data types
* `df.describe()` for statistical summary
* `df.isnull().sum()` to detect missing values

Additionally, visual analysis was performed using:

* Churn vs PaperlessBilling
* Churn vs SeniorCitizen
* Churn vs PaymentMethod
* Churn vs Contract

These visualizations helped understand patterns in customer churn behavior.

---

# Encoding Techniques

Multiple encoding methods were applied:

## Label Encoding

```python
df['PaymentMethod'] = le.fit_transform(df['PaymentMethod'])
```

Used for categorical variable with multiple categories.

---

## One-Hot Encoding

```python
df = pd.get_dummies(df, columns=['Contract'], drop_first=True)
```

Used for contract type to avoid ordinal bias.

---

## Manual Encoding

```python
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df['PaperlessBilling'] = df['PaperlessBilling'].map({'Yes': 1, 'No': 0})
```

Used for binary variables.

---

# Feature Scaling

Two scaling techniques were applied:

## StandardScaler

```python
df[['MonthlyCharges']] = scaler_std.fit_transform(df[['MonthlyCharges']])
```

Normalizes data using mean and standard deviation.

---

## MinMaxScaler

```python
df[['Tenure']] = scaler_minmax.fit_transform(df[['Tenure']])
```

Scales values between 0 and 1.

---

# Outlier Handling

Outliers were detected using the IQR method on MonthlyCharges.

Values outside acceptable range were removed to improve data quality and model stability.

---

# Data Transformation Summary

After preprocessing:

* All categorical variables are converted into numeric form
* Data is scaled appropriately
* Outliers are handled
* Dataset is ready for feature engineering

---

# Conclusion

The preprocessing pipeline ensures that the dataset is clean, structured, and suitable for machine learning models.

These steps improve data quality and help build more reliable predictive models.
