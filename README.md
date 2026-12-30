# Loan Approval Prediction using Machine Learning

## Project Overview
This project predicts whether a loan application will be approved or rejected using Logistic Regression.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression
- Streamlit
- Joblib

## Features
- Accepts applicant details through a Streamlit web application.
- Preprocesses applicant information.
- Uses a trained Logistic Regression model.
- Displays the loan approval prediction.

## Machine Learning Workflow
1. Data Collection
2. Data Preprocessing
3. Feature Encoding
4. Model Training
5. Model Evaluation
6. Prediction

## Project Files
- `Loan-Approval-Prediction.csv` – Dataset used for training and testing the model.
- `app.py` – Streamlit application.
- `loan_model.pkl` – Trained Logistic Regression model.
- `preprocessor.pkl` – Data preprocessing object.
- `requirements.txt` – Required Python libraries.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```
