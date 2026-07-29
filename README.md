# bank-marketing-prediction-app
Bank term deposit prediction — Streamlit ML web app.
# 🏦 Bank Term Deposit Predictor

A Streamlit web application that predicts whether a bank client will subscribe to a term deposit after a marketing call, using a tuned Random Forest model trained on the UCI Bank Marketing dataset.

## 📖 Project Overview
Calling every client wastes the call centre's time and money. This project applies machine learning to predict which clients are most likely to subscribe, so the bank can prioritise its calls. Users enter a client's details and instantly receive a subscription probability and a recommended priority.

## 🎯 Objectives
- Predict term-deposit subscription using supervised machine learning (binary classification).
- Deploy the trained model as an interactive Streamlit web application.
- Help the bank target the right clients and reduce wasted calls.

## 📂 Dataset
UCI Bank Marketing Dataset (Moro, Cortez & Rita, 2014) — real data from a Portuguese bank's marketing campaigns.
Target variable: `y` (yes / no). The data is imbalanced (~11% subscribe).

## 🤖 Machine Learning Model
**Algorithm:** Random Forest (chosen after comparing Logistic Regression and Random Forest against a baseline)

**Data preprocessing:**
- Feature engineering (converted the `pdays` 999 placeholder into a `was_contacted_before` flag)
- One-Hot Encoding for categorical features

**Tuning:** RandomizedSearchCV (3 hyperparameters, max 3 values each)

**Evaluation metric:** Recall and F1 (chosen due to class imbalance)

**Final performance:** Recall 0.64, F1 0.50

## 💻 Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

## ✨ Features
- Interactive client information form
- Subscription probability display
- Priority classification (High / Medium / Low)
- Prediction history
- Responsive Streamlit interface

## 📁 Project Structure
│── streamlit_app.py

│── model.pkl

│── model_columns.pkl

│── requirements.txt

│── README.md

## 🔗 Live App
https://bank-marketing-prediction-app-x6sk2qfikk2rrcabke7j8e.streamlit.app/
