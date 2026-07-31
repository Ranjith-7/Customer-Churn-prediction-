# Customer Churn Prediction

A Machine Learning web application that predicts whether a telecom customer is likely to churn based on customer demographics, account information, and subscribed services.

The application is built using **Python**, **XGBoost**, **Flask**, and deployed with a simple web interface.

---

## Project Overview

Customer churn is one of the biggest challenges for telecom companies. This project uses machine learning to identify customers who are likely to leave the company, enabling businesses to take proactive retention measures.

---

## Features

- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- XGBoost Classifier
- Hyperparameter Tuning using RandomizedSearchCV
- Flask Web Application
- Churn Probability Prediction
- User-Friendly Interface

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Flask
- Joblib
- HTML
- CSS

---

## Dataset

IBM Telco Customer Churn Dataset

The dataset contains customer information such as:

- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Internet Service
- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming TV
- Streaming Movies
- Contract Type
- Payment Method
- Monthly Charges
- Total Charges

Target Variable:

- Churn (Yes / No)

---

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering
5. Encoding Categorical Features
6. Model Training
7. Hyperparameter Tuning
8. Model Evaluation
9. Model Saving
10. Flask Deployment

---

## Model Used

XGBoost Classifier

Hyperparameter tuning was performed using RandomizedSearchCV.

---

## Model Performance

| Metric | Score |
|---------|--------|
| Accuracy | 81.19% |
| Precision | 67.64% |
| Recall | 55.49% |
| F1 Score | 60.97% |
| ROC-AUC | 86.21% |

---

## Project Structure

```
Customer_Churn_Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── model/
│   ├── xgboost_churn_model.pkl
│   └── feature_names.pkl
│
├── templates/
│   ├── index.html
│   └── result.html
│
└── static/
    └── style.css
```

---

## Installation

Clone the repository

```bash
git clone <repository-url>
```

Move into the project directory

```bash
cd Customer_Churn_Prediction
```

Install the required packages

```bash
pip install -r requirements.txt
```

Run the Flask application

```bash
python app.py
```

Open your browser and visit

```
http://127.0.0.1:5000
```

---

## Future Improvements

- Deploy on Render
- Add SHAP Explainability
- Add Model Monitoring
- Improve UI using Bootstrap
- Add Docker Support
- Deploy REST API

---

## Author

**Ranjith Kumar**

Machine Learning Enthusiast

---

## License

This project is developed for educational and portfolio purposes.
