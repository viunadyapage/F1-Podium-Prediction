# 🏎️ F1 Podium Prediction

## Overview

This project aims to predict whether a Formula 1 driver will finish on the podium using machine learning classification algorithms. The study compares the performance of Decision Tree, Random Forest, Random Forest (Hyperparameter Tuning), and Gradient Boosting to determine the best-performing model.

A Streamlit web application is also developed to provide an interactive interface for predicting podium outcomes based on race and driver information.

---

## Features

* Exploratory Data Analysis (EDA)
* Data Preprocessing
* Feature Importance Analysis
* Model Comparison

  * Decision Tree
  * Random Forest
  * Random Forest (Tuned)
  * Gradient Boosting
* Interactive Prediction using Streamlit

---

## Dataset

Formula 1 World Championship Dataset (1950–2020)

Source:
https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020

---

## Best Model

**Gradient Boosting**

Performance:

* Accuracy : **91.71%**
* Precision : **74.02%**
* Recall : **63.51%**
* F1 Score : **68.36%**

---

## Project Structure

```
F1-Podium-Prediction/
│
├── app.py
├── notebook.ipynb
├── f1_podium_model.pkl
├── label_encoder.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone this repository.

```bash
git clone https://github.com/your-username/F1-Podium-Prediction.git
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Run the Streamlit application.

```bash
streamlit run app.py
```

---

## Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Streamlit
* Joblib

---

## Author
Nadya Tirta
