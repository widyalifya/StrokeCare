# 🧠 StrokeCare – Stroke Prediction System

<p align="center">
  A Machine Learning-Based Web Application for Stroke Risk Prediction
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask" />
  <img src="https://img.shields.io/badge/Bootstrap-5-purple?logo=bootstrap" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" />
</p>

---

## 📌 About The Project

**StrokeCare** is a web-based application developed to predict potential stroke risk based on patient characteristics using Machine Learning algorithms.

This project was developed as part of an academic **Data Mining** project to compare the performance of several classification algorithms.

## ✨ Features

| Feature | Description |
|---|---|
| 🩺 Stroke Prediction | Predicts potential stroke risk based on patient data |
| 📊 Dashboard | Displays model evaluation information |
| 🤖 Model Comparison | Compares multiple Machine Learning algorithms |
| 📈 Data Visualization | Presents dataset distribution |
| 💬 Chatbot | Provides general information through a Rule-Based system |
| 🎨 Healthcare UI | Clean interface with healthcare-inspired design |

## 🤖 Machine Learning Algorithms

This project uses four classification algorithms:

| Algorithm | Description |
|---|---|
| K-Nearest Neighbors (KNN) | Classification based on nearest neighbors |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning using multiple decision trees |
| XGBoost | Gradient boosting-based classification |

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **CSS Framework:** Bootstrap 5
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Visualization:** Chart.js

## 📂 Project Structure

```text
StrokeCare/
│
├── app.py
├── requirements.txt
├── README.md
├── healthcare-dataset-stroke-data.csv
├── dataset_distribution.json
├── model_evaluation.json
│
├── model/
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   ├── random_forest.pkl
│   └── model_stroke_xgboost.pkl
│
├── xgboost_model/
│   ├── xgb_model.json
│   └── xgb_preprocessor.pkl
│
├── static/
│   ├── css/
│   └── js/
│
└── templates/
    ├── base.html
    ├── index.html
    ├── prediction.html
    ├── result.html
    ├── evaluation.html
    ├── dataset.html
    └── about.html
```

## 🚀 Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd StrokeCare
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment**

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
python app.py
```

**7. Open in your browser**

```text
http://127.0.0.1:5000
```

## ⚠️ Disclaimer

StrokeCare is an academic project developed for educational and research purposes only. The prediction results are not a medical diagnosis and should not replace professional medical advice.

---

<p align="center">
  <b>StrokeCare – Applying Machine Learning for Stroke Risk Prediction</b>
  <br>
  Developed as an Academic Data Mining Project
</p>