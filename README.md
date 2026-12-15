# 🧠 StrokeCare – Stroke Prediction System

\<p align="center">   A Machine Learning-Based Web Application for Stroke Risk Prediction and Analysis \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python](https://img.shields.io/badge/Python-3.x-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)" />   \<img src="[https://img.shields.io/badge/Bootstrap-5-purple?logo=bootstrap](https://img.shields.io/badge/Bootstrap-5-purple?logo=bootstrap)" />   \<img src="[https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)" />   \<img src="[https://img.shields.io/badge/XGBoost-Model-red?logo=xgboost](https://img.shields.io/badge/XGBoost-Model-red?logo=xgboost)" />   \<img src="[https://img.shields.io/badge/Google%20Gemini-AI-blue?logo=google](https://img.shields.io/badge/Google%20Gemini-AI-blue?logo=google)" /> \</p>

---

## 📌 About The Project

**StrokeCare** is a web-based application developed to predict potential stroke risk based on patient characteristics using Machine Learning algorithms.

This project was developed as part of an academic **Data Mining** project to compare the performance of several classification algorithms and explore the application of Artificial Intelligence in supporting data analysis.

StrokeCare provides an integrated platform for stroke risk prediction, model evaluation, dataset visualization, and AI-powered research assistance.

## ✨ Features

| Feature               | Description                                                                                         |
| --------------------- | --------------------------------------------------------------------------------------------------- |
| 🩺 Stroke Prediction  | Predicts potential stroke risk based on patient data                                                |
| 📊 Dashboard          | Displays model performance and evaluation metrics                                                   |
| 🤖 Model Comparison   | Compares four Machine Learning classification algorithms                                            |
| 📈 Data Visualization | Presents dataset distribution and analysis                                                          |
| 💬 Chatbot            | Provides general information through a Rule-Based system                                            |
| 🧠 AI Studio          | Gemini-powered assistant for dataset analysis, model evaluation, and feature importance explanation |
| 🎨 Healthcare UI      | Clean and responsive interface with healthcare-inspired design                                      |

## 🤖 Machine Learning Algorithms

This project implements four classification algorithms:

| Algorithm                 | Description                                     |
| ------------------------- | ----------------------------------------------- |
| K-Nearest Neighbors (KNN) | Classification based on nearest neighbors       |
| Decision Tree             | Tree-based classification                       |
| Random Forest             | Ensemble learning using multiple decision trees |
| XGBoost                   | Gradient boosting-based classification          |

The models are evaluated using several performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC

## 🧠 AI Studio – Google Gemini Integration

StrokeCare includes an AI Studio feature integrated with **Google Gemini AI** to support academic research and model analysis.

AI Studio provides assistance with:

- **Dataset Analysis:** Explaining dataset structure, attributes, and distribution.
- **Model Evaluation:** Understanding and comparing Machine Learning evaluation results.
- **Feature Analysis:** Explaining feature importance and the contribution of dataset attributes.
- **Research Assistance:** Answering questions related to the StrokeCare research project.

The AI assistant uses project information, including dataset statistics, model evaluation results, and feature importance data, as research context.

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **CSS Framework:** Bootstrap 5
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Visualization:** Chart.js
- **Generative AI:** Google Gemini AI
- **AI Integration:** Google Gen AI SDK
- **Environment Configuration:** Python Dotenv

## 📂 Project Structure

```text
StrokeCare/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── healthcare-dataset-stroke-data.csv
├── dataset_distribution.json
├── model_evaluation.json
├── feature_importance.json
│
├── model/
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   └── random_forest.pkl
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
    ├── ai_studio.html
    └── about.html
```

*Note: The project structure above represents the main application files. Additional files may exist depending on the implementation.*

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd StrokeCare
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API

To use the AI Studio feature, configure your Google Gemini API key.

Create a `.env` file in the project root directory:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Replace `your_gemini_api_key_here` with your own Gemini API key.

**Important:** Never upload your `.env` file or API key to GitHub.

### 7. Run the Application

```bash
python app.py
```

### 8. Open in Your Browser

```text
http://127.0.0.1:5000
```

## 📦 Dependencies

The main libraries used in this project include:

- Flask
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Google Gen AI SDK
- Python Dotenv

All dependencies can be installed using:

```bash
pip install -r requirements.txt
```

## ⚠️ Disclaimer

StrokeCare is an academic project developed for educational and research purposes only.

The prediction results are not a medical diagnosis and should not replace professional medical advice. The application is intended to demonstrate the implementation and comparison of Machine Learning algorithms.

---

\<p align="center">
&#x20; \<b>StrokeCare – Applying Machine Learning and Generative AI for Stroke Risk Analysis\</b>
&#x20; \<br>\<br>
&#x20; Developed as an Academic Data Mining Project
\</p>
