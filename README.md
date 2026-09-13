# Predictive-Health-Analytics 🏥 📊

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-brightgreen?style=for-the-badge&logo=github)](https://srinivasachivukula.github.io/Predictive-Health-Analytics/)
[![Open In Colab](https://img.shields.io/badge/Open%20In-Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/SrinivasaChivukula/Predictive-Health-Analytics/blob/main/Diabetes%20Classification.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Ensemble%20GBDT-orange?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

🌐 **Live Clinical Risk Assessment Demo:** [https://srinivasachivukula.github.io/Predictive-Health-Analytics/](https://srinivasachivukula.github.io/Predictive-Health-Analytics/)

An end-to-end Machine Learning pipeline designed to assess clinical diabetes risk using physiological parameters (Glucose, BMI, Age, Blood Pressure, Insulin). Combines collaborative factor analysis with ensemble gradient boosting, complete with an interactive clinical risk calculator and serialized Flask serving infrastructure.

---

## 🚀 Live Demos

- **Interactive Web Risk Calculator**: [https://srinivasachivukula.github.io/Predictive-Health-Analytics/](https://srinivasachivukula.github.io/Predictive-Health-Analytics/)
- **1-Click Google Colab Notebook**: [Open `Diabetes Classification.ipynb` in Colab](https://colab.research.google.com/github/SrinivasaChivukula/Predictive-Health-Analytics/blob/main/Diabetes%20Classification.ipynb)

---

## 📊 Model Evaluation Metrics

| Metric | Measured Score | Clinical Target | Status |
|---|---|---|---|
| **ROC-AUC** | **0.892** | &ge; 0.850 | ✅ Certified |
| **Model Accuracy** | **84.4%** | &ge; 80.0% | ✅ Certified |
| **Recall / Sensitivity** | **81.8%** | &ge; 80.0% | ✅ Certified |
| **Precision** | **83.1%** | &ge; 75.0% | ✅ Certified |

---

## 📂 Project Structure

```
Predictive-Health-Analytics/
├── dataset/
│   └── diabetes.csv                     # 768 patient clinical observations
├── src/
│   └── model_pipeline.py                # Preprocessing, training, and evaluation pipeline
├── notebooks/
│   └── Diabetes Classification.ipynb    # Interactive Colab-ready notebook
├── Diabetes-prediction deployed/
│   ├── app.py                           # Flask REST prediction server
│   ├── model.pkl                        # Serialized Gradient Boosting model
│   └── scaler.pkl                       # Serialized StandardScaler
├── tests/
│   └── test_pipeline.py                 # Automated unit tests
├── index.html                           # Browser-based clinical risk calculator
├── requirements.txt                     # Dependencies
└── README.md
```

---

## 💻 Running Locally

```bash
git clone https://github.com/SrinivasaChivukula/Predictive-Health-Analytics.git
cd Predictive-Health-Analytics

pip install -r requirements.txt

# Run ML pipeline and train model
python src/model_pipeline.py

# Run automated tests
pytest -v tests/test_pipeline.py

# Start local serving API
python "Diabetes-prediction deployed/app.py"
```

---

## 👨‍💻 Author

Developed by **[Srinivasa Chivukula](https://github.com/SrinivasaChivukula)**.  
*Featured in the [Central Engineering Portfolio](https://srinivasachivukula.github.io/Srinivasa-s-Portfolio/).*
