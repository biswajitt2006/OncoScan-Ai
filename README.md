# 🧬 Cancer Detection System

A production-grade Machine Learning web application for breast cancer diagnosis, built with **Streamlit** and **Scikit-learn**.

## ✨ Features

- **10 ML Models** — Logistic Regression, Random Forest, SVM, Decision Tree, KNN, Gradient Boosting, XGBoost, Naive Bayes, Neural Network, Ensemble
- **Interactive Prediction** — Input 30 cellular features via sidebar sliders and get instant diagnosis
- **Model Comparison** — Compare all models side-by-side with metrics tables and charts
- **Rich Visualizations** — ROC curves, confusion matrices, radar charts, correlation heatmaps, SHAP analysis
- **Advanced Feature Engineering** — 30 → 67 features with ratios, PCA, interaction terms
- **Modern UI** — Glassmorphism dark theme with smooth animations
- **Export Results** — Download prediction reports as CSV
- **Deployment Ready** — Configured for Streamlit Cloud, Render, Railway, HuggingFace Spaces

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all models (~1-2 minutes)
python train_models.py

# 3. Launch the app
streamlit run app.py
```

The app opens at **http://localhost:8501**

## 📂 Project Structure

```
project/
├── app.py                  # Main Streamlit dashboard
├── train_models.py         # Model training pipeline
├── requirements.txt        # Python dependencies
├── runtime.txt             # Python version
├── Procfile                # Deployment config
├── README.md
│
├── data/
│   └── Cancer_Data.csv     # Wisconsin Breast Cancer Dataset
│
├── models/                 # Trained model pickle files
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── svm.pkl
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   ├── gradient_boosting.pkl
│   ├── xgboost.pkl
│   ├── naive_bayes.pkl
│   ├── ann.pkl
│   ├── ensemble.pkl
│   ├── scaler.pkl
│   ├── pca_scaler.pkl
│   ├── pca_transformer.pkl
│   ├── feature_names.pkl
│   └── model_metrics.pkl
│
├── utils/
│   ├── preprocessing.py    # Feature engineering pipeline
│   ├── prediction.py       # Prediction logic
│   ├── visualization.py    # Plotly chart functions
│   └── model_loader.py     # Model loading with caching
│
├── pages/
│   ├── 1_🔬_Prediction.py
│   ├── 2_📊_Model_Performance.py
│   ├── 3_📈_Data_Analysis.py
│   ├── 4_🎯_Prediction_Analytics.py
│   └── 5_ℹ️_About.py
│
└── assets/
    └── styles.css          # Custom CSS theme
```

## 🤖 Models & Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9825 | 0.9762 | 0.9762 | 0.9762 | 0.9974 |
| XGBoost | 0.9737 | 0.9630 | 0.9630 | 0.9630 | 0.9990 |
| Neural Network | 0.9737 | 0.9639 | 0.9639 | 0.9639 | 0.9960 |
| Random Forest | 0.9649 | 0.9500 | 0.9500 | 0.9500 | 0.9914 |
| Gradient Boosting | 0.9649 | 0.9500 | 0.9500 | 0.9500 | 0.9990 |
| Ensemble (Voting) | 0.9649 | 0.9500 | 0.9500 | 0.9500 | 0.9987 |

## 🔧 Feature Engineering

The pipeline transforms 30 raw features into 67 engineered features:

- **Original features (30)**: Mean, SE, and Worst for 10 cell nucleus measurements
- **Worst/Mean ratios (10)**: How extreme the worst values are
- **Coefficient of Variation (10)**: Feature variability
- **Interaction terms (5)**: Cross-feature products
- **Irregularity & Volume (4)**: Shape and size proxies
- **Log transforms (3)**: Area and volume normalization
- **PCA components (5)**: Dimensionality-reduced representations

## ☁️ Deployment

### Streamlit Cloud
1. Push to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Select your repo and `app.py`

### Render / Railway
Uses the included `Procfile`:
```
web: streamlit run app.py --server.port $PORT --server.headless true
```

## ➕ Adding New Models

1. Add model config in `train_models.py` → `get_model_configs()`
2. Add entry in `utils/model_loader.py` → `MODEL_REGISTRY`
3. Re-run `python train_models.py`

## ⚠️ Disclaimer

This tool is for **educational purposes only**. It is not a substitute for professional medical diagnosis. Always consult qualified healthcare professionals.
