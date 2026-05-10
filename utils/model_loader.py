"""
Model Loader Module for Cancer Detection Application.

Handles loading trained ML models and associated artifacts
with Streamlit caching for optimal performance.
"""

import pickle
import os
import streamlit as st

# Base directory for model artifacts
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# Mapping of display names to pickle filenames
MODEL_REGISTRY = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl",
    "Decision Tree": "decision_tree.pkl",
    "KNN": "knn.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "XGBoost": "xgboost.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Neural Network (ANN)": "ann.pkl",
    "Ensemble (Voting)": "ensemble.pkl",
}

# Model descriptions for the UI
MODEL_DESCRIPTIONS = {
    "Logistic Regression": "A linear model that uses the logistic function to model binary outcomes. Fast and interpretable.",
    "Random Forest": "An ensemble of decision trees using bagging. Robust to overfitting with high accuracy.",
    "SVM": "Support Vector Machine finds the optimal hyperplane to separate classes. Effective in high-dimensional spaces.",
    "Decision Tree": "A tree-based model that makes decisions by splitting on feature values. Highly interpretable.",
    "KNN": "K-Nearest Neighbors classifies based on the majority class of nearest data points. Simple and intuitive.",
    "Gradient Boosting": "Sequential ensemble method that builds trees to correct previous errors. High predictive power.",
    "XGBoost": "Optimized gradient boosting with regularization. Industry-standard for tabular data.",
    "Naive Bayes": "Probabilistic classifier based on Bayes' theorem with feature independence assumption. Fast training.",
    "Neural Network (ANN)": "Multi-layer perceptron that learns complex non-linear patterns. Flexible architecture.",
    "Ensemble (Voting)": "Combines predictions from multiple models via soft voting. Often achieves best overall performance.",
}


@st.cache_resource
def load_model(model_name):
    """
    Load a trained model from pickle file with Streamlit caching.
    
    Parameters
    ----------
    model_name : str
        Display name of the model (must be a key in MODEL_REGISTRY).
    
    Returns
    -------
    sklearn estimator
        The loaded trained model.
    """
    filename = MODEL_REGISTRY.get(model_name)
    if filename is None:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}. Run train_models.py first.")
    
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    return model


@st.cache_resource
def load_all_models():
    """Load all available trained models."""
    models = {}
    for name, filename in MODEL_REGISTRY.items():
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    models[name] = pickle.load(f)
            except Exception:
                pass  # Skip models that fail to load
    return models


@st.cache_resource
def load_model_metrics():
    """
    Load pre-computed evaluation metrics for all models.
    
    Returns
    -------
    dict
        {model_name: {metric_name: value}}
    """
    filepath = os.path.join(MODELS_DIR, "model_metrics.pkl")
    if not os.path.exists(filepath):
        return {}
    
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def get_available_models():
    """
    Get list of model names that have trained pickle files available.
    
    Returns
    -------
    list of str
        Available model display names.
    """
    available = []
    for name, filename in MODEL_REGISTRY.items():
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath):
            available.append(name)
    return available


def get_model_description(model_name):
    """Get a description of the specified model."""
    return MODEL_DESCRIPTIONS.get(model_name, "No description available.")
