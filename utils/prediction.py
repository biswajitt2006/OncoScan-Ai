"""
Prediction Module for Cancer Detection Application.

Handles the full prediction pipeline: preprocessing → model inference → results.
"""

import numpy as np
import pandas as pd
from utils.preprocessing import preprocess_input
from utils.model_loader import load_model


# Class labels
CLASS_LABELS = {0: "Benign", 1: "Malignant"}
CLASS_COLORS = {0: "#00c853", 1: "#ff1744"}  # Green for Benign, Red for Malignant


def predict(model_name, raw_input_dict):
    """
    Run the full prediction pipeline.
    
    Parameters
    ----------
    model_name : str
        Display name of the model to use.
    raw_input_dict : dict
        Dictionary with 30 feature names and their values.
    
    Returns
    -------
    dict
        Prediction results with keys:
        - 'class': int (0 or 1)
        - 'label': str ('Benign' or 'Malignant')
        - 'probability': np.ndarray of shape (2,) [prob_benign, prob_malignant]
        - 'confidence': float (max probability)
        - 'color': str (hex color for the result)
        - 'model_name': str
    """
    # Preprocess input (30 features → 67 scaled features)
    processed = preprocess_input(raw_input_dict)
    
    # Load model
    model = load_model(model_name)
    
    # Predict
    prediction = model.predict(processed)[0]
    
    # Get probabilities
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(processed)[0]
    else:
        # For models without predict_proba, use decision function
        decision = model.decision_function(processed)[0]
        # Convert to pseudo-probability using sigmoid
        prob_positive = 1 / (1 + np.exp(-decision))
        probabilities = np.array([1 - prob_positive, prob_positive])
    
    confidence = float(np.max(probabilities))
    
    return {
        'class': int(prediction),
        'label': CLASS_LABELS[int(prediction)],
        'probability': probabilities,
        'confidence': confidence,
        'color': CLASS_COLORS[int(prediction)],
        'model_name': model_name,
    }


def predict_with_all_models(raw_input_dict, model_names):
    """
    Run prediction with multiple models for comparison.
    
    Parameters
    ----------
    raw_input_dict : dict
        Dictionary with 30 feature names and their values.
    model_names : list of str
        List of model display names.
    
    Returns
    -------
    list of dict
        List of prediction result dicts (same format as predict()).
    """
    results = []
    for name in model_names:
        try:
            result = predict(name, raw_input_dict)
            results.append(result)
        except Exception as e:
            results.append({
                'model_name': name,
                'error': str(e)
            })
    return results


def get_feature_input_summary(raw_input_dict):
    """
    Create a formatted summary of user inputs.
    
    Returns
    -------
    pd.DataFrame
        Formatted DataFrame with feature names and values.
    """
    df = pd.DataFrame({
        'Feature': list(raw_input_dict.keys()),
        'Value': [f"{v:.4f}" for v in raw_input_dict.values()]
    })
    
    # Add feature category
    categories = []
    for feat in raw_input_dict.keys():
        if '_mean' in feat:
            categories.append('Mean')
        elif '_se' in feat:
            categories.append('Standard Error')
        elif '_worst' in feat:
            categories.append('Worst')
        else:
            categories.append('Other')
    df['Category'] = categories
    
    return df
