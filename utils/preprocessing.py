"""
Preprocessing Module for Cancer Detection Application.

Handles feature engineering, scaling, and PCA transformation
to convert 30 raw features into the 67-feature representation
expected by trained models.
"""

import numpy as np
import pandas as pd
import pickle
import os

# Base directory for model artifacts
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# The 30 original feature names from the dataset
ORIGINAL_FEATURES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# 10 base feature stems (mean, se, worst triplets)
BASE_FEATURES = [
    'radius', 'texture', 'perimeter', 'area', 'smoothness',
    'compactness', 'concavity', 'concave points', 'symmetry',
    'fractal_dimension'
]


def engineer_features(df):
    """
    Apply the same feature engineering used during training.
    
    Takes a DataFrame with 30 original features and produces
    a DataFrame with 67 features (30 original + 32 engineered + 5 PCA).
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 30 original features.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with 67 engineered features.
    """
    df = df.copy()
    
    # --- Ratio and CV features (20 features) ---
    for feat in BASE_FEATURES:
        mean_col = f"{feat}_mean"
        worst_col = f"{feat}_worst"
        se_col = f"{feat}_se"
        
        # Worst-to-mean ratio
        df[f"{feat}_worst_mean_ratio"] = df[worst_col] / (df[mean_col] + 1e-10)
        
        # Coefficient of variation (SE / mean)
        df[f"{feat}_cv"] = df[se_col] / (df[mean_col] + 1e-10)
    
    # --- Interaction features (5 features) ---
    df['radius_x_compactness'] = df['radius_mean'] * df['compactness_mean']
    df['area_x_concavity'] = df['area_mean'] * df['concavity_mean']
    df['perimeter_x_concavity'] = df['perimeter_mean'] * df['concavity_mean']
    df['radius_worst_x_compactness_worst'] = df['radius_worst'] * df['compactness_worst']
    df['area_worst_x_concavity_worst'] = df['area_worst'] * df['concavity_worst']
    
    # --- Irregularity features (2 features) ---
    df['irregularity_mean'] = (
        df['compactness_mean'] + df['concavity_mean'] + df['concave points_mean']
    )
    df['irregularity_worst'] = (
        df['compactness_worst'] + df['concavity_worst'] + df['concave points_worst']
    )
    
    # --- Volume proxy features (2 features) ---
    df['volume_proxy_mean'] = df['radius_mean'] ** 3
    df['volume_proxy_worst'] = df['radius_worst'] ** 3
    
    # --- Log-transform features (3 features) ---
    df['log_area_mean'] = np.log1p(df['area_mean'])
    df['log_area_worst'] = np.log1p(df['area_worst'])
    df['log_volume_proxy_mean'] = np.log1p(df['volume_proxy_mean'])
    
    # --- PCA components (5 features) ---
    pca_scaler = load_pca_scaler()
    pca_transformer = load_pca_transformer()
    
    # PCA is applied to the 30 original features
    original_data = df[ORIGINAL_FEATURES].values
    scaled_for_pca = pca_scaler.transform(original_data)
    pca_components = pca_transformer.transform(scaled_for_pca)
    
    for i in range(pca_components.shape[1]):
        df[f'pca_component_{i+1}'] = pca_components[:, i]
    
    return df


def preprocess_input(raw_input_dict):
    """
    Full preprocessing pipeline: raw user input → model-ready array.
    
    Parameters
    ----------
    raw_input_dict : dict
        Dictionary with 30 feature names as keys and their values.
    
    Returns
    -------
    np.ndarray
        Scaled feature array of shape (1, 67), ready for model prediction.
    """
    # Create DataFrame from input
    df = pd.DataFrame([raw_input_dict])
    
    # Ensure column order matches original features
    df = df[ORIGINAL_FEATURES]
    
    # Apply feature engineering (30 → 67 features)
    df_engineered = engineer_features(df)
    
    # Load feature names to ensure correct column order
    feature_names = load_feature_names()
    df_engineered = df_engineered[feature_names]
    
    # Scale features
    scaler = load_scaler()
    scaled_features = scaler.transform(df_engineered.values)
    
    return scaled_features


def load_dataset():
    """Load and clean the cancer dataset."""
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "Cancer_Data.csv"
    )
    df = pd.read_csv(data_path)
    
    # Drop unnecessary columns
    if 'Unnamed: 32' in df.columns:
        df = df.drop(columns=['Unnamed: 32'])
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    
    return df


def get_feature_ranges():
    """
    Get min, max, and mean for each of the 30 original features.
    Used to set slider ranges in the Streamlit UI.
    
    Returns
    -------
    dict
        {feature_name: {'min': float, 'max': float, 'mean': float}}
    """
    df = load_dataset()
    ranges = {}
    for feat in ORIGINAL_FEATURES:
        if feat in df.columns:
            ranges[feat] = {
                'min': float(df[feat].min()),
                'max': float(df[feat].max()),
                'mean': float(df[feat].mean()),
                'std': float(df[feat].std())
            }
    return ranges


# --- Pickle Loaders ---

def load_scaler():
    """Load the fitted StandardScaler (67 features)."""
    path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_pca_scaler():
    """Load the PCA-specific StandardScaler (30 features)."""
    path = os.path.join(MODELS_DIR, "pca_scaler.pkl")
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_pca_transformer():
    """Load the fitted PCA transformer."""
    path = os.path.join(MODELS_DIR, "pca_transformer.pkl")
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_feature_names():
    """Load the ordered list of 67 feature names."""
    path = os.path.join(MODELS_DIR, "feature_names.pkl")
    with open(path, 'rb') as f:
        return pickle.load(f)
