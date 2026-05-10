"""
Model Training Script for Cancer Detection Application.

Trains 10 ML models with feature engineering, hyperparameter tuning,
and saves all artifacts to the models/ directory.

Usage:
    python train_models.py
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
from time import time

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️  XGBoost not installed. Skipping XGBoost model.")

warnings.filterwarnings('ignore')

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Cancer_Data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Base feature stems
BASE_FEATURES = [
    'radius', 'texture', 'perimeter', 'area', 'smoothness',
    'compactness', 'concavity', 'concave points', 'symmetry', 'fractal_dimension'
]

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


def load_data():
    """Load and clean the cancer dataset."""
    print("📂 Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    if 'Unnamed: 32' in df.columns:
        df.drop(columns=['Unnamed: 32'], inplace=True)
    if 'id' in df.columns:
        df.drop(columns=['id'], inplace=True)
    df.dropna(inplace=True)
    print(f"   Shape: {df.shape} | Classes: {df['diagnosis'].value_counts().to_dict()}")
    return df


def engineer_features(df, pca_scaler=None, pca_transformer=None, fit_pca=False):
    """Apply feature engineering: 30 → 67 features."""
    X = df[ORIGINAL_FEATURES].copy()

    # Ratio and CV features (20)
    for feat in BASE_FEATURES:
        X[f"{feat}_worst_mean_ratio"] = X[f"{feat}_worst"] / (X[f"{feat}_mean"] + 1e-10)
        X[f"{feat}_cv"] = X[f"{feat}_se"] / (X[f"{feat}_mean"] + 1e-10)

    # Interaction features (5)
    X['radius_x_compactness'] = X['radius_mean'] * X['compactness_mean']
    X['area_x_concavity'] = X['area_mean'] * X['concavity_mean']
    X['perimeter_x_concavity'] = X['perimeter_mean'] * X['concavity_mean']
    X['radius_worst_x_compactness_worst'] = X['radius_worst'] * X['compactness_worst']
    X['area_worst_x_concavity_worst'] = X['area_worst'] * X['concavity_worst']

    # Irregularity features (2)
    X['irregularity_mean'] = X['compactness_mean'] + X['concavity_mean'] + X['concave points_mean']
    X['irregularity_worst'] = X['compactness_worst'] + X['concavity_worst'] + X['concave points_worst']

    # Volume proxy (2)
    X['volume_proxy_mean'] = X['radius_mean'] ** 3
    X['volume_proxy_worst'] = X['radius_worst'] ** 3

    # Log transforms (3)
    X['log_area_mean'] = np.log1p(X['area_mean'])
    X['log_area_worst'] = np.log1p(X['area_worst'])
    X['log_volume_proxy_mean'] = np.log1p(X['volume_proxy_mean'])

    # PCA components (5) — applied to original 30 features
    original = X[ORIGINAL_FEATURES].values
    if fit_pca:
        pca_scaler = StandardScaler()
        scaled = pca_scaler.fit_transform(original)
        pca_transformer = PCA(n_components=5, random_state=42)
        pca_comps = pca_transformer.fit_transform(scaled)
    else:
        scaled = pca_scaler.transform(original)
        pca_comps = pca_transformer.transform(scaled)

    for i in range(pca_comps.shape[1]):
        X[f'pca_component_{i+1}'] = pca_comps[:, i]

    return X, pca_scaler, pca_transformer


def get_model_configs():
    """Define models and their hyperparameter grids."""
    configs = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=5000, random_state=42),
            "params": {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"]},
            "file": "logistic_regression.pkl"
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {"n_estimators": [100, 200], "max_depth": [10, 20, None], "min_samples_split": [2, 5]},
            "file": "random_forest.pkl"
        },
        "SVM": {
            "model": SVC(probability=True, random_state=42),
            "params": {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]},
            "file": "svm.pkl"
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "params": {"max_depth": [5, 10, 20, None], "min_samples_split": [2, 5, 10]},
            "file": "decision_tree.pkl"
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"], "metric": ["euclidean", "manhattan"]},
            "file": "knn.pkl"
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
            "file": "gradient_boosting.pkl"
        },
        "Naive Bayes": {
            "model": GaussianNB(),
            "params": {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
            "file": "naive_bayes.pkl"
        },
        "Neural Network (ANN)": {
            "model": MLPClassifier(max_iter=1000, random_state=42),
            "params": {"hidden_layer_sizes": [(100,), (100, 50)], "alpha": [0.0001, 0.001]},
            "file": "ann.pkl"
        },
    }

    if HAS_XGBOOST:
        configs["XGBoost"] = {
            "model": XGBClassifier(eval_metric='logloss', random_state=42, use_label_encoder=False),
            "params": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 5, 7]},
            "file": "xgboost.pkl"
        }

    return configs


def train_and_evaluate():
    """Main training pipeline."""
    print("=" * 60)
    print("🧬 CANCER DETECTION — MODEL TRAINING PIPELINE")
    print("=" * 60)
    t_start = time()

    # 1. Load data
    df = load_data()
    le = LabelEncoder()
    y = le.fit_transform(df['diagnosis'])  # B=0, M=1

    # 2. Feature engineering
    print("\n🔧 Engineering features (30 → 67)...")
    X_df, pca_scaler, pca_transformer = engineer_features(df, fit_pca=True)
    feature_names = X_df.columns.tolist()
    print(f"   Final feature count: {len(feature_names)}")

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df.values, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Scale features
    print("📏 Fitting StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Save preprocessing artifacts
    print("💾 Saving preprocessing artifacts...")
    _save_pkl(scaler, "scaler.pkl")
    _save_pkl(pca_scaler, "pca_scaler.pkl")
    _save_pkl(pca_transformer, "pca_transformer.pkl")
    _save_pkl(feature_names, "feature_names.pkl")

    # 6. Train models
    configs = get_model_configs()
    all_metrics = {}
    roc_data = {}
    cv_data = {}
    trained_models = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n🏋️ Training {len(configs)} models...\n")
    for name, cfg in configs.items():
        print(f"  ▶ {name}...", end=" ", flush=True)
        t = time()

        # GridSearchCV
        grid = GridSearchCV(cfg["model"], cfg["params"], cv=cv, scoring='accuracy', n_jobs=-1)
        grid.fit(X_train_scaled, y_train)
        best_model = grid.best_estimator_

        # Predictions
        y_pred = best_model.predict(X_test_scaled)
        if hasattr(best_model, 'predict_proba'):
            y_proba = best_model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_proba = best_model.decision_function(X_test_scaled)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=cv, scoring='accuracy')

        all_metrics[name] = {
            'accuracy': acc, 'precision': prec, 'recall': rec,
            'f1_score': f1, 'roc_auc': auc,
            'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
            'best_params': grid.best_params_
        }

        # ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'auc': auc}
        cv_data[name] = cv_scores.tolist()

        # Confusion matrix data
        cm = confusion_matrix(y_test, y_pred)
        all_metrics[name]['confusion_matrix'] = cm.tolist()
        all_metrics[name]['y_test'] = y_test.tolist()
        all_metrics[name]['y_pred'] = y_pred.tolist()

        # Save model
        _save_pkl(best_model, cfg["file"])
        trained_models[name] = best_model

        elapsed = time() - t
        print(f"✅ Acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f} ({elapsed:.1f}s)")

    # 7. Create Ensemble (Voting Classifier)
    print("\n  ▶ Ensemble (Voting)...", end=" ", flush=True)
    t = time()
    estimators = [(n, m) for n, m in trained_models.items() if n not in ["Neural Network (ANN)"]]
    ensemble = VotingClassifier(estimators=estimators[:5], voting='soft')
    ensemble.fit(X_train_scaled, y_train)
    y_pred_ens = ensemble.predict(X_test_scaled)
    y_proba_ens = ensemble.predict_proba(X_test_scaled)[:, 1]

    acc_e = accuracy_score(y_test, y_pred_ens)
    prec_e = precision_score(y_test, y_pred_ens)
    rec_e = recall_score(y_test, y_pred_ens)
    f1_e = f1_score(y_test, y_pred_ens)
    auc_e = roc_auc_score(y_test, y_proba_ens)
    cv_ens = cross_val_score(ensemble, X_train_scaled, y_train, cv=cv, scoring='accuracy')

    all_metrics["Ensemble (Voting)"] = {
        'accuracy': acc_e, 'precision': prec_e, 'recall': rec_e,
        'f1_score': f1_e, 'roc_auc': auc_e,
        'cv_mean': cv_ens.mean(), 'cv_std': cv_ens.std(),
        'best_params': {},
        'confusion_matrix': confusion_matrix(y_test, y_pred_ens).tolist(),
        'y_test': y_test.tolist(), 'y_pred': y_pred_ens.tolist()
    }
    fpr_e, tpr_e, _ = roc_curve(y_test, y_proba_ens)
    roc_data["Ensemble (Voting)"] = {'fpr': fpr_e.tolist(), 'tpr': tpr_e.tolist(), 'auc': auc_e}
    cv_data["Ensemble (Voting)"] = cv_ens.tolist()
    _save_pkl(ensemble, "ensemble.pkl")
    elapsed = time() - t
    print(f"✅ Acc={acc_e:.4f} F1={f1_e:.4f} AUC={auc_e:.4f} ({elapsed:.1f}s)")

    # 8. Save metrics
    combined = {'metrics': all_metrics, 'roc_data': roc_data, 'cv_data': cv_data}
    _save_pkl(combined, "model_metrics.pkl")

    # 9. Summary
    total = time() - t_start
    print("\n" + "=" * 60)
    print(f"✅ TRAINING COMPLETE in {total:.1f}s")
    print(f"   Models saved to: {MODELS_DIR}")
    print(f"   Total models: {len(all_metrics)}")
    best = max(all_metrics.items(), key=lambda x: x[1]['accuracy'])
    print(f"   🏆 Best model: {best[0]} (Accuracy: {best[1]['accuracy']:.4f})")
    print("=" * 60)


def _save_pkl(obj, filename):
    """Save object as pickle file."""
    path = os.path.join(MODELS_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


if __name__ == "__main__":
    train_and_evaluate()
