"""
📊 Model Performance Page — OncoScan AI
Compare ML models across all evaluation metrics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.model_loader import load_model_metrics, load_model, get_available_models, load_all_models
from utils.preprocessing import load_feature_names
from utils.visualization import (
    plot_model_comparison, plot_all_metrics_comparison, plot_radar_chart,
    plot_confusion_matrix, plot_roc_curves, plot_cv_scores, plot_feature_importance
)

LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
st.set_page_config(page_title="Model Performance — OncoScan AI", page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "📊", layout="wide")

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; margin-bottom:1.5rem;' class='animate-fade'>
    <h1 style='font-size:2.2rem; font-weight:800;
        background:linear-gradient(135deg,#a5b4fc,#06b6d4);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        📊 Model Performance
    </h1>
    <p style='color:#94a3b8;'>Comprehensive comparison of all trained machine learning models.</p>
</div>
""", unsafe_allow_html=True)

# Load metrics
data = load_model_metrics()
if not data or 'metrics' not in data:
    st.error("No model metrics found. Run `python train_models.py` first.")
    st.stop()

metrics = data['metrics']
roc_data = data.get('roc_data', {})
cv_data = data.get('cv_data', {})

# ── Best Model Highlight ──
best = max(metrics.items(), key=lambda x: x[1]['accuracy'])
st.markdown(f"""
<div class='stat-card' style='text-align:center; margin-bottom:1.5rem;
    border:1px solid rgba(16,185,129,0.3); background:rgba(16,185,129,0.05);'>
    <div style='font-size:2rem;'>🏆</div>
    <h3 style='color:#10b981; margin:8px 0 4px;'>{best[0]}</h3>
    <p style='color:#94a3b8; margin:0;'>
        Best Model — Accuracy: <b style='color:#e2e8f0;'>{best[1]['accuracy']:.4f}</b> |
        F1: <b style='color:#e2e8f0;'>{best[1]['f1_score']:.4f}</b> |
        AUC: <b style='color:#e2e8f0;'>{best[1]['roc_auc']:.4f}</b>
    </p>
</div>
""", unsafe_allow_html=True)

# ── Metrics Table ──
st.markdown("### 📋 Performance Summary")

table_data = []
for name, m in metrics.items():
    table_data.append({
        'Model': name,
        'Accuracy': f"{m['accuracy']:.4f}",
        'Precision': f"{m['precision']:.4f}",
        'Recall': f"{m['recall']:.4f}",
        'F1 Score': f"{m['f1_score']:.4f}",
        'ROC-AUC': f"{m['roc_auc']:.4f}",
        'CV Mean': f"{m.get('cv_mean', 0):.4f}",
        'CV Std': f"{m.get('cv_std', 0):.4f}"
    })

df_table = pd.DataFrame(table_data).sort_values('Accuracy', ascending=False)
st.dataframe(df_table, width='stretch', hide_index=True)

st.markdown("---")

# ── Tabs for different visualizations ──
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Metric Comparison", "🎯 Radar Chart", "📈 ROC Curves",
    "🔢 Confusion Matrices", "📦 Cross-Validation"
])

with tab1:
    st.markdown("#### All Metrics Side by Side")
    st.plotly_chart(plot_all_metrics_comparison(metrics), width='stretch')

    st.markdown("#### Individual Metric Comparison")
    metric_choice = st.selectbox("Select metric:", ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'])
    st.plotly_chart(plot_model_comparison(metrics, metric_choice), width='stretch')

with tab2:
    st.markdown("#### Multi-Metric Radar Comparison")
    st.plotly_chart(plot_radar_chart(metrics), width='stretch')

with tab3:
    if roc_data:
        st.markdown("#### ROC Curves — All Models")
        # Convert lists back to numpy arrays for plotting
        roc_plot_data = {}
        for name, rd in roc_data.items():
            roc_plot_data[name] = {
                'fpr': np.array(rd['fpr']),
                'tpr': np.array(rd['tpr']),
                'auc': rd['auc']
            }
        st.plotly_chart(plot_roc_curves(roc_plot_data), width='stretch')
    else:
        st.info("ROC curve data not available.")

with tab4:
    st.markdown("#### Confusion Matrices")
    cols = st.columns(3)
    for i, (name, m) in enumerate(metrics.items()):
        if 'y_test' in m and 'y_pred' in m:
            with cols[i % 3]:
                fig = plot_confusion_matrix(m['y_test'], m['y_pred'], name)
                st.plotly_chart(fig, width='stretch')

with tab5:
    if cv_data:
        st.markdown("#### Cross-Validation Score Distribution")
        st.plotly_chart(plot_cv_scores(cv_data), width='stretch')

        cv_summary = []
        for name, scores in cv_data.items():
            cv_summary.append({
                'Model': name,
                'Mean CV Score': f"{np.mean(scores):.4f}",
                'Std': f"{np.std(scores):.4f}",
                'Min': f"{np.min(scores):.4f}",
                'Max': f"{np.max(scores):.4f}"
            })
        st.dataframe(pd.DataFrame(cv_summary), width='stretch', hide_index=True)
    else:
        st.info("Cross-validation data not available.")

# ── Feature Importance ──
st.markdown("---")
st.markdown("### 🔑 Feature Importance")

feat_model = st.selectbox("Select model for feature importance:", get_available_models(), key="feat_imp_model")

try:
    model = load_model(feat_model)
    feature_names = load_feature_names()
    fig = plot_feature_importance(model, feature_names)
    if fig:
        st.plotly_chart(fig, width='stretch')
    else:
        st.info(f"{feat_model} does not support direct feature importance visualization.")
except Exception as e:
    st.error(f"Could not load feature importance: {e}")
