"""
🔬 Prediction Page — OncoScan AI
Interactive prediction with sidebar sliders and model selection.
"""

import streamlit as st
import pandas as pd
import os, sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import ORIGINAL_FEATURES, get_feature_ranges
from utils.model_loader import get_available_models, get_model_description, MODEL_REGISTRY
from utils.prediction import predict, predict_with_all_models, get_feature_input_summary
from utils.visualization import (
    plot_prediction_gauge, plot_prediction_probabilities,
    plot_multi_model_predictions, plot_feature_contribution
)

# ── Page Config ──
LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
st.set_page_config(page_title="Prediction — OncoScan AI", page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🔬", layout="wide")

# Load CSS
CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Header ──
st.markdown("""
<div style='text-align:center; margin-bottom: 1.5rem;' class='animate-fade'>
    <h1 style='font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, #a5b4fc, #06b6d4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
        🔬 Cancer Prediction
    </h1>
    <p style='color: #94a3b8; font-size: 1rem;'>
        Adjust feature values in the sidebar, select a model, and click Predict.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Check models ──
available_models = get_available_models()
if not available_models:
    st.error("No trained models found. Please run `python train_models.py` first.")
    st.stop()

# ── Sidebar: Feature Inputs ──
feature_ranges = get_feature_ranges()

st.sidebar.markdown("## 🧬 Feature Inputs")
st.sidebar.markdown("*Adjust values or use defaults (dataset mean)*")
st.sidebar.markdown("---")

# Group features by category
mean_feats = [f for f in ORIGINAL_FEATURES if '_mean' in f]
se_feats = [f for f in ORIGINAL_FEATURES if '_se' in f]
worst_feats = [f for f in ORIGINAL_FEATURES if '_worst' in f]

raw_input = {}

for group_name, feats in [("Mean Features", mean_feats), ("SE Features", se_feats), ("Worst Features", worst_feats)]:
    with st.sidebar.expander(f"📐 {group_name}", expanded=(group_name == "Mean Features")):
        for feat in feats:
            r = feature_ranges[feat]
            label = feat.replace('_', ' ').title()
            # Use step appropriate to the feature scale
            step = (r['max'] - r['min']) / 100
            raw_input[feat] = st.slider(
                label, min_value=r['min'], max_value=r['max'],
                value=r['mean'], step=step, key=f"slider_{feat}",
                format="%.4f"
            )

# ── Model Selection ──
st.sidebar.markdown("---")
st.sidebar.markdown("## 🤖 Model Selection")

selected_model = st.sidebar.selectbox(
    "Choose ML Model",
    available_models,
    help="Select the machine learning model for prediction"
)

st.sidebar.markdown(f"""
<div style='background:rgba(30,41,59,0.5); padding:12px; border-radius:8px;
    border:1px solid rgba(99,102,241,0.15); margin-top:8px;'>
    <small style='color:#94a3b8;'>{get_model_description(selected_model)}</small>
</div>
""", unsafe_allow_html=True)

compare_all = st.sidebar.checkbox("Compare all models", value=False,
    help="Run prediction with all available models for comparison")

# ── Predict Button ──
st.sidebar.markdown("---")
predict_clicked = st.sidebar.button("🔬 Predict", width='stretch', type="primary")

# ── Main Content ──
if predict_clicked:
    with st.spinner("Running prediction pipeline..."):
        # Single model prediction
        result = predict(selected_model, raw_input)

    # ── Result Card ──
    if result['label'] == 'Benign':
        card_class = 'prediction-benign'
        emoji = '✅'
        desc = 'The tumor is predicted to be <b>non-cancerous</b>.'
    else:
        card_class = 'prediction-malignant'
        emoji = '⚠️'
        desc = 'The tumor is predicted to be <b>cancerous</b>. Please consult a physician.'

    st.markdown(f"""
    <div class='{card_class}'>
        <div style='font-size: 3.5rem; margin-bottom: 10px;'>{emoji}</div>
        <h2 style='margin: 0; font-size: 2rem; color: {result["color"]};
            font-weight: 800;'>{result['label']}</h2>
        <p style='color: #94a3b8; margin-top: 8px; font-size: 1rem;'>{desc}</p>
        <p style='color: #e2e8f0; font-size: 1.3rem; font-weight: 600; margin-top: 12px;'>
            Confidence: {result['confidence']:.1%}
        </p>
        <p style='color: #64748b; font-size: 0.85rem; margin-top: 4px;'>
            Model: {result['model_name']}
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # ── Probability Charts ──
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_prediction_gauge(result['probability'][1]), width='stretch')
    with col2:
        st.plotly_chart(plot_prediction_probabilities(result['probability']), width='stretch')

    # ── Confidence Progress Bar ──
    st.markdown("#### 📊 Prediction Confidence")
    confidence_pct = int(result['confidence'] * 100)
    st.progress(confidence_pct)
    st.caption(f"The model is **{result['confidence']:.1%}** confident in the **{result['label']}** prediction.")

    # ── Feature Contribution ──
    st.markdown("---")
    st.markdown("#### 📈 Feature Deviation Analysis")
    st.caption("Shows how your input values compare to the dataset average (in standard deviations).")
    fig_contrib = plot_feature_contribution(raw_input, feature_ranges)
    st.plotly_chart(fig_contrib, width='stretch')

    # ── Multi-model Comparison ──
    if compare_all:
        st.markdown("---")
        st.markdown("#### 🔄 All Models Comparison")
        with st.spinner("Running all models..."):
            all_results = predict_with_all_models(raw_input, available_models)
        st.plotly_chart(plot_multi_model_predictions(all_results), width='stretch')

        # Summary table
        summary_data = []
        for r in all_results:
            if 'error' not in r:
                summary_data.append({
                    'Model': r['model_name'],
                    'Prediction': r['label'],
                    'Confidence': f"{r['confidence']:.2%}",
                    'P(Benign)': f"{r['probability'][0]:.4f}",
                    'P(Malignant)': f"{r['probability'][1]:.4f}"
                })
        st.dataframe(pd.DataFrame(summary_data), width='stretch', hide_index=True)

    # ── Input Summary ──
    with st.expander("📋 Your Input Values", expanded=False):
        summary_df = get_feature_input_summary(raw_input)
        st.dataframe(summary_df, width='stretch', hide_index=True)

    # ── Download Results ──
    st.markdown("---")
    result_csv = pd.DataFrame([{
        'Model': result['model_name'],
        'Prediction': result['label'],
        'Confidence': result['confidence'],
        'P_Benign': result['probability'][0],
        'P_Malignant': result['probability'][1],
        **raw_input
    }])
    st.download_button(
        "📥 Download Prediction Report (CSV)",
        result_csv.to_csv(index=False),
        file_name="oncoscan_prediction_report.csv",
        mime="text/csv",
        width='stretch'
    )

    # Save to session state for analytics page
    st.session_state['last_prediction'] = result
    st.session_state['last_input'] = raw_input

else:
    # Default view when no prediction is made
    st.markdown("""
    <div style='text-align:center; padding: 60px 20px; color: #64748b;'>
        <div style='font-size: 4rem; margin-bottom: 16px; opacity: 0.5;'>🔬</div>
        <h3 style='color:#94a3b8;'>Ready for Prediction</h3>
        <p>Adjust the feature sliders in the sidebar and click <b>Predict</b> to get started.</p>
    </div>
    """, unsafe_allow_html=True)

    # Show feature ranges for reference
    with st.expander("📊 Feature Reference Ranges"):
        ref_data = []
        for feat, r in feature_ranges.items():
            ref_data.append({
                'Feature': feat.replace('_', ' ').title(),
                'Min': f"{r['min']:.4f}",
                'Mean': f"{r['mean']:.4f}",
                'Max': f"{r['max']:.4f}",
                'Std Dev': f"{r['std']:.4f}"
            })
        st.dataframe(pd.DataFrame(ref_data), width='stretch', hide_index=True)
