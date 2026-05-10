"""
🎯 Prediction Analytics Page — OncoScan AI
Deep-dive into prediction insights, feature contributions, and SHAP analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.model_loader import load_model, get_available_models, load_model_metrics
from utils.preprocessing import load_feature_names, get_feature_ranges
from utils.visualization import plot_feature_importance, plot_feature_contribution, COLORS

LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
st.set_page_config(page_title="Analytics — OncoScan AI", page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🎯", layout="wide")

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; margin-bottom:1.5rem;' class='animate-fade'>
    <h1 style='font-size:2.2rem; font-weight:800;
        background:linear-gradient(135deg,#a5b4fc,#06b6d4);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        🎯 Prediction Analytics
    </h1>
    <p style='color:#94a3b8;'>Deep insights into predictions, feature contributions, and model explanations.</p>
</div>
""", unsafe_allow_html=True)

# ── Check for last prediction ──
has_prediction = 'last_prediction' in st.session_state and 'last_input' in st.session_state

if has_prediction:
    result = st.session_state['last_prediction']
    raw_input = st.session_state['last_input']
    feature_ranges = get_feature_ranges()

    # ── Last Prediction Summary ──
    st.markdown("### 📋 Last Prediction Summary")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Model Used", result['model_name'][:20])
    with col2:
        color_indicator = "🟢" if result['label'] == 'Benign' else "🔴"
        st.metric("Prediction", f"{color_indicator} {result['label']}")
    with col3:
        st.metric("Confidence", f"{result['confidence']:.2%}")
    with col4:
        st.metric("P(Malignant)", f"{result['probability'][1]:.4f}")

    st.markdown("---")

    # ── Input Values Table ──
    tab1, tab2, tab3 = st.tabs(["📊 Feature Analysis", "🔑 Feature Importance", "📝 Input Summary"])

    with tab1:
        st.markdown("#### Feature Deviation from Dataset Mean")
        st.caption("Positive (red) = above average, Negative (green) = below average")
        fig = plot_feature_contribution(raw_input, feature_ranges)
        st.plotly_chart(fig, width='stretch')

        # Top deviating features
        st.markdown("#### 🔍 Most Notable Features")
        deviations = {}
        for feat in raw_input:
            if feat in feature_ranges:
                d = (raw_input[feat] - feature_ranges[feat]['mean']) / (feature_ranges[feat]['std'] + 1e-10)
                deviations[feat] = d

        sorted_devs = sorted(deviations.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

        for feat, dev in sorted_devs:
            direction = "above" if dev > 0 else "below"
            emoji = "🔴" if dev > 1 else "🟡" if abs(dev) > 0.5 else "🟢"
            st.markdown(f"{emoji} **{feat.replace('_', ' ').title()}**: {abs(dev):.2f}σ {direction} average "
                       f"(value: {raw_input[feat]:.4f}, mean: {feature_ranges[feat]['mean']:.4f})")

    with tab2:
        st.markdown("#### Feature Importance for Selected Model")

        model_choice = st.selectbox("Model:", get_available_models(), key="analytics_model")
        try:
            model = load_model(model_choice)
            feature_names = load_feature_names()
            fig = plot_feature_importance(model, feature_names, top_n=25)
            if fig:
                st.plotly_chart(fig, width='stretch')
            else:
                st.info(f"{model_choice} doesn't provide direct feature importance.")
        except Exception as e:
            st.error(f"Error: {e}")

        # SHAP analysis
        st.markdown("---")
        st.markdown("#### 🧪 SHAP Analysis (Tree-Based Models)")

        shap_models = ["Random Forest", "Gradient Boosting", "XGBoost", "Decision Tree"]
        available = get_available_models()
        shap_available = [m for m in shap_models if m in available]

        if shap_available:
            shap_model_name = st.selectbox("Select model for SHAP:", shap_available, key="shap_model")
            if st.button("Run SHAP Analysis"):
                with st.spinner("Computing SHAP values... (this may take a moment)"):
                    try:
                        import shap
                        from utils.preprocessing import preprocess_input

                        model = load_model(shap_model_name)
                        feature_names = load_feature_names()
                        processed = preprocess_input(raw_input)

                        explainer = shap.TreeExplainer(model)
                        shap_values = explainer.shap_values(processed)

                        # For binary classification, take class 1 (malignant) values
                        if isinstance(shap_values, list):
                            sv = shap_values[1][0]
                        else:
                            sv = shap_values[0]

                        # Create horizontal bar of SHAP values
                        import plotly.graph_objects as go

                        top_n = 20
                        abs_sv = np.abs(sv)
                        top_idx = np.argsort(abs_sv)[-top_n:]

                        fig = go.Figure(data=[go.Bar(
                            x=[sv[i] for i in top_idx],
                            y=[feature_names[i] for i in top_idx],
                            orientation='h',
                            marker_color=['#ff1744' if sv[i] > 0 else '#00c853' for i in top_idx]
                        )])
                        fig.update_layout(
                            template='plotly_dark',
                            title="SHAP Values (Impact on Malignant Prediction)",
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(15,23,42,0.6)',
                            font=dict(color='#e2e8f0', family='Inter'),
                            height=500, margin=dict(l=40,r=40,t=60,b=40)
                        )
                        fig.update_xaxes(title="SHAP Value", gridcolor='#334155')
                        fig.update_yaxes(gridcolor='#334155')
                        st.plotly_chart(fig, width='stretch')

                        st.caption("🔴 Red = pushes toward Malignant | 🟢 Green = pushes toward Benign")

                    except ImportError:
                        st.warning("SHAP library not installed. Install with: `pip install shap`")
                    except Exception as e:
                        st.error(f"SHAP analysis failed: {e}")
        else:
            st.info("No tree-based models available for SHAP analysis.")

    with tab3:
        st.markdown("#### Your Input Values")

        input_df = pd.DataFrame({
            'Feature': list(raw_input.keys()),
            'Your Value': [f"{v:.6f}" for v in raw_input.values()],
            'Dataset Mean': [f"{feature_ranges[f]['mean']:.6f}" for f in raw_input.keys()],
            'Dataset Min': [f"{feature_ranges[f]['min']:.6f}" for f in raw_input.keys()],
            'Dataset Max': [f"{feature_ranges[f]['max']:.6f}" for f in raw_input.keys()],
        })
        st.dataframe(input_df, width='stretch', hide_index=True)

else:
    st.markdown("""
    <div style='text-align:center; padding:60px 20px; color:#64748b;'>
        <div style='font-size:4rem; margin-bottom:16px; opacity:0.5;'>🎯</div>
        <h3 style='color:#94a3b8;'>No Prediction Yet</h3>
        <p>Go to the <b>🔬 Prediction</b> page, make a prediction, and come back here for detailed analytics.</p>
    </div>
    """, unsafe_allow_html=True)

# ── Model Insights Section (always visible) ──
st.markdown("---")
st.markdown("### 📈 Model Performance Insights")

data = load_model_metrics()
if data and 'metrics' in data:
    met = data['metrics']

    # Best per metric
    cols = st.columns(5)
    metric_names = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
    emojis = ['🎯', '🔬', '📡', '⚖️', '📈']

    for i, (key, label, emoji) in enumerate(zip(metric_names, metric_labels, emojis)):
        best_model = max(met.items(), key=lambda x: x[1].get(key, 0))
        with cols[i]:
            st.metric(f"{emoji} Best {label}", f"{best_model[1][key]:.4f}")
            st.caption(best_model[0][:20])
