"""
OncoScan AI — Main Dashboard
An ML-powered platform for breast cancer detection.
"""

import streamlit as st
import os
import base64

# ── Page Configuration ──
# ── Logo Loader ──
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo.png")

def get_logo_base64():
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

st.set_page_config(
    page_title="OncoScan AI — Cancer Detection",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load Custom CSS ──
CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Sidebar Branding ──
logo_b64 = get_logo_base64()

with st.sidebar:
    if logo_b64:
        st.markdown(f"""
        <div style='text-align:center; padding: 10px 0 8px 0;'>
            <img src='data:image/png;base64,{logo_b64}' width='90'
                 style='border-radius: 16px; margin-bottom: 8px;
                        box-shadow: 0 4px 20px rgba(99,102,241,0.25);' />
        </div>
        """, unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align:center; padding: 0 0 20px 0;'>
        <h2 style='margin:0; background: linear-gradient(135deg, #a5b4fc, #06b6d4);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            font-weight: 800; font-size: 1.6rem;'>OncoScan AI</h2>
        <p style='color: #94a3b8; font-size: 0.8rem; margin-top: 4px; letter-spacing: 1.5px;
            text-transform: uppercase;'>
            Cancer Detection Platform
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    ### 📑 Navigation
    Use the pages in the sidebar to:
    - 🔬 **Predict** — Input features & get diagnosis
    - 📊 **Model Performance** — Compare ML models
    - 📈 **Data Analysis** — Explore the dataset
    - 🎯 **Analytics** — Prediction insights
    - ℹ️ **About** — Project details
    """)
    st.markdown("---")
    st.caption("OncoScan AI v1.0 — Built with Streamlit & Scikit-learn")

# ── Hero Banner ──
if logo_b64:
    hero_logo = f"<img src='data:image/png;base64,{logo_b64}' width='110' style='border-radius:20px; margin-bottom:12px; box-shadow: 0 8px 30px rgba(99,102,241,0.3);' />"
else:
    hero_logo = "<div style='font-size: 4rem; margin-bottom: 10px;'>🧬</div>"

st.markdown(f"""
<div class='hero-banner'>
    {hero_logo}
    <h1 style='margin:0; font-size: 2.8rem; font-weight: 800;
        background: linear-gradient(135deg, #a5b4fc 0%, #06b6d4 50%, #10b981 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
        OncoScan AI
    </h1>
    <p style='color: #64748b; font-size: 0.9rem; margin-top: 4px; letter-spacing: 2px;
        text-transform: uppercase; font-weight: 500;'>Cancer Detection Platform</p>
    <p style='color: #94a3b8; font-size: 1.1rem; margin-top: 14px; max-width: 700px; margin-left:auto; margin-right:auto;'>
        An intelligent machine learning platform that analyzes cellular features
        to predict whether a breast tumor is <b style="color:#00c853">Benign</b>
        or <b style="color:#ff1744">Malignant</b> with high accuracy.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Quick Stats ──
try:
    from utils.model_loader import load_model_metrics, get_available_models
    from utils.preprocessing import load_dataset

    metrics = load_model_metrics()
    available = get_available_models()
    df = load_dataset()

    if metrics and 'metrics' in metrics:
        met = metrics['metrics']
        accuracies = [m['accuracy'] for m in met.values()]
        best_model = max(met.items(), key=lambda x: x[1]['accuracy'])

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Dataset Size", f"{len(df)} samples")
        with col2:
            st.metric("🤖 Trained Models", f"{len(met)}")
        with col3:
            st.metric("🏆 Best Accuracy", f"{max(accuracies):.2%}")
        with col4:
            st.metric("🎯 Best Model", best_model[0][:20])
    else:
        st.warning("⚠️ No trained models found. Run `python train_models.py` first.")

except Exception as e:
    st.warning(f"⚠️ Models not loaded. Run `python train_models.py` first.\n\nError: {e}")

st.markdown("---")

# ── Feature Highlights ──
st.markdown("### ✨ What This System Offers")
st.markdown("")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='stat-card'>
        <div style='font-size: 2.5rem; margin-bottom: 8px;'>🔬</div>
        <h3 style='color:#a5b4fc; margin:0 0 8px 0;'>Smart Prediction</h3>
        <p style='color:#94a3b8; font-size:0.9rem;'>
            Input 30 cellular features and get instant ML-powered diagnosis
            with confidence scores.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='stat-card'>
        <div style='font-size: 2.5rem; margin-bottom: 8px;'>📊</div>
        <h3 style='color:#a5b4fc; margin:0 0 8px 0;'>10 ML Models</h3>
        <p style='color:#94a3b8; font-size:0.9rem;'>
            Compare Logistic Regression, Random Forest, SVM, XGBoost,
            and more — switch models in real-time.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='stat-card'>
        <div style='font-size: 2.5rem; margin-bottom: 8px;'>📈</div>
        <h3 style='color:#a5b4fc; margin:0 0 8px 0;'>Rich Analytics</h3>
        <p style='color:#94a3b8; font-size:0.9rem;'>
            Interactive visualizations including ROC curves, confusion matrices,
            SHAP values, and feature importance.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='stat-card'>
        <div style='font-size: 2.5rem; margin-bottom: 8px;'>⚙️</div>
        <h3 style='color:#a5b4fc; margin:0 0 8px 0;'>Feature Engineering</h3>
        <p style='color:#94a3b8; font-size:0.9rem;'>
            Advanced 67-feature pipeline with ratios, PCA components,
            and interaction terms.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='stat-card'>
        <div style='font-size: 2.5rem; margin-bottom: 8px;'>🎯</div>
        <h3 style='color:#a5b4fc; margin:0 0 8px 0;'>High Accuracy</h3>
        <p style='color:#94a3b8; font-size:0.9rem;'>
            Models tuned with GridSearchCV and Stratified K-Fold
            cross-validation for optimal performance.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='stat-card'>
        <div style='font-size: 2.5rem; margin-bottom: 8px;'>📥</div>
        <h3 style='color:#a5b4fc; margin:0 0 8px 0;'>Export Results</h3>
        <p style='color:#94a3b8; font-size:0.9rem;'>
            Download prediction reports as CSV. All results
            are saved for your records.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── Quick Start ──
st.markdown("---")
st.markdown("### 🚀 Quick Start Guide")

with st.expander("How to use this application", expanded=False):
    st.markdown("""
    1. **Navigate to 🔬 Prediction** page using the sidebar
    2. **Adjust the sliders** in the sidebar to input feature values
       (or use the default mean values)
    3. **Select a ML model** from the dropdown
    4. **Click Predict** to get the diagnosis result
    5. **Explore other pages** for model comparisons, data analysis, and insights

    ---

    **First time setup:**
    ```bash
    # Install dependencies
    pip install -r requirements.txt

    # Train all models (takes ~2-5 minutes)
    python train_models.py

    # Launch the app
    streamlit run app.py
    ```
    """)

with st.expander("About the dataset", expanded=False):
    st.markdown("""
    This application uses the **Wisconsin Breast Cancer Diagnostic Dataset**:
    - **569 samples** with 30 features each
    - Features computed from digitized FNA (Fine Needle Aspirate) images
    - **10 base measurements** × 3 statistics (mean, SE, worst) = 30 features
    - Binary classification: **Benign (357)** vs **Malignant (212)**
    - Features include: radius, texture, perimeter, area, smoothness,
      compactness, concavity, concave points, symmetry, fractal dimension
    """)

# ── Footer ──
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 10px 0;'>
    <p style='margin: 0; font-size: 0.85rem;'>
        OncoScan AI v1.0 — Powered by Machine Learning
    </p>
    <p style='margin: 4px 0 0 0; font-size: 0.75rem;'>
        ⚠️ This tool is for educational purposes only. Always consult medical professionals for diagnosis.
    </p>
</div>
""", unsafe_allow_html=True)
