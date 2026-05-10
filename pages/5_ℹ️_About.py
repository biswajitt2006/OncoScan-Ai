"""
ℹ️ About Page — OncoScan AI
Project overview, workflow, and documentation.
"""

import streamlit as st
import os
import base64

LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
st.set_page_config(page_title="About — OncoScan AI", page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "ℹ️", layout="wide")

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; margin-bottom:1.5rem;' class='animate-fade'>
    <h1 style='font-size:2.2rem; font-weight:800;
        background:linear-gradient(135deg,#a5b4fc,#06b6d4);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        ℹ️ About This Project
    </h1>
    <p style='color:#94a3b8;'>Project overview, ML workflow, and technical documentation.</p>
</div>
""", unsafe_allow_html=True)

# ── Project Overview ──
# ── Logo for About page ──
def get_logo_b64():
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

logo_b64 = get_logo_b64()
if logo_b64:
    logo_html = f"<img src='data:image/png;base64,{logo_b64}' width='80' style='border-radius:14px; margin-right:16px; vertical-align:middle; box-shadow: 0 4px 15px rgba(99,102,241,0.2);'/>"
else:
    logo_html = ""

st.markdown(f"""
<div class='hero-banner' style='text-align:left;'>
    <div style='display:flex; align-items:center; margin-bottom:12px;'>
        {logo_html}
        <h2 style='color:#a5b4fc; margin:0;'>OncoScan AI</h2>
    </div>
    <p style='color:#cbd5e1; font-size:1.05rem; line-height:1.7;'>
        <b>OncoScan AI</b> is a <b>machine learning-powered diagnostic platform</b> that predicts
        whether a breast tumor is benign or malignant based on cellular features extracted
        from Fine Needle Aspirate (FNA) images. It uses the
        <b>Wisconsin Breast Cancer Diagnostic Dataset</b> and employs advanced feature
        engineering and multiple ML algorithms to achieve high prediction accuracy.
    </p>
</div>
""", unsafe_allow_html=True)

# ── ML Workflow ──
st.markdown("### 🔄 Machine Learning Workflow")

st.markdown("""
```
  ┌──────────────┐    ┌──────────────────┐    ┌─────────────────┐
  │  Raw Data    │───▶│ Feature Engineer. │───▶│  StandardScaler │
  │ (30 features)│    │ (30 → 67 features│    │  (Normalization)│
  └──────────────┘    └──────────────────┘    └────────┬────────┘
                                                       │
  ┌──────────────┐    ┌──────────────────┐    ┌────────▼────────┐
  │  Prediction  │◀───│  Model Inference │◀───│  Trained Model  │
  │  (B or M)    │    │  + Probability   │    │  (from .pkl)    │
  └──────────────┘    └──────────────────┘    └─────────────────┘
```
""")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📐 Feature Engineering Pipeline")
    st.markdown("""
    **30 → 67 features** through:

    | Category | Count | Description |
    |----------|-------|-------------|
    | Original | 30 | Mean, SE, Worst for 10 base measurements |
    | Worst/Mean Ratios | 10 | How much worse the worst values are |
    | Coefficient of Variation | 10 | Variability relative to mean |
    | Interaction Terms | 5 | Cross-feature products |
    | Irregularity Scores | 2 | Combined shape irregularity |
    | Volume Proxies | 2 | Radius³ estimates |
    | Log Transforms | 3 | Area and volume log transforms |
    | PCA Components | 5 | Principal component projections |
    """)

with col2:
    st.markdown("#### 🤖 Trained Models")
    st.markdown("""
    All models trained with **GridSearchCV** + **StratifiedKFold(5)**:

    | # | Model | Type |
    |---|-------|------|
    | 1 | Logistic Regression | Linear |
    | 2 | Random Forest | Ensemble (Bagging) |
    | 3 | SVM | Kernel-based |
    | 4 | Decision Tree | Tree-based |
    | 5 | KNN | Instance-based |
    | 6 | Gradient Boosting | Ensemble (Boosting) |
    | 7 | XGBoost | Ensemble (Boosting) |
    | 8 | Naive Bayes | Probabilistic |
    | 9 | Neural Network (ANN) | Deep Learning |
    | 10 | Ensemble (Voting) | Meta-ensemble |
    """)

# ── Technologies ──
st.markdown("---")
st.markdown("### 🛠️ Technologies Used")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    **🐍 Backend**
    - Python 3.11+
    - Scikit-learn
    - XGBoost
    - NumPy / Pandas
    - SHAP
    """)

with col2:
    st.markdown("""
    **🎨 Frontend**
    - Streamlit
    - Custom CSS
    - Glassmorphism UI
    - Dark Theme
    """)

with col3:
    st.markdown("""
    **📊 Visualization**
    - Plotly (Interactive)
    - Matplotlib
    - Seaborn
    - Custom Charts
    """)

with col4:
    st.markdown("""
    **☁️ Deployment**
    - Streamlit Cloud
    - Render / Railway
    - HuggingFace Spaces
    - Pickle Serialization
    """)

# ── Dataset Info ──
st.markdown("---")
st.markdown("### 📁 Dataset Information")

st.markdown("""
| Property | Value |
|----------|-------|
| **Name** | Wisconsin Breast Cancer Diagnostic Dataset |
| **Source** | UCI Machine Learning Repository / Kaggle |
| **Samples** | 569 |
| **Features** | 30 (10 base × 3 statistics) |
| **Classes** | Benign (357, 62.7%) / Malignant (212, 37.3%) |
| **Task** | Binary Classification |
| **Feature Source** | Digitized FNA images of breast masses |
""")

st.markdown("""
**10 Base Measurements:**
Radius, Texture, Perimeter, Area, Smoothness, Compactness,
Concavity, Concave Points, Symmetry, Fractal Dimension

Each measured as: **Mean**, **Standard Error**, and **Worst** (mean of 3 largest values)
""")

# ── How To ──
st.markdown("---")
st.markdown("### 📖 How To")

with st.expander("🔧 How to train models"):
    st.code("""
# From the project root directory:
python train_models.py

# This will:
# 1. Load Cancer_Data.csv
# 2. Engineer 67 features from 30 original
# 3. Train 10 ML models with GridSearchCV
# 4. Save all .pkl files to models/
# 5. Save evaluation metrics
# Training takes ~2-5 minutes
    """, language="bash")

with st.expander("🚀 How to run the app"):
    st.code("""
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

# The app opens at http://localhost:8501
    """, language="bash")

with st.expander("☁️ How to deploy"):
    st.markdown("""
    **Streamlit Cloud:**
    1. Push code to GitHub
    2. Go to [share.streamlit.io](https://share.streamlit.io)
    3. Connect your repo and select `app.py`
    4. Deploy!

    **Render / Railway:**
    1. Push code to GitHub
    2. Create new Web Service
    3. Set build command: `pip install -r requirements.txt`
    4. Set start command: `streamlit run app.py --server.port $PORT --server.headless true`
    """)

with st.expander("➕ How to add new models"):
    st.markdown("""
    1. Open `train_models.py`
    2. Add your model to the `get_model_configs()` function:
    ```python
    "My New Model": {
        "model": MyModelClass(random_state=42),
        "params": {"param1": [val1, val2], "param2": [val3]},
        "file": "my_new_model.pkl"
    }
    ```
    3. Add the model to `utils/model_loader.py` `MODEL_REGISTRY`
    4. Re-run `python train_models.py`
    """)

# ── Footer ──
st.markdown("---")
st.markdown("""
<div style='text-align:center; padding:20px 0; color:#64748b;'>
    <p style='font-size:0.9rem;'>
        ⚠️ <b>Disclaimer:</b> This application is for <b>educational and research purposes only</b>.
        It is not a substitute for professional medical diagnosis.
        Always consult qualified healthcare professionals.
    </p>
</div>
""", unsafe_allow_html=True)
