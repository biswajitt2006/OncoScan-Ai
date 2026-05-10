"""
📈 Data Analysis Page — OncoScan AI
Exploratory data analysis and dataset visualizations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import load_dataset, ORIGINAL_FEATURES
from utils.visualization import (
    plot_target_distribution, plot_correlation_heatmap,
    plot_feature_distributions, plot_box_plots
)

LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
st.set_page_config(page_title="Data Analysis — OncoScan AI", page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "📈", layout="wide")

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; margin-bottom:1.5rem;' class='animate-fade'>
    <h1 style='font-size:2.2rem; font-weight:800;
        background:linear-gradient(135deg,#a5b4fc,#06b6d4);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        📈 Data Analysis
    </h1>
    <p style='color:#94a3b8;'>Explore the Wisconsin Breast Cancer Diagnostic Dataset.</p>
</div>
""", unsafe_allow_html=True)

# Load data
df = load_dataset()

# ── Quick Stats ──
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Samples", df.shape[0])
with col2:
    st.metric("Features", df.shape[1] - 1)
with col3:
    benign_count = (df['diagnosis'] == 'B').sum()
    st.metric("Benign", benign_count)
with col4:
    malignant_count = (df['diagnosis'] == 'M').sum()
    st.metric("Malignant", malignant_count)

st.markdown("---")

# ── Tabs ──
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Dataset Preview", "📊 Target Distribution",
    "🔥 Correlation Heatmap", "📈 Feature Distributions", "📦 Box Plots"
])

with tab1:
    st.markdown("#### Dataset Preview")

    view_option = st.radio("View:", ["Head", "Tail", "Random Sample", "Full"], horizontal=True)
    if view_option == "Head":
        st.dataframe(df.head(15), width='stretch', hide_index=True)
    elif view_option == "Tail":
        st.dataframe(df.tail(15), width='stretch', hide_index=True)
    elif view_option == "Random Sample":
        st.dataframe(df.sample(15, random_state=42), width='stretch', hide_index=True)
    else:
        st.dataframe(df, width='stretch', hide_index=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Statistical Summary")
        st.dataframe(df.describe().round(4), width='stretch')

    with col2:
        st.markdown("#### ❓ Missing Values")
        missing = df.isnull().sum()
        missing_df = pd.DataFrame({
            'Feature': missing.index,
            'Missing Count': missing.values,
            'Missing %': (missing.values / len(df) * 100).round(2)
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        if len(missing_df) == 0:
            st.success("No missing values in the dataset! ✅")
        else:
            st.dataframe(missing_df, width='stretch', hide_index=True)

        st.markdown("#### 📐 Data Types")
        dtype_df = pd.DataFrame({
            'Feature': df.dtypes.index,
            'Type': df.dtypes.values.astype(str)
        })
        st.dataframe(dtype_df, width='stretch', hide_index=True)

with tab2:
    st.markdown("#### Target Class Distribution")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(plot_target_distribution(df), width='stretch')
    with col2:
        st.markdown("")
        st.markdown("")
        counts = df['diagnosis'].value_counts()
        st.metric("Benign (B)", f"{counts.get('B', 0)} ({counts.get('B', 0)/len(df)*100:.1f}%)")
        st.metric("Malignant (M)", f"{counts.get('M', 0)} ({counts.get('M', 0)/len(df)*100:.1f}%)")
        ratio = counts.get('B', 1) / counts.get('M', 1)
        st.metric("B/M Ratio", f"{ratio:.2f}")
        st.caption("The dataset is moderately imbalanced with more benign samples.")

with tab3:
    st.markdown("#### Feature Correlation Heatmap")
    max_feats = st.slider("Max features to display:", 8, 20, 15, key="corr_feats")
    st.plotly_chart(plot_correlation_heatmap(df, max_features=max_feats), width='stretch')

    with st.expander("📝 Correlation Insights"):
        st.markdown("""
        - **Highly correlated features** (>0.9): radius, perimeter, and area measurements
          are strongly correlated — this is expected since they all measure size.
        - **Strong predictors**: concave points, perimeter, and radius features
          show the strongest correlation with the diagnosis.
        - **Feature engineering** leverages these correlations to create more
          discriminative features.
        """)

with tab4:
    st.markdown("#### Feature Distributions by Diagnosis")

    mean_feats = [f for f in ORIGINAL_FEATURES if '_mean' in f]
    se_feats = [f for f in ORIGINAL_FEATURES if '_se' in f]
    worst_feats = [f for f in ORIGINAL_FEATURES if '_worst' in f]

    feat_group = st.selectbox("Feature group:", ["Mean Features", "SE Features", "Worst Features"])
    if feat_group == "Mean Features":
        selected = mean_feats
    elif feat_group == "SE Features":
        selected = se_feats
    else:
        selected = worst_feats

    st.plotly_chart(plot_feature_distributions(df, selected[:6]), width='stretch')

with tab5:
    st.markdown("#### Box Plots by Diagnosis")

    feat_group2 = st.selectbox("Feature group:", ["Mean", "SE", "Worst"], key="box_group")
    if feat_group2 == "Mean":
        selected2 = mean_feats
    elif feat_group2 == "SE":
        selected2 = se_feats
    else:
        selected2 = worst_feats

    st.plotly_chart(plot_box_plots(df, selected2[:6]), width='stretch')

    st.caption("Box plots show the spread and outliers of each feature, split by diagnosis class.")
