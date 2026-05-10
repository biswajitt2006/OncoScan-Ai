"""
Visualization Module for Cancer Detection Application.
Provides Plotly-based interactive charts with dark theme.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Color Palette
COLORS = {
    'benign': '#00c853', 'malignant': '#ff1744',
    'primary': '#6366f1', 'secondary': '#8b5cf6', 'accent': '#06b6d4',
    'bg_dark': '#0f172a', 'bg_card': '#1e293b',
    'text': '#e2e8f0', 'grid': '#334155',
}
MODEL_COLORS = [
    '#6366f1', '#8b5cf6', '#06b6d4', '#10b981', '#f59e0b',
    '#ef4444', '#ec4899', '#14b8a6', '#f97316', '#84cc16'
]

def _dark_layout(fig, title="", height=450):
    fig.update_layout(
        template='plotly_dark', title=dict(text=title, font=dict(size=18, color=COLORS['text'])),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,23,42,0.6)',
        font=dict(color=COLORS['text'], family='Inter, sans-serif'),
        height=height, margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(bgcolor='rgba(30,41,59,0.8)', bordercolor=COLORS['grid'], borderwidth=1)
    )
    fig.update_xaxes(gridcolor=COLORS['grid'], zeroline=False)
    fig.update_yaxes(gridcolor=COLORS['grid'], zeroline=False)
    return fig


def plot_prediction_gauge(prob_malignant):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob_malignant * 100,
        number=dict(suffix="%", font=dict(size=40, color=COLORS['text'])),
        title=dict(text="Malignancy Probability", font=dict(size=16, color=COLORS['text'])),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=COLORS['text']),
            bar=dict(color='rgba(99,102,241,0.8)'),
            bgcolor='rgba(30,41,59,0.5)', borderwidth=2, bordercolor=COLORS['grid'],
            steps=[
                dict(range=[0, 30], color='rgba(0,200,83,0.3)'),
                dict(range=[30, 60], color='rgba(245,158,11,0.3)'),
                dict(range=[60, 100], color='rgba(255,23,68,0.3)')
            ],
            threshold=dict(line=dict(color="#ff1744", width=3), thickness=0.8, value=50)
        )
    ))
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['text'], family='Inter, sans-serif'), height=300, margin=dict(l=30,r=30,t=60,b=20))
    return fig


def plot_prediction_probabilities(probs, labels=None):
    if labels is None: labels = ['Benign', 'Malignant']
    fig = go.Figure(data=[go.Bar(
        x=labels, y=[p*100 for p in probs],
        marker_color=[COLORS['benign'], COLORS['malignant']],
        text=[f"{p*100:.1f}%" for p in probs], textposition='auto', textfont=dict(size=16, color='white')
    )])
    fig = _dark_layout(fig, "Prediction Probabilities", 350)
    fig.update_yaxes(range=[0, 105], title="Probability (%)")
    return fig


def plot_multi_model_predictions(results):
    names, pb, pm = [], [], []
    for r in results:
        if 'error' not in r:
            names.append(r['model_name']); pb.append(r['probability'][0]*100); pm.append(r['probability'][1]*100)
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Benign', x=names, y=pb, marker_color=COLORS['benign'], opacity=0.85))
    fig.add_trace(go.Bar(name='Malignant', x=names, y=pm, marker_color=COLORS['malignant'], opacity=0.85))
    fig = _dark_layout(fig, "Model Prediction Comparison", 400)
    fig.update_layout(barmode='group')
    fig.update_yaxes(title="Probability (%)")
    return fig


def plot_model_comparison(metrics_dict, metric_name='accuracy'):
    models = list(metrics_dict.keys())
    values = [metrics_dict[m].get(metric_name, 0) for m in models]
    pairs = sorted(zip(models, values), key=lambda x: x[1], reverse=True)
    if pairs: models, values = zip(*pairs)
    else: models, values = [], []
    colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(models))]
    fig = go.Figure(data=[go.Bar(
        x=list(models), y=list(values), marker_color=colors,
        text=[f"{v:.4f}" for v in values], textposition='outside', textfont=dict(size=12, color=COLORS['text'])
    )])
    title = metric_name.replace('_', ' ').title()
    fig = _dark_layout(fig, f"Model Comparison — {title}", 420)
    fig.update_yaxes(title=title, range=[min(values)*0.9 if values else 0, 1.05])
    return fig


def plot_all_metrics_comparison(metrics_dict):
    keys = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
    models = list(metrics_dict.keys())
    fig = go.Figure()
    for i, (k, l) in enumerate(zip(keys, labels)):
        vals = [metrics_dict[m].get(k, 0) for m in models]
        fig.add_trace(go.Bar(name=l, x=models, y=vals, marker_color=MODEL_COLORS[i], opacity=0.85))
    fig = _dark_layout(fig, "All Metrics Comparison", 500)
    fig.update_layout(barmode='group')
    fig.update_yaxes(title="Score", range=[0, 1.05])
    return fig


def plot_radar_chart(metrics_dict):
    keys = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
    fig = go.Figure()
    for i, (name, met) in enumerate(metrics_dict.items()):
        vals = [met.get(k, 0) for k in keys]
        vals.append(vals[0])
        fig.add_trace(go.Scatterpolar(r=vals, theta=labels+[labels[0]], fill='toself', name=name,
            line_color=MODEL_COLORS[i % len(MODEL_COLORS)], opacity=0.7))
    fig.update_layout(
        polar=dict(bgcolor='rgba(15,23,42,0.6)',
            radialaxis=dict(visible=True, range=[0,1], gridcolor=COLORS['grid'], tickfont=dict(color=COLORS['text'])),
            angularaxis=dict(gridcolor=COLORS['grid'], tickfont=dict(color=COLORS['text'], size=11))),
        paper_bgcolor='rgba(0,0,0,0)', font=dict(color=COLORS['text'], family='Inter, sans-serif'),
        title=dict(text="Model Performance Radar", font=dict(size=18)), height=500,
        margin=dict(l=60,r=60,t=70,b=40),
        legend=dict(bgcolor='rgba(30,41,59,0.8)', bordercolor=COLORS['grid'], borderwidth=1, font=dict(size=10)))
    return fig


def plot_confusion_matrix(y_true, y_pred, model_name="Model"):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    labels = ['Benign', 'Malignant']
    text = [[str(cm[i][j]) for j in range(2)] for i in range(2)]
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale=[[0,'rgba(99,102,241,0.2)'],[1,'rgba(99,102,241,0.9)']],
        text=text, texttemplate="%{text}", textfont=dict(size=24, color='white'),
        showscale=False))
    fig = _dark_layout(fig, f"Confusion Matrix — {model_name}", 380)
    fig.update_xaxes(title="Predicted"); fig.update_yaxes(title="Actual")
    return fig


def plot_roc_curves(roc_data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',line=dict(dash='dash',color='rgba(255,255,255,0.3)',width=1),name='Random'))
    for i, (name, data) in enumerate(roc_data.items()):
        fig.add_trace(go.Scatter(x=data['fpr'],y=data['tpr'],mode='lines',
            name=f"{name} (AUC={data['auc']:.4f})", line=dict(color=MODEL_COLORS[i%len(MODEL_COLORS)],width=2.5)))
    fig = _dark_layout(fig, "ROC Curves — All Models", 480)
    fig.update_xaxes(title="False Positive Rate"); fig.update_yaxes(title="True Positive Rate")
    return fig


def plot_cv_scores(cv_data):
    fig = go.Figure()
    for i, (name, scores) in enumerate(cv_data.items()):
        fig.add_trace(go.Box(y=scores, name=name, marker_color=MODEL_COLORS[i%len(MODEL_COLORS)], boxmean=True))
    fig = _dark_layout(fig, "Cross-Validation Score Distribution", 450)
    fig.update_yaxes(title="Accuracy Score")
    return fig


def plot_target_distribution(df):
    counts = df['diagnosis'].value_counts()
    labels = ['Benign (B)' if i=='B' else 'Malignant (M)' for i in counts.index]
    colors = [COLORS['benign'] if i=='B' else COLORS['malignant'] for i in counts.index]
    fig = go.Figure(data=[go.Pie(labels=labels, values=counts.values, hole=0.45,
        marker=dict(colors=colors, line=dict(color='rgba(255,255,255,0.3)',width=2)),
        textinfo='label+percent+value', textfont=dict(size=14, color='white'))])
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color=COLORS['text'], family='Inter, sans-serif'),
        title=dict(text="Target Distribution", font=dict(size=18,color=COLORS['text'])), height=380,
        margin=dict(l=20,r=20,t=60,b=20), legend=dict(bgcolor='rgba(30,41,59,0.8)'))
    return fig


def plot_correlation_heatmap(df, max_features=15):
    ndf = df.select_dtypes(include=[np.number])
    if 'diagnosis' not in ndf.columns and 'diagnosis' in df.columns:
        ndf['diagnosis_enc'] = (df['diagnosis']=='M').astype(int)
    corr = ndf.corr()
    if corr.shape[0] > max_features:
        key = 'diagnosis_enc' if 'diagnosis_enc' in corr.columns else corr.var().idxmax()
        top = corr[key].abs().nlargest(max_features).index.tolist()
        corr = corr.loc[top, top]
    labels = [c.replace('_mean','_m').replace('_worst','_w').replace('_se','_s')[:18] for c in corr.columns]
    fig = go.Figure(data=go.Heatmap(z=corr.values, x=labels, y=labels, colorscale='RdBu_r', zmid=0,
        text=np.round(corr.values,2), texttemplate="%{text}", textfont=dict(size=9)))
    fig = _dark_layout(fig, "Feature Correlation Heatmap", 550)
    fig.update_xaxes(tickangle=45)
    return fig


def plot_feature_distributions(df, features, hue_col='diagnosis'):
    n = min(len(features), 6); cols = 3; rows = (n+2)//3
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=features[:n])
    for i, feat in enumerate(features[:n]):
        r, c = i//cols+1, i%cols+1
        if hue_col in df.columns:
            for label, color in [('B',COLORS['benign']),('M',COLORS['malignant'])]:
                fig.add_trace(go.Histogram(x=df[df[hue_col]==label][feat], name=label,
                    marker_color=color, opacity=0.6, showlegend=(i==0), nbinsx=30), row=r, col=c)
        else:
            fig.add_trace(go.Histogram(x=df[feat], marker_color=COLORS['primary'], opacity=0.7, nbinsx=30), row=r, col=c)
    fig = _dark_layout(fig, "Feature Distributions by Diagnosis", 250*rows)
    fig.update_layout(barmode='overlay')
    return fig


def plot_box_plots(df, features, hue_col='diagnosis'):
    fig = go.Figure()
    for feat in features[:6]:
        if hue_col in df.columns:
            for label, color in [('B',COLORS['benign']),('M',COLORS['malignant'])]:
                fig.add_trace(go.Box(y=df[df[hue_col]==label][feat], name=f"{feat[:15]}({label})", marker_color=color, opacity=0.7))
    fig = _dark_layout(fig, "Feature Box Plots by Diagnosis", 450)
    return fig


def plot_feature_importance(model, feature_names, top_n=20):
    if hasattr(model, 'feature_importances_'): imp = model.feature_importances_
    elif hasattr(model, 'coef_'): imp = np.abs(model.coef_[0])
    else: return None
    idx = np.argsort(imp)[-top_n:]
    feats = [feature_names[i] for i in idx]; vals = imp[idx]
    fig = go.Figure(data=[go.Bar(x=vals, y=feats, orientation='h',
        marker=dict(color=vals, colorscale='Viridis', line=dict(color='rgba(255,255,255,0.2)',width=1)),
        text=[f"{v:.4f}" for v in vals], textposition='outside', textfont=dict(size=10, color=COLORS['text']))])
    fig = _dark_layout(fig, f"Top {top_n} Feature Importances", max(400,top_n*22))
    fig.update_xaxes(title="Importance")
    return fig


def plot_feature_contribution(raw_input, feat_ranges):
    feats = list(raw_input.keys())[:15]
    devs = [(raw_input[f]-feat_ranges[f]['mean'])/(feat_ranges[f]['std']+1e-10) for f in feats]
    colors = [COLORS['malignant'] if d>0 else COLORS['benign'] for d in devs]
    fig = go.Figure(data=[go.Bar(x=devs, y=[f[:20] for f in feats], orientation='h',
        marker_color=colors, opacity=0.8, text=[f"{d:+.2f}σ" for d in devs],
        textposition='outside', textfont=dict(size=10, color=COLORS['text']))])
    fig = _dark_layout(fig, "Feature Deviation from Mean", 450)
    fig.update_xaxes(title="Standard Deviations from Mean")
    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    return fig
