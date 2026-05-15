import streamlit as st
import pandas as pd
import numpy as np
import io
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score, f1_score, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudGuard Pro",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
.stApp{background:linear-gradient(135deg,#0a0e1a 0%,#0d1b2a 50%,#0a1628 100%);color:#e2e8f0;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1b2a,#0a1628);border-right:1px solid #1e3a5f;}
section[data-testid="stSidebar"] *{color:#cbd5e1!important;}
.hero-header{text-align:center;padding:2rem 1rem 1.2rem;border-bottom:1px solid #1e3a5f;margin-bottom:2rem;}
.hero-title{font-family:'Space Mono',monospace;font-size:2.4rem;font-weight:700;color:#38bdf8;letter-spacing:-1px;text-shadow:0 0 40px rgba(56,189,248,.3);}
.hero-sub{font-size:.88rem;color:#64748b;letter-spacing:2px;text-transform:uppercase;}
.metric-card{background:rgba(14,30,50,.8);border:1px solid #1e3a5f;border-radius:12px;padding:1rem 1.2rem;margin-bottom:.8rem;transition:border-color .2s;}
.metric-card:hover{border-color:#38bdf8;}
.metric-label{font-size:.68rem;color:#64748b;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:.25rem;}
.metric-value{font-family:'Space Mono',monospace;font-size:1.7rem;font-weight:700;color:#38bdf8;}
.metric-value.danger{color:#f87171;} .metric-value.success{color:#34d399;}
.verdict-fraud{background:rgba(248,113,113,.12);border:2px solid #f87171;border-radius:16px;padding:1.8rem;text-align:center;animation:pulse-red 2s infinite;}
.verdict-legit{background:rgba(52,211,153,.1);border:2px solid #34d399;border-radius:16px;padding:1.8rem;text-align:center;}
.verdict-icon{font-size:2.8rem;margin-bottom:.3rem;}
.verdict-text{font-family:'Space Mono',monospace;font-size:1.4rem;font-weight:700;}
@keyframes pulse-red{0%,100%{box-shadow:0 0 0 0 rgba(248,113,113,.3);}50%{box-shadow:0 0 20px 6px rgba(248,113,113,.15);}}
.section-title{font-family:'Space Mono',monospace;font-size:.95rem;color:#38bdf8;border-left:3px solid #38bdf8;padding-left:.8rem;margin:1.4rem 0 .8rem;text-transform:uppercase;letter-spacing:1px;}
.explain-bar-fraud{background:rgba(248,113,113,.25);border-left:3px solid #f87171;border-radius:6px;padding:.5rem .8rem;margin:.3rem 0;font-size:.85rem;}
.explain-bar-safe{background:rgba(52,211,153,.15);border-left:3px solid #34d399;border-radius:6px;padding:.5rem .8rem;margin:.3rem 0;font-size:.85rem;}
.tag{display:inline-block;background:rgba(56,189,248,.1);border:1px solid #38bdf8;border-radius:6px;padding:.2rem .55rem;font-size:.75rem;color:#38bdf8;margin:.12rem;}
.upload-hint{background:rgba(56,189,248,.06);border:1px dashed #38bdf8;border-radius:12px;padding:1.1rem;text-align:center;color:#94a3b8;font-size:.83rem;margin-bottom:1rem;}
</style>
""", unsafe_allow_html=True)

# ── Dark matplotlib ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":"#0d1b2a","axes.facecolor":"#0a1020",
    "axes.edgecolor":"#1e3a5f","axes.labelcolor":"#94a3b8",
    "xtick.color":"#64748b","ytick.color":"#64748b",
    "text.color":"#e2e8f0","grid.color":"#1e3a5f",
    "grid.linestyle":"--","grid.alpha":.5,
})

# ── Synthetic dataset ─────────────────────────────────────────────────────────
@st.cache_data
def generate_dataset(n=10000, fraud_ratio=0.02, seed=42):
    rng = np.random.RandomState(seed)
    nf  = int(n * fraud_ratio); nl = n - nf
    def make(count, fraud=False):
        sh = 2.5 if fraud else 0.0
        V  = rng.randn(count, 28) + sh * rng.choice([-1,1], size=(count,28))
        df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1,29)])
        df["Amount"] = rng.exponential(200 if fraud else 50, count)
        df["Time"]   = rng.uniform(0, 172800, count)
        df["Class"]  = int(fraud)
        return df
    return pd.concat([make(nl), make(nf, True)],
                     ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

# ── Train all models ──────────────────────────────────────────────────────────
@st.cache_resource
def train_all(df, k=20):
    feat_cols = [c for c in df.columns if c != "Class"]
    X, y = df[feat_cols].values, df["Class"].values

    scaler   = StandardScaler()
    X_sc     = scaler.fit_transform(X)
    selector = SelectKBest(f_classif, k=k)
    X_sel    = selector.fit_transform(X_sc, y)
    sel_names = [feat_cols[i] for i in selector.get_support(indices=True)]

    X_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=.2,
                                               random_state=42, stratify=y)
    X_tr_res, y_tr_res = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

    def fit_eval(clf):
        clf.fit(X_tr_res, y_tr_res)
        yp  = clf.predict(X_te)
        ypr = clf.predict_proba(X_te)[:,1] if hasattr(clf,"predict_proba") else clf.decision_function(X_te)
        return clf, {
            "accuracy":  accuracy_score(y_te, yp),
            "precision": precision_score(y_te, yp, zero_division=0),
            "recall":    recall_score(y_te, yp, zero_division=0),
            "f1":        f1_score(y_te, yp, zero_division=0),
            "roc_auc":   roc_auc_score(y_te, ypr),
            "cm":        confusion_matrix(y_te, yp),
            "report":    classification_report(y_te, yp, output_dict=True),
            "y_test":    y_te, "y_prob": ypr,
        }

    models = {}
    models["Logistic Regression"] = fit_eval(
        LogisticRegression(class_weight="balanced", max_iter=1000, C=.1, random_state=42))
    models["Random Forest"] = fit_eval(
        RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1))
    models["SVM"] = fit_eval(
        SVC(class_weight="balanced", kernel="rbf", probability=True, random_state=42, C=1.0))
    models["KNN"] = fit_eval(
        KNeighborsClassifier(n_neighbors=5, n_jobs=-1))
    if XGB_AVAILABLE:
        scale_pos = int((y==0).sum()) // max(int((y==1).sum()), 1)
        models["XGBoost"] = fit_eval(
            xgb.XGBClassifier(scale_pos_weight=scale_pos, n_estimators=100,
                               random_state=42, eval_metric="logloss", verbosity=0))

    return models, scaler, selector, sel_names, feat_cols

# ── PDF Report generator ──────────────────────────────────────────────────────
def generate_pdf_report(model_name, metrics, amount, prediction, probability):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            rightMargin=inch*0.7, leftMargin=inch*0.7,
                            topMargin=inch*0.7, bottomMargin=inch*0.7)
    styles = getSampleStyleSheet()
    title_style  = ParagraphStyle("T", parent=styles["Title"],  fontSize=18, textColor=colors.HexColor("#1e40af"))
    head_style   = ParagraphStyle("H", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1e40af"))
    normal_style = styles["Normal"]
    story = []

    story.append(Paragraph("FraudGuard Pro – Transaction Report", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"Model: {model_name} | Amount: ${amount:.2f}", normal_style))
    story.append(Spacer(1, 6))

    verdict = "FRAUDULENT" if prediction == 1 else "LEGITIMATE"
    col = colors.HexColor("#dc2626") if prediction == 1 else colors.HexColor("#16a34a")
    story.append(Paragraph(f"<font color='#{('dc2626' if prediction==1 else '16a34a')}'><b>Verdict: {verdict} ({probability*100:.1f}% fraud probability)</b></font>", normal_style))
    story.append(Spacer(1, 14))

    story.append(Paragraph("Model Performance Metrics", head_style))
    story.append(Spacer(1, 6))

    data = [["Metric", "Value"],
            ["Accuracy",  f"{metrics['accuracy']:.4f}"],
            ["Precision", f"{metrics['precision']:.4f}"],
            ["Recall",    f"{metrics['recall']:.4f}"],
            ["F1-Score",  f"{metrics['f1']:.4f}"],
            ["ROC-AUC",   f"{metrics['roc_auc']:.4f}"]]

    tbl = Table(data, colWidths=[2.5*inch, 2*inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1e40af")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f0f4ff"), colors.white]),
        ("GRID",       (0,0), (-1,-1), .5, colors.HexColor("#c7d2fe")),
        ("FONTSIZE",   (0,0), (-1,-1), 11),
        ("ALIGN",      (1,0), (1,-1), "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Confusion Matrix", head_style))
    story.append(Spacer(1, 6))
    cm = metrics["cm"]
    cm_data = [["", "Pred Legit", "Pred Fraud"],
               ["Actual Legit", str(cm[0][0]), str(cm[0][1])],
               ["Actual Fraud", str(cm[1][0]), str(cm[1][1])]]
    cm_tbl = Table(cm_data, colWidths=[1.8*inch, 1.5*inch, 1.5*inch])
    cm_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1e40af")),
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#1e40af")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("TEXTCOLOR",  (0,0), (0,-1), colors.white),
        ("FONTNAME",   (0,0), (-1,-1), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (1,1), (-1,-1), [colors.HexColor("#f0f4ff"), colors.white]),
        ("GRID",       (0,0), (-1,-1), .5, colors.HexColor("#c7d2fe")),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("FONTSIZE",   (0,0), (-1,-1), 11),
        ("TOPPADDING", (0,0), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ]))
    story.append(cm_tbl)
    doc.build(story)
    buf.seek(0)
    return buf

# ── Excel report ──────────────────────────────────────────────────────────────
def generate_excel_report(all_models_dict):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        rows = []
        for name, (_, m) in all_models_dict.items():
            rows.append({"Model": name, "Accuracy": round(m["accuracy"],4),
                         "Precision": round(m["precision"],4),
                         "Recall": round(m["recall"],4),
                         "F1-Score": round(m["f1"],4),
                         "ROC-AUC": round(m["roc_auc"],4)})
        pd.DataFrame(rows).to_excel(writer, sheet_name="Model Comparison", index=False)

        for name, (_, m) in all_models_dict.items():
            r = m["report"]
            rdf = pd.DataFrame({
                "Class":     ["Legitimate","Fraud","Macro Avg","Weighted Avg"],
                "Precision": [r["0"]["precision"], r["1"]["precision"],
                              r["macro avg"]["precision"], r["weighted avg"]["precision"]],
                "Recall":    [r["0"]["recall"],    r["1"]["recall"],
                              r["macro avg"]["recall"],    r["weighted avg"]["recall"]],
                "F1-Score":  [r["0"]["f1-score"],  r["1"]["f1-score"],
                              r["macro avg"]["f1-score"],  r["weighted avg"]["f1-score"]],
            })
            sheet = name[:31]
            rdf.to_excel(writer, sheet_name=sheet, index=False)
    buf.seek(0)
    return buf

# ── Prediction explanation ────────────────────────────────────────────────────
def explain_prediction(model, model_name, X_input, sel_names, prediction, probability):
    """Return top contributing features pushing toward fraud or legit."""
    try:
        if model_name == "Logistic Regression":
            coef   = model.coef_[0]
            contribs = coef * X_input[0]
        elif model_name == "Random Forest":
            contribs = model.feature_importances_ * np.abs(X_input[0])
        elif model_name == "XGBoost":
            contribs = model.feature_importances_ * np.abs(X_input[0])
        elif model_name == "KNN":
            contribs = np.abs(X_input[0])
        elif model_name == "SVM":
            contribs = np.abs(X_input[0])
        else:
            return None

        top_idx = np.argsort(np.abs(contribs))[-8:][::-1]
        return [(sel_names[i], float(contribs[i])) for i in top_idx]
    except Exception:
        return None

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛡️ FraudGuard Pro")
    st.markdown("---")
    page = st.radio("Navigation", [
        "📊 Dashboard",
        "🔍 Single Transaction",
        "📁 Batch Prediction",
        "📈 Model Comparison",
    ])
    st.markdown("---")
    st.markdown("**Settings**")
    k_feat       = st.slider("Top K Features", 5, 28, 20)
    active_model = st.selectbox("Active Model",
                                ["Logistic Regression","Random Forest","SVM","KNN"]
                                + (["XGBoost"] if XGB_AVAILABLE else []))
    st.markdown("---")
    use_upload   = st.checkbox("Upload your own CSV")
    uploaded_file = None
    if use_upload:
        uploaded_file = st.file_uploader("creditcard.csv", type=["csv"],
                                         label_visibility="collapsed")
    st.markdown("---")
    tags = ["SMOTE","LogReg","RandomForest","SVM","KNN","XGBoost","SelectKBest","ROC-AUC","F1","PDF Export"]
    st.markdown(" ".join(f"<span class='tag'>{t}</span>" for t in tags), unsafe_allow_html=True)

# ── Load data & train ─────────────────────────────────────────────────────────
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        if "Class" not in df.columns:
            st.error("CSV must have a 'Class' column (0=Legit, 1=Fraud)."); st.stop()
        st.sidebar.success(f"✅ {len(df):,} rows loaded")
    except Exception as e:
        st.sidebar.error(str(e)); df = generate_dataset()
else:
    df = generate_dataset()

with st.spinner("Training models…"):
    all_models, scaler, selector, sel_names, feat_cols = train_all(df, k=k_feat)

model, metrics = all_models[active_model]

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown("""<div class='hero-header'>
        <div class='hero-title'>🛡️ FraudGuard Pro</div>
        <div class='hero-sub'>SMOTE · Logistic Regression · Random Forest · SVM · KNN · XGBoost</div>
    </div>""", unsafe_allow_html=True)

    fraud_n = int(df["Class"].sum())
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.markdown(f"<div class='metric-card'><div class='metric-label'>Total Transactions</div><div class='metric-value'>{len(df):,}</div></div>", unsafe_allow_html=True)
    with c2: st.markdown(f"<div class='metric-card'><div class='metric-label'>Fraud Cases</div><div class='metric-value danger'>{fraud_n:,}</div></div>", unsafe_allow_html=True)
    with c3: st.markdown(f"<div class='metric-card'><div class='metric-label'>ROC-AUC ({active_model[:3]})</div><div class='metric-value'>{metrics['roc_auc']:.3f}</div></div>", unsafe_allow_html=True)
    with c4: st.markdown(f"<div class='metric-card'><div class='metric-label'>Recall</div><div class='metric-value success'>{metrics['recall']:.3f}</div></div>", unsafe_allow_html=True)
    with c5: st.markdown(f"<div class='metric-card'><div class='metric-label'>F1 Score</div><div class='metric-value'>{metrics['f1']:.3f}</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Class Distribution – Before vs After SMOTE</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        counts = df["Class"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5,3.4))
        bars = ax.bar(["Legitimate","Fraud"], counts.values, color=["#34d399","#f87171"], width=.5, edgecolor="none")
        for b,v in zip(bars, counts.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+15, f"{v:,}", ha="center", color="#e2e8f0", fontsize=10)
        ax.set_title("Original (Imbalanced)", color="#38bdf8", fontsize=11)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        st.pyplot(fig, use_container_width=True); plt.close()
    with col2:
        nl = int((df["Class"]==0).sum())
        fig, ax = plt.subplots(figsize=(5,3.4))
        bars = ax.bar(["Legitimate","Fraud (SMOTE)"], [nl,nl], color=["#34d399","#a78bfa"], width=.5, edgecolor="none")
        for b,v in zip(bars,[nl,nl]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+15, f"{v:,}", ha="center", color="#e2e8f0", fontsize=10)
        ax.set_title("After SMOTE (Balanced)", color="#38bdf8", fontsize=11)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown(f"<div class='section-title'>Confusion Matrix – {active_model}</div>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(metrics["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred Legit","Pred Fraud"],
                yticklabels=["Actual Legit","Actual Fraud"],
                ax=ax, linewidths=.5, linecolor="#1e3a5f",
                annot_kws={"size":14,"weight":"bold"})
    ax.set_title("Confusion Matrix", color="#38bdf8", fontsize=12)
    st.pyplot(fig, use_container_width=True); plt.close()

    # Excel download on dashboard
    st.markdown("<div class='section-title'>Download Full Report</div>", unsafe_allow_html=True)
    xl = generate_excel_report(all_models)
    st.download_button("⬇️ Download Excel Report (All Models)",
                       xl, "fraudguard_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: SINGLE TRANSACTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Single Transaction":
    st.markdown("<div class='hero-header'><div class='hero-title'>🔍 Single Transaction</div><div class='hero-sub'>Enter details · Get verdict · Understand why</div></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1: amount = st.number_input("Transaction Amount (₹/$)", min_value=0.0, value=150.0, step=.01)
    with col2: time_v = st.number_input("Time (seconds from first transaction)", min_value=0.0, value=50000.0)

    st.markdown("**PCA Feature Values V1–V28** — Leave as 0 for average behaviour.")
    v_vals = []
    cols_ui = st.columns(7)
    for i in range(28):
        with cols_ui[i%7]:
            v_vals.append(st.number_input(f"V{i+1}", value=0.0, step=.01, key=f"v{i+1}"))

    if st.button("⚡ Analyze Transaction", use_container_width=True):
        inp = pd.DataFrame([v_vals+[amount, time_v]],
                           columns=[f"V{i}" for i in range(1,29)]+["Amount","Time"])
        X_sc  = scaler.transform(inp[feat_cols])
        X_sel = selector.transform(X_sc)

        pred = model.predict(X_sel)[0]
        prob = (model.predict_proba(X_sel)[0][1]
                if hasattr(model,"predict_proba")
                else float(pred))

        st.markdown("---")
        if pred == 1:
            st.markdown(f"""<div class='verdict-fraud'>
                <div class='verdict-icon'>🚨</div>
                <div class='verdict-text' style='color:#f87171'>FRAUDULENT TRANSACTION</div>
                <p style='color:#fca5a5;margin-top:.4rem'>Fraud probability: <b>{prob*100:.1f}%</b> · Model: {active_model}</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class='verdict-legit'>
                <div class='verdict-icon'>✅</div>
                <div class='verdict-text' style='color:#34d399'>LEGITIMATE TRANSACTION</div>
                <p style='color:#6ee7b7;margin-top:.4rem'>Fraud probability: <b>{prob*100:.1f}%</b> · Model: {active_model}</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.progress(float(np.clip(prob,0,1)), text=f"Fraud Risk Score: {prob*100:.1f}%")

        # ── WHY FRAUD? Explanation ────────────────────────────────────────────
        st.markdown("<div class='section-title'>🧠 Why This Prediction? (Feature Contributions)</div>", unsafe_allow_html=True)
        explanations = explain_prediction(model, active_model, X_sel, sel_names, pred, prob)

        if explanations:
            st.caption("Features pushing toward **🚨 Fraud** (red) or **✅ Legitimate** (green):")
            for feat, contrib in explanations:
                direction = "fraud" if contrib > 0 else "safe"
                icon      = "🔴" if contrib > 0 else "🟢"
                label     = "→ Fraud" if contrib > 0 else "→ Legit"
                bar_class = "explain-bar-fraud" if contrib > 0 else "explain-bar-safe"
                bar_width = min(int(abs(contrib) / max(abs(c) for _,c in explanations) * 100), 100)
                st.markdown(f"""<div class='{bar_class}'>
                    {icon} <b>{feat}</b> &nbsp;
                    <span style='color:#94a3b8;font-size:.8rem'>{label} &nbsp;|&nbsp; contribution: {contrib:+.4f}</span>
                    <div style='background:{"#f87171" if contrib>0 else "#34d399"};height:4px;
                         width:{bar_width}%;border-radius:2px;margin-top:.4rem;opacity:.7'></div>
                </div>""", unsafe_allow_html=True)

            # Explanation chart
            feats  = [e[0] for e in explanations]
            vals   = [e[1] for e in explanations]
            colors_bar = ["#f87171" if v>0 else "#34d399" for v in vals]
            fig, ax = plt.subplots(figsize=(7,3.5))
            ax.barh(feats[::-1], vals[::-1], color=colors_bar[::-1], edgecolor="none")
            ax.axvline(0, color="#475569", lw=1.2, linestyle="--")
            ax.set_xlabel("Contribution (+ = toward Fraud, − = toward Legit)")
            ax.set_title("Feature Contribution Breakdown", color="#38bdf8", fontsize=11)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            st.pyplot(fig, use_container_width=True); plt.close()
        else:
            st.info("Explanation not available for this model configuration.")

        # ── PDF download ──────────────────────────────────────────────────────
        if PDF_AVAILABLE:
            st.markdown("---")
            pdf_buf = generate_pdf_report(active_model, metrics, amount, pred, prob)
            st.download_button("📄 Download PDF Report", pdf_buf,
                               "fraud_report.pdf", "application/pdf")
        else:
            st.info("Install `reportlab` to enable PDF download: `pip install reportlab`")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: BATCH PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📁 Batch Prediction":
    st.markdown("<div class='hero-header'><div class='hero-title'>📁 Batch Prediction</div><div class='hero-sub'>Upload CSV · Detect fraud · Download results</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='upload-hint'>Upload a CSV with columns <b>V1–V28, Amount, Time</b>.</div>", unsafe_allow_html=True)
    bf = st.file_uploader("Upload CSV", type=["csv"])

    if bf:
        bdf     = pd.read_csv(bf)
        missing = [c for c in feat_cols if c not in bdf.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X_b   = selector.transform(scaler.transform(bdf[feat_cols]))
            preds = model.predict(X_b)
            probs = (model.predict_proba(X_b)[:,1]
                     if hasattr(model,"predict_proba")
                     else preds.astype(float))
            out   = bdf.copy()
            out["Fraud_Probability"] = probs.round(4)
            out["Prediction"] = pd.Series(preds).map({0:"✅ Legit",1:"🚨 Fraud"}).values

            c1,c2,c3 = st.columns(3)
            c1.metric("Total Rows",   len(bdf))
            c2.metric("Fraud Detected", int(preds.sum()))
            c3.metric("Fraud Rate", f"{preds.mean()*100:.2f}%")

            st.dataframe(out[["Amount","Time","Fraud_Probability","Prediction"]].head(100),
                         use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.download_button("⬇️ Download CSV Results",
                                   out.to_csv(index=False).encode(),
                                   "fraud_predictions.csv","text/csv")
            with col2:
                xl_buf = io.BytesIO()
                out.to_excel(xl_buf, index=False); xl_buf.seek(0)
                st.download_button("⬇️ Download Excel Results", xl_buf,
                                   "fraud_predictions.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        if st.button("▶ Run Demo (200 sample rows)"):
            sample = df.sample(200, random_state=1).copy()
            X_s    = selector.transform(scaler.transform(sample[feat_cols]))
            preds  = model.predict(X_s)
            probs  = (model.predict_proba(X_s)[:,1] if hasattr(model,"predict_proba") else preds.astype(float))
            sample["Fraud_Probability"] = probs.round(4)
            sample["Prediction"] = pd.Series(preds).map({0:"✅ Legit",1:"🚨 Fraud"}).values
            st.dataframe(sample[["Amount","Time","Class","Fraud_Probability","Prediction"]],
                         use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Comparison":
    st.markdown("<div class='hero-header'><div class='hero-title'>📈 Model Comparison</div><div class='hero-sub'>All models · ROC · Metrics · Feature Importance</div></div>", unsafe_allow_html=True)

    # Metrics table
    st.markdown("<div class='section-title'>Performance Metrics – All Models</div>", unsafe_allow_html=True)
    rows = []
    for name,(_, m) in all_models.items():
        rows.append({"Model":name,"Accuracy":m["accuracy"],"Precision":m["precision"],
                     "Recall":m["recall"],"F1-Score":m["f1"],"ROC-AUC":m["roc_auc"]})
    comp_df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(comp_df.style.format("{:.4f}").highlight_max(axis=0, color="rgba(56,189,248,0.2)"),
                 use_container_width=True)

    # Bar chart comparison
    st.markdown("<div class='section-title'>Visual Comparison</div>", unsafe_allow_html=True)
    metric_choice = st.selectbox("Select Metric", ["ROC-AUC","F1-Score","Recall","Precision","Accuracy"])
    key_map = {"ROC-AUC":"roc_auc","F1-Score":"f1","Recall":"recall","Precision":"precision","Accuracy":"accuracy"}
    mkey    = key_map[metric_choice]
    names   = list(all_models.keys())
    vals    = [all_models[n][1][mkey] for n in names]
    palette = ["#38bdf8","#a78bfa","#f472b6","#fb923c","#34d399"]
    fig, ax = plt.subplots(figsize=(8,3.5))
    bars = ax.bar(names, vals, color=palette[:len(names)], edgecolor="none", width=.5)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+.005, f"{v:.3f}",
                ha="center", fontsize=10, color="#e2e8f0")
    ax.set_ylim(0, min(max(vals)+.15, 1.05))
    ax.set_title(f"{metric_choice} Comparison", color="#38bdf8", fontsize=12)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st.pyplot(fig, use_container_width=True); plt.close()

    # ROC Curves
    st.markdown("<div class='section-title'>ROC Curves – All Models</div>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(7,4.5))
    for (name,(_,m)), color in zip(all_models.items(), palette):
        try:
            fpr, tpr, _ = roc_curve(m["y_test"], m["y_prob"])
            ax.plot(fpr, tpr, lw=2.5, color=color, label=f"{name} (AUC={m['roc_auc']:.3f})")
            ax.fill_between(fpr, tpr, alpha=.05, color=color)
        except Exception:
            pass
    ax.plot([0,1],[0,1],"--",color="#475569",lw=1.5,label="Random")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison", color="#38bdf8", fontsize=12)
    ax.legend(framealpha=.2, fontsize=9)
    st.pyplot(fig, use_container_width=True); plt.close()

    # Confusion matrices
    st.markdown("<div class='section-title'>Confusion Matrices</div>", unsafe_allow_html=True)
    model_list = list(all_models.items())
    cmaps = ["Blues","Purples","Oranges","Greens","Reds"]
    cols_cm = st.columns(min(len(model_list),3))
    for idx, (name,(_,m)) in enumerate(model_list):
        with cols_cm[idx % 3]:
            fig, ax = plt.subplots(figsize=(4,3.2))
            sns.heatmap(m["cm"], annot=True, fmt="d", cmap=cmaps[idx%len(cmaps)],
                        xticklabels=["Pred L","Pred F"],
                        yticklabels=["Act L","Act F"],
                        ax=ax, linewidths=.5, linecolor="#1e3a5f",
                        annot_kws={"size":12,"weight":"bold"})
            ax.set_title(name, color="#38bdf8", fontsize=10)
            st.pyplot(fig, use_container_width=True); plt.close()

    # Excel download
    st.markdown("<div class='section-title'>Download Full Report</div>", unsafe_allow_html=True)
    xl = generate_excel_report(all_models)
    st.download_button("⬇️ Download Excel Report (All Models)", xl,
                       "fraudguard_full_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
