import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Facebook Live Sellers · ML Classifier",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Metric cards */
[data-testid="metric-container"] {
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 10px;
    padding: 16px 20px;
}

/* Code / mono text */
code, .mono {
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
}

/* Section divider */
.section-title {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.5;
    margin-bottom: 0.5rem;
}

/* Accuracy badge */
.acc-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
    font-weight: 500;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    model_choice = st.selectbox(
        "Model",
        ["Logistic Regression", "Decision Tree", "Compare Both"],
        index=2,
    )

    test_size = st.slider("Test Size", min_value=0.1, max_value=0.4, value=0.3, step=0.1)
    random_state = st.number_input("Random State", value=0, step=1)

    st.markdown("---")
    st.markdown("### 📁 Dataset")
    uploaded_file = st.file_uploader("Upload `Facebook live sellers.csv`", type=["csv"])

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;opacity:0.5;'>Facebook Live Sellers · ML Demo</div>",
        unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 📊 Facebook Live Sellers")
st.markdown("##### Status-type classification using engagement metrics")
st.markdown("---")


# ── Load data ─────────────────────────────────────────────────────────────────
FEATURES = [
    "num_reactions", "num_comments", "num_shares",
    "num_likes", "num_loves", "num_wows",
    "num_hahas", "num_sads", "num_angrys",
]
TARGET = "status_type"

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file:
    data = load_data(uploaded_file)
else:
    st.info("👈 Upload the CSV from the sidebar to get started, or explore with the sample preview below.")

    # Show sample schema so the user knows what to upload
    sample = pd.DataFrame({
        "status_id": [1, 2, 3],
        "status_type": ["video", "photo", "video"],
        "status_published": ["4/22/2018 6:00", "4/21/2018 22:45", "4/21/2018 6:17"],
        "num_reactions": [529, 150, 227],
        "num_comments": [512, 0, 236],
        "num_shares": [262, 0, 57],
        "num_likes": [432, 150, 204],
        "num_loves": [92, 0, 21],
        "num_wows": [3, 0, 1],
        "num_hahas": [0, 0, 1],
        "num_sads": [0, 0, 0],
        "num_angrys": [0, 0, 0],
    })
    st.markdown("<div class='section-title'>Expected dataset format</div>", unsafe_allow_html=True)
    st.dataframe(sample, use_container_width=True)
    st.stop()


# ── Dataset overview ──────────────────────────────────────────────────────────
with st.expander("📋 Dataset Preview", expanded=False):
    st.dataframe(data.head(10), use_container_width=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", f"{len(data):,}")
col2.metric("Features Used", len(FEATURES))
col3.metric("Target Classes", data[TARGET].nunique())
col4.metric("Train / Test Split", f"{int((1-test_size)*100)} / {int(test_size*100)}")

st.markdown("---")


# ── Prepare data ──────────────────────────────────────────────────────────────
available_features = [f for f in FEATURES if f in data.columns]
missing = [f for f in FEATURES if f not in data.columns]
if missing:
    st.warning(f"Missing columns (will be ignored): `{'`, `'.join(missing)}`")

X = data[available_features].fillna(0)
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state)
)


# ── Train & evaluate ──────────────────────────────────────────────────────────
def train_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    return acc, report, cm, model.classes_, y_pred


results = {}

if model_choice in ["Logistic Regression", "Compare Both"]:
    lr = LogisticRegression(max_iter=1000, random_state=int(random_state))
    results["Logistic Regression"] = train_model(lr, X_train, y_train, X_test, y_test)

if model_choice in ["Decision Tree", "Compare Both"]:
    dt = DecisionTreeClassifier(random_state=int(random_state))
    results["Decision Tree"] = train_model(dt, X_train, y_train, X_test, y_test)


# ── Results display ───────────────────────────────────────────────────────────
if model_choice == "Compare Both":
    st.markdown("### 🔍 Model Comparison")
    c1, c2 = st.columns(2)
    containers = {"Logistic Regression": c1, "Decision Tree": c2}
else:
    containers = {model_choice: st}

for name, (acc, report, cm, classes, y_pred) in results.items():
    with containers[name]:
        if model_choice == "Compare Both":
            st.markdown(f"#### {name}")

        # Accuracy
        st.metric("Accuracy", f"{acc:.4f}", delta=f"{(acc-0.5)*100:.1f}% above baseline")

        # Confusion matrix
        st.markdown("<div class='section-title'>Confusion Matrix</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 3))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes,
            ax=ax, linewidths=0.5,
        )
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        # Per-class metrics
        st.markdown("<div class='section-title'>Per-class Metrics</div>", unsafe_allow_html=True)
        rows = []
        for cls in classes:
            if cls in report:
                r = report[cls]
                rows.append({
                    "Class": cls,
                    "Precision": f"{r['precision']:.3f}",
                    "Recall": f"{r['recall']:.3f}",
                    "F1-Score": f"{r['f1-score']:.3f}",
                    "Support": int(r["support"]),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ── Accuracy vs test-size chart ───────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📈 Accuracy vs. Test Size")
st.caption("How accuracy changes across different train/test splits (from the notebook)")

notebook_data = {
    "Test Size": [0.1, 0.2, 0.3, 0.4],
    "Logistic Regression": [0.7687, 0.7432, 0.7366, 0.7453],
    "Decision Tree": [0.7758, 0.7723, 0.7758, 0.7695],
}
df_chart = pd.DataFrame(notebook_data).set_index("Test Size")

fig2, ax2 = plt.subplots(figsize=(7, 3))
fig2.patch.set_alpha(0)
ax2.set_facecolor("none")

colors = ["#4C9BE8", "#F4845F"]
for i, col in enumerate(df_chart.columns):
    ax2.plot(df_chart.index, df_chart[col], marker="o", linewidth=2,
             label=col, color=colors[i])
    for x, y_val in zip(df_chart.index, df_chart[col]):
        ax2.annotate(f"{y_val:.4f}", (x, y_val),
                     textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=7.5)

ax2.set_xlabel("Test Size", fontsize=9)
ax2.set_ylabel("Accuracy", fontsize=9)
ax2.set_ylim(0.70, 0.80)
ax2.set_xticks([0.1, 0.2, 0.3, 0.4])
ax2.legend(fontsize=9)
ax2.tick_params(labelsize=8)
ax2.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
st.pyplot(fig2, use_container_width=True)
plt.close()

st.markdown(
    "> **Conclusion:** Decision Tree consistently outperforms Logistic Regression across all test sizes on this dataset.",
    unsafe_allow_html=False,
)


# ── Predict on custom input ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🎯 Try a Custom Prediction")
st.caption("Enter engagement values to predict the post's status type")

with st.form("predict_form"):
    cols = st.columns(3)
    inputs = {}
    labels = {
        "num_reactions": "Reactions", "num_comments": "Comments", "num_shares": "Shares",
        "num_likes": "Likes", "num_loves": "Loves", "num_wows": "Wows",
        "num_hahas": "Hahas", "num_sads": "Sads", "num_angrys": "Angrys",
    }
    for i, feat in enumerate(available_features):
        with cols[i % 3]:
            inputs[feat] = st.number_input(labels.get(feat, feat), min_value=0, value=0, step=1)

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([inputs])
    pred_cols = st.columns(len(results))
    for i, (name, (acc, report, cm, classes, _)) in enumerate(results.items()):
        model_obj = (
            LogisticRegression(max_iter=1000, random_state=int(random_state))
            if name == "Logistic Regression"
            else DecisionTreeClassifier(random_state=int(random_state))
        )
        model_obj.fit(X_train, y_train)
        pred = model_obj.predict(input_df[available_features])[0]
        with pred_cols[i]:
            st.success(f"**{name}** → `{pred}`")
