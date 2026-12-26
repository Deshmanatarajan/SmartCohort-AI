import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="SmartCohort AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- SQLITE DATABASE SETUP ---
DB_FILE = "smartcohort.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS dataset_uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT,
            total_records INTEGER,
            k_clusters INTEGER,
            outliers_found INTEGER,
            silhouette_score REAL,
            uploaded_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT,
            profile_note TEXT,
            input_summary TEXT,
            predicted_cohort TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_dataset_to_db(name, records, k, outliers, sil_score, df_to_store):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
        INSERT INTO dataset_uploads (dataset_name, total_records, k_clusters, outliers_found, silhouette_score, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (name, int(records), int(k), int(outliers), round(float(sil_score), 3), now))
    df_to_store.to_sql("latest_segmented_data", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

def delete_dataset_from_db(name):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM dataset_uploads WHERE dataset_name = ?", (name,))
    c.execute("DELETE FROM prediction_logs WHERE dataset_name = ?", (name,))
    conn.commit()
    conn.close()

def save_prediction_to_db(ds_name, note, summary, cohort):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
        INSERT INTO prediction_logs (dataset_name, profile_note, input_summary, predicted_cohort, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (ds_name, note, summary, cohort, now))
    conn.commit()
    conn.close()

init_db()

# --- DATASET HISTORY STACK ---
if "dataset_history" not in st.session_state:
    try:
        init_df = pd.read_csv("customer_shopping_behavior.csv").drop_duplicates()
        st.session_state.dataset_history = [{"name": "customer_shopping_behavior.csv", "df": init_df, "is_default": True}]
        st.session_state.history_idx = 0
    except Exception:
        st.session_state.dataset_history = []
        st.session_state.history_idx = -1

if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "show_raw" not in st.session_state:
    st.session_state.show_raw = False

def prev_dataset():
    if st.session_state.history_idx > 0:
        st.session_state.history_idx -= 1

def next_dataset():
    if st.session_state.history_idx < len(st.session_state.dataset_history) - 1:
        st.session_state.history_idx += 1

# --- REAL-TIME FULL-SCREEN MOVING AI NEURAL NETWORK CANVAS ---
particle_color = "rgba(56, 189, 248, 0.55)" if st.session_state.dark_mode else "rgba(2, 132, 199, 0.45)"
line_rgba = "56, 189, 248" if st.session_state.dark_mode else "2, 132, 199"

components.html(f"""
<script>
const parentDoc = window.parent.document;
let existingCanvas = parentDoc.getElementById('ai-network-canvas');
if (existingCanvas) {{ existingCanvas.remove(); }}

const canvas = parentDoc.createElement('canvas');
canvas.id = 'ai-network-canvas';
canvas.style.position = 'fixed';
canvas.style.top = '0';
canvas.style.left = '0';
canvas.style.width = '100vw';
canvas.style.height = '100vh';
canvas.style.pointerEvents = 'none';
canvas.style.zIndex = '1';
parentDoc.body.appendChild(canvas);

const ctx = canvas.getContext('2d');
let w = canvas.width = window.parent.innerWidth;
let h = canvas.height = window.parent.innerHeight;

window.parent.addEventListener('resize', () => {{
    w = canvas.width = window.parent.innerWidth;
    h = canvas.height = window.parent.innerHeight;
}});

const nodes = Array.from({{length: 55}}, () => ({{
    x: Math.random() * w,
    y: Math.random() * h,
    vx: (Math.random() - 0.5) * 0.9,
    vy: (Math.random() - 0.5) * 0.9,
    r: Math.random() * 2.5 + 1.5
}}));

function animate() {{
    ctx.clearRect(0, 0, w, h);
    for (let i = 0; i < nodes.length; i++) {{
        let n = nodes[i];
        n.x += n.vx;
        n.y += n.vy;
        if (n.x < 0 || n.x > w) n.vx *= -1;
        if (n.y < 0 || n.y > h) n.vy *= -1;

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = '{particle_color}';
        ctx.fill();

        for (let j = i + 1; j < nodes.length; j++) {{
            let n2 = nodes[j];
            let dist = Math.hypot(n.x - n2.x, n.y - n2.y);
            if (dist < 140) {{
                ctx.beginPath();
                ctx.moveTo(n.x, n.y);
                ctx.lineTo(n2.x, n2.y);
                ctx.strokeStyle = `rgba({line_rgba}, ${{0.22 * (1 - dist / 140)}})`;
                ctx.lineWidth = 1;
                ctx.stroke();
            }}
        }}
    }}
    requestAnimationFrame(animate);
}}
animate();
</script>
""", height=0, width=0)

# --- TOP BAR: TITLE + LIGHT/DARK MODE TOGGLE ---
top_col1, top_col2 = st.columns([4, 1])
with top_col1:
    st.title("🧠 SmartCohort AI")
with top_col2:
    st.write("")
    mode_label = "☀️ Light Mode" if st.session_state.dark_mode else "🌙 Dark Mode"
    if st.button(mode_label, use_container_width=True):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

# --- THEME STYLING ---
if st.session_state.dark_mode:
    grad_bg = "linear-gradient(135deg, #070b14 0%, #0f172a 50%, #1e1b4b 100%)"
    sidebar_bg = "linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%)"
    card_bg = "rgba(30, 41, 59, 0.78)"
    text_color = "#f8fafc"
    sub_text = "#cbd5e1"
    accent = "#38bdf8"
    plotly_tpl = "plotly_dark"
    chart_bg = "rgba(15, 23, 42, 0.72)"
else:
    grad_bg = "linear-gradient(135deg, #f0f9ff 0%, #e0e7ff 50%, #f5f3ff 100%)"
    sidebar_bg = "linear-gradient(180deg, #dbeafe 0%, #e0e7ff 55%, #ede9fe 100%)"
    card_bg = "rgba(255, 255, 255, 0.85)"
    text_color = "#0f172a"
    sub_text = "#334155"
    accent = "#0284c7"
    plotly_tpl = "plotly_white"
    chart_bg = "rgba(255, 255, 255, 0.84)"

st.markdown(f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background: {grad_bg};
        color: {text_color};
        font-family: 'Segoe UI', sans-serif;
    }}
    [data-testid="stHeader"] {{ background: transparent !important; }}
    section[data-testid="stSidebar"] {{
        background: {sidebar_bg} !important;
        border-right: 1px solid rgba(2, 132, 199, 0.25);
    }}
    section[data-testid="stSidebar"] > div {{ background: transparent !important; }}
    div[data-testid="stMetric"] {{
        background: {card_bg};
        backdrop-filter: blur(12px);
        border: 1px solid rgba(14, 165, 233, 0.35);
        padding: 16px;
        border-radius: 16px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.06);
        position: relative;
        z-index: 2;
    }}
    div[data-testid="stMetricLabel"] {{ color: {sub_text} !important; font-weight: 600; }}
    div[data-testid="stMetricValue"] {{ color: {accent} !important; font-weight: 700; }}
    .user-result-card {{
        background: {card_bg};
        backdrop-filter: blur(14px);
        border: 2px solid {accent};
        border-radius: 18px;
        padding: 24px;
        margin-top: 10px;
        box-shadow: 0 12px 28px rgba(2, 132, 199, 0.16);
        color: {text_color};
    }}
    h1 {{
        background: linear-gradient(90deg, #0284c7, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }}
    h2, h3, p, label {{ color: {text_color} !important; }}
    .stTabs [data-baseweb="tab-list"] {{
        background: {card_bg};
        backdrop-filter: blur(10px);
        padding: 6px 12px;
        border-radius: 12px;
        border: 1px solid rgba(2, 132, 199, 0.25);
    }}
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR: TOP ARROWS, UPLOAD, AUTO-DELETE ON 'X' ---
with st.sidebar:
    arr1, arr2, arr3 = st.columns([1, 2, 1])
    with arr1:
        st.button(
            "⬅️",
            key="ds_prev_arrow",
            help="Previous Dataset Analysis",
            on_click=prev_dataset,
            disabled=(st.session_state.history_idx <= 0),
            use_container_width=True
        )
    with arr2:
        total_ds = len(st.session_state.dataset_history)
        curr_num = st.session_state.history_idx + 1 if total_ds > 0 else 0
        st.markdown(f"<div style='text-align:center; padding-top:6px; font-weight:700; font-size:13px;'>Dataset {curr_num} / {total_ds}</div>", unsafe_allow_html=True)
    with arr3:
        st.button(
            "➡️",
            key="ds_next_arrow",
            help="Next Dataset Analysis",
            on_click=next_dataset,
            disabled=(st.session_state.history_idx >= len(st.session_state.dataset_history) - 1),
            use_container_width=True
        )

    st.divider()
    st.subheader("📂 Dataset Upload & Database")
    uploaded_file = st.file_uploader("Choose a CSV File", type=["csv"])
    
    if uploaded_file is None and st.session_state.last_uploaded_name is not None:
        removed_name = st.session_state.last_uploaded_name
        st.session_state.dataset_history = [
            item for item in st.session_state.dataset_history if item["name"] != removed_name
        ]
        delete_dataset_from_db(removed_name)
        st.session_state.last_uploaded_name = None
        st.session_state.history_idx = len(st.session_state.dataset_history) - 1
        st.toast(f"🗑️ Removed '{removed_name}' & deleted its analysis!", icon="🧹")
        st.rerun()

    st.subheader("⚙️ AI Model Controls")
    k_clusters = st.slider("K-Means Clusters (K)", 2, 8, 4)
    db_eps = st.slider("DBSCAN Epsilon (eps)", 0.2, 3.0, 1.2, 0.1)
    db_min_samples = st.slider("DBSCAN Min Samples", 3, 20, 6)
    
    analyze_clicked = st.button("🚀 Analyze, Predict & Save", type="primary", use_container_width=True)

    if analyze_clicked:
        if uploaded_file is not None:
            uploaded_file.seek(0)
            new_df = pd.read_csv(uploaded_file).drop_duplicates()
            st.session_state.dataset_history = [
                item for item in st.session_state.dataset_history if item["name"] != uploaded_file.name
            ]
            st.session_state.dataset_history.append({"name": uploaded_file.name, "df": new_df, "is_default": False})
            st.session_state.history_idx = len(st.session_state.dataset_history) - 1
            st.session_state.last_uploaded_name = uploaded_file.name
            st.session_state.save_trigger = True
            st.rerun()
        elif st.session_state.history_idx >= 0:
            st.session_state.save_trigger = True
        else:
            st.warning("Please select a CSV file first.")

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        if st.button("📋 Raw Data", use_container_width=True):
            st.session_state.show_raw = not st.session_state.show_raw
    with b_col2:
        if st.button("🔄 Reset", use_container_width=True):
            try:
                init_df = pd.read_csv("customer_shopping_behavior.csv").drop_duplicates()
                st.session_state.dataset_history = [{"name": "customer_shopping_behavior.csv", "df": init_df, "is_default": True}]
                st.session_state.history_idx = 0
                st.session_state.last_uploaded_name = None
                st.rerun()
            except Exception:
                st.warning("Default CSV not found.")

if st.session_state.history_idx < 0 or len(st.session_state.dataset_history) == 0:
    st.info("👈 Upload a CSV file in the sidebar and click **Analyze, Predict & Save**.")
    st.stop()

active_entry = st.session_state.dataset_history[st.session_state.history_idx]
raw_df = active_entry["df"].copy()
active_ds_name = active_entry["name"]

if st.session_state.show_raw:
    with st.expander(f"📋 Raw Preview — {active_ds_name}", expanded=True):
        st.dataframe(raw_df.head(50), use_container_width=True)

# --- PREPARE FEATURES ---
is_retail_schema = all(col in raw_df.columns for col in ['Customer ID', 'Age', 'Purchase Amount (₹)', 'Frequency of Purchases'])

if is_retail_schema:
    available_features = ['Age', 'Total Spend (₹)', 'Avg Discount (%)', 'Avg Rating', 'Previous Purchases', 'Annual Frequency']
else:
    numeric_cols = [c for c in raw_df.select_dtypes(include=[np.number]).columns if 'id' not in c.lower()]
    if len(numeric_cols) < 2:
        st.error(f"'{active_ds_name}' must have at least 2 numeric columns.")
        st.stop()
    available_features = numeric_cols

selected_features = st.sidebar.multiselect(
    "Active Features:",
    options=available_features,
    default=available_features[:min(6, len(available_features))],
    key=f"feat_select_{st.session_state.history_idx}_{active_ds_name}"
)

if len(selected_features) < 2:
    st.warning("Select at least 2 numeric features in the sidebar.")
    st.stop()

# --- CACHED ML PIPELINE ---
@st.cache_data(show_spinner=False)
def run_ml_pipeline(df_input, is_retail, sel_feats_tuple, k_val, eps_val, min_samp_val):
    sel_feats = list(sel_feats_tuple)
    df_copy = df_input.copy()
    if is_retail:
        df_copy['Online Store'] = df_copy['Online Store'].fillna('Offline Store')
        freq_map = {
            'Weekly': 52, 'Bi-Weekly': 26, 'Fortnightly': 26,
            'Monthly': 12, 'Quarterly': 4, 'Every 3 Months': 4, 'Annually': 1
        }
        df_copy['Freq_Numeric'] = df_copy['Frequency of Purchases'].map(freq_map).fillna(6)
        
        w_df = df_copy.groupby('Customer ID').agg({
            'Age': 'first',
            'Gender': 'first',
            'Location': 'first',
            'Purchase Amount (₹)': 'sum',
            'Discount (%)': 'mean',
            'Review Rating': 'mean',
            'Previous Purchases': 'max',
            'Freq_Numeric': 'mean',
            'Payment Method': lambda x: x.mode()[0] if not x.mode().empty else 'UPI',
            'Online/Offline': lambda x: x.mode()[0] if not x.mode().empty else 'Online',
            'Online Store': lambda x: x.mode()[0] if not x.mode().empty else 'Flipkart'
        }).reset_index()
        
        w_df.rename(columns={
            'Purchase Amount (₹)': 'Total Spend (₹)',
            'Discount (%)': 'Avg Discount (%)',
            'Review Rating': 'Avg Rating',
            'Freq_Numeric': 'Annual Frequency'
        }, inplace=True)
    else:
        w_df = df_copy.copy()

    w_df.dropna(subset=sel_feats, inplace=True)
    sc = StandardScaler()
    X_sc = sc.fit_transform(w_df[sel_feats])

    # K-Means
    km = KMeans(n_clusters=k_val, random_state=42, n_init=10)
    w_df['KMeans_Cluster'] = km.fit_predict(X_sc)
    km_sil = silhouette_score(X_sc, w_df['KMeans_Cluster'])

    rank_col = 'Total Spend (₹)' if 'Total Spend (₹)' in sel_feats else sel_feats[0]
    cluster_order = w_df.groupby('KMeans_Cluster')[rank_col].mean().sort_values(ascending=False).index
    persona_names = ["🏆 Tier 1 (Top)", "💎 Tier 2 (High-Mid)", "🏷️ Tier 3 (Moderate)", "⚠️ Tier 4 (Low/At-Risk)", "🌱 Tier 5", "🛒 Tier 6", "🔥 Tier 7", "💤 Tier 8"]
    p_map = {cid: persona_names[i] for i, cid in enumerate(cluster_order)}
    w_df['Cohort_Segment'] = w_df['KMeans_Cluster'].map(p_map)

    # DBSCAN
    db = DBSCAN(eps=eps_val, min_samples=min_samp_val)
    w_df['DBSCAN_Cluster'] = db.fit_predict(X_sc)
    out_cnt = len(w_df[w_df['DBSCAN_Cluster'] == -1])
    valid_db = w_df[w_df['DBSCAN_Cluster'] != -1]
    db_sil = silhouette_score(X_sc[w_df['DBSCAN_Cluster'] != -1], valid_db['DBSCAN_Cluster']) if valid_db['DBSCAN_Cluster'].nunique() > 1 else 0.0

    # PCA
    n_c = 3 if len(sel_feats) >= 3 else 2
    pca_model = PCA(n_components=n_c)
    p_data = pca_model.fit_transform(X_sc)
    w_df['PCA1'], w_df['PCA2'] = p_data[:, 0], p_data[:, 1]
    if n_c == 3:
        w_df['PCA3'] = p_data[:, 2]

    return w_df, sc, km, p_map, km_sil, db_sil, out_cnt, valid_db['DBSCAN_Cluster'].nunique(), n_c, X_sc

work_df, scaler, kmeans, persona_map, kmeans_sil, dbscan_sil, outliers_count, db_groups_count, n_comp, X_scaled = run_ml_pipeline(
    raw_df, is_retail_schema, tuple(selected_features), k_clusters, db_eps, db_min_samples
)

if st.session_state.get("save_trigger", False):
    save_dataset_to_db(active_ds_name, len(work_df), k_clusters, outliers_count, kmeans_sil, work_df)
    st.toast(f"✅ '{active_ds_name}' saved to SQLite Database!", icon="🗄️")
    st.session_state.save_trigger = False

# --- TOP KPIS ---
st.caption(f"Active Dataset: **{active_ds_name}** | Database: **SQLite (`smartcohort.db`)**")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Records", f"{len(work_df):,}")
k2.metric("Active Cohorts (K)", f"{k_clusters}")
if 'Total Spend (₹)' in work_df.columns:
    k3.metric("Avg Customer Spend", f"₹{work_df['Total Spend (₹)'].mean():,.0f}")
else:
    k3.metric(f"Avg {selected_features[0]}", f"{work_df[selected_features[0]].mean():,.1f}")
k4.metric("DBSCAN Outliers", f"{outliers_count}")

st.write("")

# --- 6 TABS ---
tab_dash, tab_pred, tab_km, tab_db, tab_sum, tab_sql = st.tabs([
    "📊 Analytics Dashboard",
    "🔮 Live Cohort Predictor",
    "🎯 K-Means & PCA Map",
    "🔍 DBSCAN Outliers",
    "📥 Summary & Export",
    "🗄️ Database Records"
])

# === TAB 1: REDESIGNED ANALYTICS DASHBOARD (SUITABLE DIVERSE CHARTS) ===
with tab_dash:
    st.subheader(f"📊 Behavioral Analytics Dashboard — {active_ds_name}")
    if is_retail_schema:
        d1, d2 = st.columns(2)
        with d1:
            # 1. Donut Chart for E-Commerce Store Market Share
            store_counts = raw_df[raw_df['Online/Offline'] == 'Online']['Online Store'].value_counts().reset_index()
            fig_store = px.pie(
                store_counts, names='Online Store', values='count',
                hole=0.48,
                color_discrete_sequence=["#0284c7", "#6366f1", "#10b981", "#f59e0b", "#ec4899"],
                title="Online Store Market Share (%)", template=plotly_tpl
            )
            fig_store.update_traces(textposition='inside', textinfo='percent+label')
            fig_store.update_layout(paper_bgcolor=chart_bg, showlegend=False)
            st.plotly_chart(fig_store, use_container_width=True)
            
        with d2:
            # 2. Horizontal Bar Chart with Direct Data Labels for Payment Methods
            pay_counts = raw_df['Payment Method'].value_counts().reset_index().sort_values(by='count', ascending=True)
            fig_pay = px.bar(
                pay_counts, x='count', y='Payment Method', orientation='h',
                text='count', color='Payment Method',
                color_discrete_sequence=["#06b6d4", "#f43f5e", "#8b5cf6", "#f59e0b", "#10b981", "#3b82f6"],
                title="Payment Method Transaction Volume", template=plotly_tpl
            )
            fig_pay.update_traces(textposition='outside')
            fig_pay.update_layout(paper_bgcolor=chart_bg, showlegend=False, xaxis_title="Transactions", yaxis_title="")
            st.plotly_chart(fig_pay, use_container_width=True)
            
        d3, d4 = st.columns(2)
        with d3:
            # 3. Violin Distribution Plot for Gender Spend Spread Across Cohorts
            fig_gender = px.violin(
                work_df, x='Cohort_Segment', y='Total Spend (₹)', color='Gender',
                box=True, points=False,
                color_discrete_sequence=["#ec4899", "#0ea5e9", "#8b5cf6"],
                title="Spending Distribution by Gender & Cohort (₹)", template=plotly_tpl
            )
            fig_gender.update_layout(paper_bgcolor=chart_bg)
            st.plotly_chart(fig_gender, use_container_width=True)
            
        with d4:
            # 4. Multi-Line Trend Chart: Average Spend Across Age Groups by Category
            age_df = raw_df.copy()
            age_df['Age_Group'] = pd.cut(age_df['Age'], bins=[17, 25, 35, 45, 55, 80], labels=['18-25', '26-35', '36-45', '46-55', '56+'])
            age_cat = age_df.groupby(['Age_Group', 'Category'], observed=False)['Purchase Amount (₹)'].mean().reset_index()
            fig_line = px.line(
                age_cat, x='Age_Group', y='Purchase Amount (₹)', color='Category',
                markers=True,
                color_discrete_sequence=px.colors.qualitative.Vivid,
                title="Avg Order Value Trend by Age Bracket & Category (₹)", template=plotly_tpl
            )
            fig_line.update_layout(paper_bgcolor=chart_bg)
            st.plotly_chart(fig_line, use_container_width=True)
    else:
        # Dynamic Diverse Suite for Any Uploaded CSV (HR, Finance, Sales, etc.)
        d1, d2 = st.columns(2)
        with d1:
            fig_donut = px.pie(
                work_df, names='Cohort_Segment', hole=0.48,
                color_discrete_sequence=px.colors.qualitative.Vivid,
                title="Predicted Cohort Share (%)", template=plotly_tpl
            )
            fig_donut.update_traces(textposition='inside', textinfo='percent+label')
            fig_donut.update_layout(paper_bgcolor=chart_bg, showlegend=False)
            st.plotly_chart(fig_donut, use_container_width=True)
            
        with d2:
            fig_violin = px.violin(
                work_df, x='Cohort_Segment', y=selected_features[0], color='Cohort_Segment',
                box=True, color_discrete_sequence=px.colors.qualitative.Bold,
                title=f"{selected_features[0]} Distribution Across Cohorts", template=plotly_tpl
            )
            fig_violin.update_layout(paper_bgcolor=chart_bg, showlegend=False)
            st.plotly_chart(fig_violin, use_container_width=True)

        d3, d4 = st.columns(2)
        with d3:
            fig_scatter = px.scatter(
                work_df, x=selected_features[0], y=selected_features[1], color='Cohort_Segment',
                color_discrete_sequence=px.colors.qualitative.Bold,
                title=f"Correlation: {selected_features[0]} vs {selected_features[1]}", template=plotly_tpl
            )
            fig_scatter.update_layout(paper_bgcolor=chart_bg)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with d4:
            cat_cols = [c for c in raw_df.select_dtypes(include=['object']).columns if 1 < raw_df[c].nunique() <= 15]
            if cat_cols:
                cat_counts = raw_df[cat_cols[0]].value_counts().reset_index()
                fig_cat = px.bar(
                    cat_counts, x='count', y=cat_cols[0], orientation='h', text='count',
                    color=cat_cols[0], color_discrete_sequence=px.colors.qualitative.Pastel,
                    title=f"Record Count by {cat_cols[0]}", template=plotly_tpl
                )
                fig_cat.update_traces(textposition='outside')
                fig_cat.update_layout(paper_bgcolor=chart_bg, showlegend=False)
                st.plotly_chart(fig_cat, use_container_width=True)
            else:
                fig_area_feat = px.area(
                    work_df.sort_values(by=selected_features[0]).reset_index(),
                    y=selected_features[1], color='Cohort_Segment',
                    title=f"{selected_features[1]} Progression Curve", template=plotly_tpl
                )
                fig_area_feat.update_layout(paper_bgcolor=chart_bg)
                st.plotly_chart(fig_area_feat, use_container_width=True)

# === TAB 2: LIVE COHORT PREDICTOR ===
with tab_pred:
    st.subheader("🔮 Single Record Cohort Predictor")
    c_in, c_out = st.columns([1.2, 1])
    
    with c_in:
        record_label = st.text_input("Profile Name / Note", placeholder="e.g., Karthik - Chennai")
        user_vals = []
        cols = st.columns(2)
        for i, feat in enumerate(selected_features):
            min_v, max_v, mean_v = float(work_df[feat].min()), float(work_df[feat].max()), float(work_df[feat].mean())
            val = cols[i % 2].number_input(feat, min_value=min_v, max_value=max_v * 2 if max_v > 0 else 100.0, value=round(mean_v, 1))
            user_vals.append(val)
        
        btn_c1, btn_c2 = st.columns(2)
        pred_btn = btn_c1.button("Predict & Save 🚀", type="primary", use_container_width=True)
        if btn_c2.button("🧹 Clear Form", use_container_width=True):
            st.rerun()

    with c_out:
        if pred_btn:
            scaled_in = scaler.transform([user_vals])
            pred_c = kmeans.predict(scaled_in)[0]
            pred_seg = persona_map[pred_c]
            display_name = record_label.strip() if record_label.strip() else "Entered Profile"
            details_plain = " | ".join([f"{f}: {v:.1f}" for f, v in zip(selected_features[:3], user_vals[:3])])
            details_html = " | ".join([f"<b>{f}:</b> {v:.1f}" for f, v in zip(selected_features[:3], user_vals[:3])])
            
            save_prediction_to_db(active_ds_name, display_name, details_plain, pred_seg)
            
            st.markdown(f"""
                <div class="user-result-card">
                    <h3 style="margin-top:0;">{display_name}</h3>
                    <p style="font-size:14px;">{details_html}</p>
                    <hr style="border-color:{accent};">
                    <p style="margin-bottom:2px; font-weight:600;">Predicted Cohort (Saved to DB):</p>
                    <h2 style="margin:0; color:{accent} !important;">{pred_seg}</h2>
                </div>
            """, unsafe_allow_html=True)

# === TAB 3: K-MEANS & PCA MAP ===
with tab_km:
    st.subheader("🎯 K-Means Clustering & PCA Visualization")
    view_opts = ["3D Interactive PCA", "2D PCA Plot", "Elbow Method Curve"] if n_comp == 3 else ["2D PCA Plot", "Elbow Method Curve"]
    view = st.radio("Visualization Mode:", view_opts, horizontal=True)
    
    if view == "3D Interactive PCA":
        fig = px.scatter_3d(work_df, x='PCA1', y='PCA2', z='PCA3', color='Cohort_Segment', template=plotly_tpl, height=550)
        fig.update_layout(paper_bgcolor=chart_bg)
        st.plotly_chart(fig, use_container_width=True)
    elif view == "2D PCA Plot":
        fig = px.scatter(work_df, x='PCA1', y='PCA2', color='Cohort_Segment', template=plotly_tpl, height=500)
        fig.update_layout(paper_bgcolor=chart_bg)
        st.plotly_chart(fig, use_container_width=True)
    else:
        inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_ for k in range(1, 10)]
        fig_e = go.Figure(data=go.Scatter(x=list(range(1, 10)), y=inertias, mode='lines+markers', line=dict(color=accent)))
        fig_e.update_layout(title="Elbow Method for Optimal K", xaxis_title="Clusters (K)", yaxis_title="Inertia", template=plotly_tpl, paper_bgcolor=chart_bg)
        st.plotly_chart(fig_e, use_container_width=True)

# === TAB 4: DBSCAN OUTLIERS ===
with tab_db:
    st.subheader("🔍 DBSCAN Density Clustering & Outlier Detection")
    work_df['DBSCAN_Status'] = work_df['DBSCAN_Cluster'].apply(lambda x: 'Outlier (-1)' if x == -1 else f'Dense Group {x}')
    fig_db = px.scatter(work_df, x='PCA1', y='PCA2', color='DBSCAN_Status', template=plotly_tpl, height=480)
    fig_db.update_layout(paper_bgcolor=chart_bg)
    st.plotly_chart(fig_db, use_container_width=True)
    st.dataframe(work_df[work_df['DBSCAN_Cluster'] == -1][selected_features + ['DBSCAN_Status']], use_container_width=True)

# === TAB 5: SUMMARY & EXPORT ===
with tab_sum:
    st.subheader("📥 Cohort Profiling & Export")
    summary = work_df.groupby('Cohort_Segment')[selected_features].mean().round(1).reset_index()
    st.dataframe(summary, use_container_width=True)
    
    c_b1, c_b2 = st.columns(2)
    with c_b1:
        st.table(pd.DataFrame({
            "Metric": ["Clusters Found", "Outliers Isolated", "Silhouette Score"],
            "K-Means": [str(k_clusters), "0", f"{kmeans_sil:.3f}"],
            "DBSCAN": [str(db_groups_count), str(outliers_count), f"{dbscan_sil:.3f}"]
        }))
    with c_b2:
        st.download_button("📥 Download Segmented CSV", work_df.to_csv(index=False).encode('utf-8'), "SmartCohort_Output.csv", "text/csv", use_container_width=True)

# === TAB 6: SQLITE DATABASE RECORDS ===
with tab_sql:
    st.subheader("🗄️ Database Visual Analytics & Stored Records (`smartcohort.db`)")
    conn = sqlite3.connect(DB_FILE)
    uploads_history = pd.read_sql_query("SELECT * FROM dataset_uploads ORDER BY id ASC", conn)
    preds_history = pd.read_sql_query("SELECT * FROM prediction_logs ORDER BY id DESC", conn)
    conn.close()

    db_c1, db_c2 = st.columns(2)
    with db_c1:
        norm_df = work_df.groupby('Cohort_Segment')[selected_features].mean()
        norm_df = (norm_df - norm_df.min()) / (norm_df.max() - norm_df.min() + 1e-9)
        fig_radar = go.Figure()
        for seg_name, row in norm_df.iterrows():
            fig_radar.add_trace(go.Scatterpolar(
                r=row.values.tolist() + [row.values[0]],
                theta=selected_features + [selected_features[0]],
                fill='toself',
                name=seg_name
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Cohort Multi-Feature Radar Comparison",
            template=plotly_tpl,
            paper_bgcolor=chart_bg
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with db_c2:
        sun_df = work_df.copy()
        sun_df['Dataset'] = active_ds_name
        sun_df['Density_Type'] = sun_df['DBSCAN_Cluster'].apply(lambda x: 'Outlier' if x == -1 else 'Core Dense')
        fig_sun = px.sunburst(
            sun_df,
            path=['Dataset', 'Cohort_Segment', 'Density_Type'],
            title="Database Cohort & Density Sunburst Hierarchy",
            template=plotly_tpl
        )
        fig_sun.update_layout(paper_bgcolor=chart_bg)
        st.plotly_chart(fig_sun, use_container_width=True)

    if len(uploads_history) > 0:
        fig_area = px.area(
            uploads_history,
            x='uploaded_at',
            y='silhouette_score',
            color='dataset_name',
            markers=True,
            title="Database Log: Model Silhouette Score Trend Across Uploads",
            template=plotly_tpl
        )
        fig_area.update_layout(paper_bgcolor=chart_bg)
        st.plotly_chart(fig_area, use_container_width=True)

    st.markdown("**1. Analyzed Datasets History (`dataset_uploads`)**")
    st.dataframe(uploads_history.sort_values(by='id', ascending=False), use_container_width=True)
    
    st.markdown("**2. Individual Predictions Saved in Database (`prediction_logs`)**")
    st.dataframe(preds_history, use_container_width=True)

    if st.button("🗑️ Clear All Database Records", type="secondary"):
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("DELETE FROM dataset_uploads")
        c.execute("DELETE FROM prediction_logs")
        c.execute("DELETE FROM sqlite_sequence")
        conn.commit()
        conn.close()
        st.success("All database records deleted!")
        st.rerun()
