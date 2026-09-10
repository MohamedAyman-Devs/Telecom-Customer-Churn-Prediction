from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "cleaned_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "logistic_regression_model.pkl"

BRAND_BLUE = "#2563EB"
BRAND_PURPLE = "#0F766E"
BRAND_CYAN = "#14B8A6"
SUCCESS = "#16A34A"
DANGER = "#F97316"
AMBER = "#EAB308"
INK = "#0B1220"
MUTED = "#667085"


st.set_page_config(
    page_title="ChurnIQ | Telecom Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 4%, rgba(37, 99, 235, 0.10), transparent 24%),
            radial-gradient(circle at 92% 8%, rgba(20, 184, 166, 0.11), transparent 28%),
            linear-gradient(180deg, #F4F8FB 0%, #FFFFFF 48%, #F7FAFC 100%);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07111F 0%, #0B1F33 58%, #0F2A43 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255,255,255,0.05);
        padding: 0.58rem 0.75rem;
        border-radius: 0.75rem;
        margin-bottom: 0.35rem;
        transition: all 0.2s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(20, 184, 166, 0.18);
        transform: translateX(2px);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.25rem;
        padding-bottom: 3rem;
    }

    .hero {
        position: relative;
        overflow: hidden;
        border-radius: 24px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.2rem;
        color: white;
        background: linear-gradient(120deg, #0B1220 0%, #0F3D5E 46%, #0F766E 100%);
        box-shadow: 0 18px 55px rgba(15, 118, 110, 0.20);
    }

    .hero::after {
        content: "";
        position: absolute;
        width: 280px;
        height: 280px;
        border-radius: 50%;
        right: -90px;
        top: -130px;
        background: rgba(255,255,255,0.10);
    }

    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.7rem;
        border-radius: 999px;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.20);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }

    .hero h1 {
        font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.05;
        margin: 0 0 0.65rem 0;
        letter-spacing: -0.04em;
    }

    .hero p {
        margin: 0;
        max-width: 760px;
        color: rgba(255,255,255,0.88);
        font-size: 1rem;
    }

    .metric-card {
        background: rgba(255,255,255,0.92);
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 1.05rem 1.1rem;
        min-height: 118px;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.07);
    }

    .metric-icon {
        width: 36px;
        height: 36px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 11px;
        margin-bottom: 0.55rem;
        background: linear-gradient(135deg, rgba(37,99,235,0.12), rgba(20,184,166,0.14));
        font-size: 1.05rem;
    }

    .metric-label {
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.055em;
    }

    .metric-value {
        color: #0F172A;
        font-size: 1.72rem;
        font-weight: 800;
        line-height: 1.1;
        margin-top: 0.16rem;
    }

    .section-title {
        font-size: 1.18rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0.4rem 0 0.1rem 0;
    }

    .section-subtitle {
        color: #64748B;
        font-size: 0.9rem;
        margin-bottom: 0.8rem;
    }

    [data-testid="stPlotlyChart"] {
        background: rgba(255,255,255,0.92);
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 0.45rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
    }

    [data-testid="stForm"] {
        background: rgba(255,255,255,0.94);
        border: 1px solid #E2E8F0;
        border-radius: 22px;
        padding: 1.2rem 1.2rem 0.8rem 1.2rem;
        box-shadow: 0 12px 34px rgba(15, 23, 42, 0.07);
    }

    .result-card {
        border-radius: 20px;
        padding: 1.35rem 1.45rem;
        margin-top: 1.1rem;
        border: 1px solid;
        box-shadow: 0 12px 35px rgba(15,23,42,0.08);
    }

    .result-card.safe {
        background: linear-gradient(135deg, #ECFDF5, #F0FDFA);
        border-color: #A7F3D0;
    }

    .result-card.risk {
        background: linear-gradient(135deg, #FEF2F2, #FFF7ED);
        border-color: #FECACA;
    }

    .result-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.25rem;
    }

    .result-copy {
        color: #475569;
        margin: 0;
    }

    .sidebar-brand {
        padding: 0.55rem 0.15rem 1.2rem 0.15rem;
    }

    .sidebar-logo {
        width: 46px;
        height: 46px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        background: linear-gradient(135deg, #2563EB, #14B8A6);
        font-size: 1.35rem;
        box-shadow: 0 10px 24px rgba(20,184,166,0.20);
        margin-bottom: 0.65rem;
    }

    .sidebar-brand h2 {
        margin: 0;
        color: white;
        font-size: 1.35rem;
        letter-spacing: -0.03em;
    }

    .sidebar-brand p {
        margin: 0.3rem 0 0 0;
        color: #94A3B8;
        font-size: 0.82rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        margin-top: 0.7rem;
        padding: 0.38rem 0.62rem;
        border-radius: 999px;
        color: #D1FAE5;
        background: rgba(16,185,129,0.14);
        border: 1px solid rgba(16,185,129,0.28);
        font-size: 0.75rem;
        font-weight: 700;
    }

    .footer-note {
        text-align: center;
        color: #94A3B8;
        font-size: 0.78rem;
        padding-top: 1.4rem;
    }

    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        border: 0 !important;
        border-radius: 12px !important;
        min-height: 46px;
        font-weight: 800 !important;
        color: white !important;
        background: linear-gradient(90deg, #2563EB, #0EA5E9, #14B8A6) !important;
        box-shadow: 0 10px 24px rgba(37,99,235,0.20);
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 13px 30px rgba(20,184,166,0.24);
    }

    [data-testid="stDataFrame"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
    }

    @media (max-width: 800px) {
        .hero { padding: 1.45rem; border-radius: 18px; }
        .metric-card { min-height: 105px; }
    }
</style>
"""

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

DARK_CSS = """
<style>
    :root {
        color-scheme: dark;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 4%, rgba(37, 99, 235, 0.16), transparent 24%),
            radial-gradient(circle at 92% 8%, rgba(20, 184, 166, 0.13), transparent 28%),
            linear-gradient(180deg, #07111F 0%, #0A1625 48%, #08121E 100%);
        color: #E5EEF8;
    }

    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, 0.72);
    }

    [data-testid="stToolbar"] {
        color: #E5EEF8;
    }

    .metric-card,
    [data-testid="stPlotlyChart"],
    [data-testid="stForm"] {
        background: rgba(13, 29, 46, 0.94);
        border-color: #23364A;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.24);
    }

    .metric-label,
    .section-subtitle,
    .result-copy,
    .footer-note {
        color: #9DB0C4;
    }

    .metric-value,
    .section-title,
    .result-title {
        color: #F4F8FC;
    }

    .metric-icon {
        background: linear-gradient(135deg, rgba(59,130,246,0.20), rgba(20,184,166,0.18));
        border: 1px solid rgba(148,163,184,0.12);
    }

    .result-card.safe {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.42), rgba(13, 49, 48, 0.72));
        border-color: rgba(52, 211, 153, 0.38);
    }

    .result-card.risk {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.42), rgba(124, 45, 18, 0.56));
        border-color: rgba(251, 146, 60, 0.40);
    }

    [data-testid="stDataFrame"] {
        border-color: #23364A;
        background: #0D1D2E;
    }

    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] > p,
    [data-testid="stMarkdownContainer"] > h1,
    [data-testid="stMarkdownContainer"] > h2,
    [data-testid="stMarkdownContainer"] > h3,
    [data-testid="stMarkdownContainer"] > h4 {
        color: #E5EEF8;
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {
        background-color: #0B1B2B !important;
        border-color: #2A4057 !important;
        color: #F4F8FC !important;
    }

    [data-baseweb="select"] input,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea,
    [data-baseweb="select"] span {
        color: #F4F8FC !important;
        -webkit-text-fill-color: #F4F8FC !important;
    }

    [data-baseweb="popover"],
    [role="listbox"],
    [data-baseweb="menu"] {
        background-color: #0B1B2B !important;
        color: #F4F8FC !important;
    }

    [role="option"] {
        color: #E5EEF8 !important;
    }

    [role="option"]:hover,
    [aria-selected="true"][role="option"] {
        background-color: #14314A !important;
    }

    [data-testid="stExpander"] details {
        background: rgba(13, 29, 46, 0.88);
        border-color: #23364A;
    }

    hr {
        border-color: #23364A !important;
    }

    .stAlert {
        background: #0D1D2E;
        color: #E5EEF8;
    }

    /* Keep hero copy white even though markdown text is themed above. */
    .hero h1,
    .hero p,
    .hero-kicker,
    .sidebar-brand h2,
    .sidebar-brand p,
    .status-pill {
        color: inherit;
    }

    .hero h1 { color: #FFFFFF; }
    .hero p { color: rgba(255,255,255,0.88); }
    .hero-kicker { color: #FFFFFF; }
    .sidebar-brand h2 { color: #FFFFFF; }
    .sidebar-brand p { color: #94A3B8; }
    .status-pill { color: #D1FAE5; }
</style>
"""

st.markdown(
    CUSTOM_CSS + (DARK_CSS if st.session_state["dark_mode"] else ""),
    unsafe_allow_html=True,
)


@st.cache_data
def load_dashboard_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if "customerid" in df.columns:
        df = df.drop(columns=["customerid"])
    return df


@st.cache_resource
def load_prediction_artifacts():
    """Recreate the preprocessing used when the committed model was trained."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    df = pd.read_csv(DATA_PATH)
    if "customerid" in df.columns:
        df = df.drop(columns=["customerid"])

    y = df["churn"]
    X = df.drop(columns=["churn"])
    feature_order = X.columns.tolist()

    X_train, _, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train = X_train.copy()

    encoders: dict[str, LabelEncoder] = {}
    for col in X_train.select_dtypes(include="object").columns:
        encoder = LabelEncoder()
        X_train[col] = encoder.fit_transform(X_train[col])
        encoders[col] = encoder

    scaler = StandardScaler()
    scaler.fit(X_train)

    model = joblib.load(MODEL_PATH)

    expected_features = getattr(model, "n_features_in_", len(feature_order))
    if expected_features != len(feature_order):
        raise ValueError(
            f"Model expects {expected_features} features, but dataset has "
            f"{len(feature_order)} prediction features."
        )

    return model, encoders, scaler, feature_order


def _hero(title: str, subtitle: str, kicker: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(icon: str, label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _theme_colors():
    if st.session_state.get("dark_mode", False):
        return {
            "ink": "#E8F0F8",
            "muted": "#9DB0C4",
            "grid": "#24384C",
            "gauge_bg": "#0B1B2B",
            "gauge_tick": "#6B8198",
            "safe_step": "#12392F",
            "mid_step": "#413A18",
            "risk_step": "#4A2A1A",
        }
    return {
        "ink": INK,
        "muted": MUTED,
        "grid": "#EEF2F7",
        "gauge_bg": "white",
        "gauge_tick": "#CBD5E1",
        "safe_step": "#DCFCE7",
        "mid_step": "#FEF9C3",
        "risk_step": "#FFEDD5",
    }


def _style_figure(fig, height: int = 380):
    theme = _theme_colors()
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=55, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=theme["ink"]),
        title_font=dict(size=17, color=theme["ink"]),
        legend_title_text="",
        hoverlabel=dict(font_family="Inter"),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        title_font=dict(color=theme["muted"]),
        tickfont=dict(color=theme["muted"]),
    )
    fig.update_yaxes(
        gridcolor=theme["grid"],
        zeroline=False,
        title_font=dict(color=theme["muted"]),
        tickfont=dict(color=theme["muted"]),
    )
    return fig


def analysis_page(df: pd.DataFrame) -> None:
    churn_count = int(df["churn"].eq("Yes").sum())
    retained_count = len(df) - churn_count
    churn_rate = df["churn"].eq("Yes").mean() * 100
    avg_monthly = df["monthlycharges"].mean()

    _hero(
        "Telecom Customer Intelligence",
        "Explore churn behavior, contract patterns and payment trends from one clean analytics workspace.",
        "📡 ChurnIQ Analytics",
    )

    metric_cols = st.columns(4)
    with metric_cols[0]:
        _metric_card("👥", "Total Customers", f"{len(df):,}")
    with metric_cols[1]:
        _metric_card("📉", "Churned Customers", f"{churn_count:,}")
    with metric_cols[2]:
        _metric_card("🛡️", "Retained Customers", f"{retained_count:,}")
    with metric_cols[3]:
        _metric_card("💳", "Avg. Monthly Charge", f"${avg_monthly:,.2f}")

    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)

    chart1, chart2 = st.columns([1.18, 0.82])

    with chart1:
        payment_counts = df["paymentmethod"].value_counts().reset_index()
        payment_counts.columns = ["Payment Method", "Customers"]
        payment_fig = px.bar(
            payment_counts,
            x="Customers",
            y="Payment Method",
            orientation="h",
            color="Customers",
            color_continuous_scale=["#BFDBFE", BRAND_BLUE, BRAND_CYAN],
            title="Payment Method Distribution",
        )
        payment_fig.update_layout(coloraxis_showscale=False)
        payment_fig.update_traces(marker_line_width=0, hovertemplate="%{y}<br>%{x:,} customers<extra></extra>")
        st.plotly_chart(_style_figure(payment_fig, 405), use_container_width=True)

    with chart2:
        churn_fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[retained_count, churn_count],
                    hole=0.67,
                    marker=dict(colors=[SUCCESS, DANGER]),
                    textinfo="percent",
                    hovertemplate="%{label}<br>%{value:,} customers<br>%{percent}<extra></extra>",
                )
            ]
        )
        churn_fig.update_layout(
            title="Customer Retention Mix",
            annotations=[
                dict(
                    text=f"<b>{churn_rate:.1f}%</b><br><span style='font-size:11px'>churn rate</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=20, color=_theme_colors()["ink"]),
                )
            ],
        )
        st.plotly_chart(_style_figure(churn_fig, 405), use_container_width=True)

    chart3, chart4 = st.columns(2)

    with chart3:
        contract_order = ["Monthly", "One year", "Two year"]
        contract_fig = px.histogram(
            df,
            x="contract",
            color="churn",
            barmode="group",
            category_orders={"contract": contract_order, "churn": ["No", "Yes"]},
            color_discrete_map={"No": SUCCESS, "Yes": DANGER},
            title="Contract Type vs Churn",
            labels={"contract": "Contract", "count": "Customers", "churn": "Churn"},
        )
        contract_fig.update_traces(hovertemplate="%{x}<br>%{y:,} customers<extra></extra>")
        st.plotly_chart(_style_figure(contract_fig), use_container_width=True)

    with chart4:
        internet_counts = (
            df.groupby(["internetservice", "churn"]).size().reset_index(name="Customers")
        )
        internet_fig = px.bar(
            internet_counts,
            x="internetservice",
            y="Customers",
            color="churn",
            barmode="stack",
            color_discrete_map={"No": BRAND_CYAN, "Yes": DANGER},
            title="Internet Service & Churn",
            labels={"internetservice": "Internet Service", "churn": "Churn"},
        )
        st.plotly_chart(_style_figure(internet_fig), use_container_width=True)

    st.markdown("<div class='section-title'>Customer data</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-subtitle'>Inspect the cleaned records used by the dashboard and prediction workflow.</div>",
        unsafe_allow_html=True,
    )
    with st.expander("🔎 Preview cleaned dataset", expanded=False):
        st.dataframe(df.head(100), use_container_width=True, hide_index=True)


def _friendly_label(column: str) -> str:
    labels = {
        "seniorcitizen": "Senior Citizen",
        "phoneservice": "Phone Service",
        "multiplelines": "Multiple Lines",
        "internetservice": "Internet Service",
        "onlinesecurity": "Online Security",
        "onlinebackup": "Online Backup",
        "deviceprotection": "Device Protection",
        "techsupport": "Tech Support",
        "streamingtv": "Streaming TV",
        "streamingmovies": "Streaming Movies",
        "paperlessbilling": "Paperless Billing",
        "paymentmethod": "Payment Method",
        "monthlycharges": "Monthly Charges",
        "totalcharges": "Total Charges",
    }
    return labels.get(column, column.replace("_", " ").title())


def _input_widget(col: str, df: pd.DataFrame, encoders, values: dict[str, object]):
    label = _friendly_label(col)

    if col in encoders:
        options = list(encoders[col].classes_)
        values[col] = st.selectbox(label, options, key=f"input_{col}")
    elif col == "seniorcitizen":
        values[col] = st.selectbox(
            label,
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
            key=f"input_{col}",
        )
    elif col == "tenure":
        values[col] = st.number_input(
            label,
            min_value=0.0,
            max_value=float(max(100, df[col].max())),
            value=float(df[col].median()),
            step=1.0,
            key=f"input_{col}",
        )
    else:
        max_value = float(max(df[col].max() * 2, 1.0))
        values[col] = st.number_input(
            label,
            min_value=0.0,
            max_value=max_value,
            value=float(df[col].median()),
            key=f"input_{col}",
        )


def prediction_page(df: pd.DataFrame) -> None:
    _hero(
        "Predict Customer Churn",
        "Enter customer details to estimate churn risk using the saved Logistic Regression model and the original preprocessing flow.",
        "🔮 AI Prediction",
    )

    model, encoders, scaler, feature_order = load_prediction_artifacts()

    profile_fields = {"gender", "seniorcitizen", "partner", "dependents", "tenure"}
    service_fields = {
        "phoneservice",
        "multiplelines",
        "internetservice",
        "onlinesecurity",
        "onlinebackup",
        "deviceprotection",
        "techsupport",
        "streamingtv",
        "streamingmovies",
    }
    billing_fields = {"contract", "paperlessbilling", "paymentmethod", "monthlycharges", "totalcharges"}

    with st.form("prediction_form"):
        values: dict[str, object] = {}

        st.markdown("#### 👤 Customer Profile")
        profile_cols = st.columns(3)
        for i, col in enumerate([c for c in feature_order if c in profile_fields]):
            with profile_cols[i % 3]:
                _input_widget(col, df, encoders, values)

        st.markdown("---")
        st.markdown("#### 📶 Services & Connectivity")
        service_cols = st.columns(3)
        for i, col in enumerate([c for c in feature_order if c in service_fields]):
            with service_cols[i % 3]:
                _input_widget(col, df, encoders, values)

        st.markdown("---")
        st.markdown("#### 💳 Contract & Billing")
        billing_cols = st.columns(3)
        for i, col in enumerate([c for c in feature_order if c in billing_fields]):
            with billing_cols[i % 3]:
                _input_widget(col, df, encoders, values)

        submitted = st.form_submit_button("✨ Analyze Churn Risk", use_container_width=True)

    if not submitted:
        info1, info2, info3 = st.columns(3)
        with info1:
            _metric_card("⚡", "Fast", "Instant score")
        with info2:
            _metric_card("🧠", "Model", "Logistic Regression")
        with info3:
            _metric_card("🔐", "Processing", "Local in app")
        return

    input_df = pd.DataFrame([values], columns=feature_order)

    for col, encoder in encoders.items():
        input_df[col] = encoder.transform(input_df[col].astype(str))

    input_df = input_df.astype(float)
    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]
    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_input)[0]
        classes = list(model.classes_)
        if "Yes" in classes:
            probability = float(probabilities[classes.index("Yes")])

    is_churn = str(prediction).lower() == "yes"
    risk_text = "High churn risk" if is_churn else "Low churn risk"
    card_class = "risk" if is_churn else "safe"
    icon = "⚠️" if is_churn else "✅"
    message = (
        "This customer is likely to leave. Consider a retention offer, service review, or proactive outreach."
        if is_churn
        else "This customer is currently predicted to stay. Continue monitoring satisfaction and service quality."
    )

    st.markdown(
        f"""
        <div class="result-card {card_class}">
            <div class="result-title">{icon} {risk_text}</div>
            <p class="result-copy">{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if probability is not None:
        probability_pct = probability * 100
        gauge_color = DANGER if probability >= 0.5 else SUCCESS

        result_left, result_right = st.columns([0.85, 1.15])
        with result_left:
            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            _metric_card("🎯", "Estimated Churn Probability", f"{probability_pct:.1f}%")

        with result_right:
            theme = _theme_colors()
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability_pct,
                    number={"suffix": "%", "font": {"size": 34, "color": theme["ink"]}},
                    title={"text": "Churn Risk Score", "font": {"size": 15, "color": theme["muted"]}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": theme["gauge_tick"]},
                        "bar": {"color": gauge_color, "thickness": 0.28},
                        "bgcolor": theme["gauge_bg"],
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 35], "color": theme["safe_step"]},
                            {"range": [35, 65], "color": theme["mid_step"]},
                            {"range": [65, 100], "color": theme["risk_step"]},
                        ],
                        "threshold": {
                            "line": {"color": AMBER, "width": 3},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                )
            )
            gauge.update_layout(
                height=260,
                margin=dict(l=25, r=25, t=50, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter"),
            )
            st.plotly_chart(gauge, use_container_width=True)


def sidebar() -> str:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">📡</div>
            <h2>ChurnIQ</h2>
            <p>Telecom Customer Intelligence</p>
            <div class="status-pill">● Model ready</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.toggle(
        "🌙 Dark mode",
        key="dark_mode",
        help="Switch between the light and dark ChurnIQ themes.",
    )

    page = st.sidebar.radio(
        "Navigation",
        ["📊 Analytics Dashboard", "🔮 Churn Prediction"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model**")
    st.sidebar.caption("Logistic Regression")
    st.sidebar.markdown("**Dataset**")
    st.sidebar.caption("Telecom customer churn")
    st.sidebar.markdown("**Purpose**")
    st.sidebar.caption("Retention analytics & customer risk scoring")

    return page


def main() -> None:
    try:
        df = load_dashboard_data()
    except Exception as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.info("Expected file: data/cleaned_dataset.csv")
        st.stop()

    page = sidebar()

    if page == "📊 Analytics Dashboard":
        analysis_page(df)
    else:
        try:
            prediction_page(df)
        except Exception as exc:
            st.error(f"Prediction setup failed: {exc}")
            st.info(
                "Make sure data/cleaned_dataset.csv and "
                "models/logistic_regression_model.pkl exist in the repository."
            )

    st.markdown(
        "<div class='footer-note'>ChurnIQ • Telecom Customer Churn Prediction</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
