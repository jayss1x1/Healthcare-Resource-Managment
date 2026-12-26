from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data_loader import load_data, REQUIRED_COLUMNS
from src.analysis import add_metrics
from src.forecasting import build_forecast, evaluate_all, select_best_model
from src.resource_forecasting import build_all_resource_forecasts

st.set_page_config(page_title="CarePlan | Resource Intelligence", page_icon="🏥", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#17243a; --muted:#64748b; --line:#e5eaf1; --panel:#ffffff; --teal:#0f8b8d; }
.stApp { background:linear-gradient(180deg,#f4f8fb 0%,#f7f9fc 45%,#f4f7fb 100%); color:var(--ink); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; color:#17243a !important; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:17px 18px; box-shadow:0 5px 18px rgba(24,45,75,.035); }
[data-testid="stMetricLabel"] { color:#64748b !important; font-weight:600; }
[data-testid="stMetricValue"] { color:#17243a !important; font-family:'Manrope',sans-serif; }
[data-testid="stSidebar"] { background:#17243a; }
[data-testid="stSidebar"] * { color:#f4f7fb !important; }
[data-testid="stTabs"] button { font-weight:650; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; }
div[data-testid="stAlert"] { border-radius:12px; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
.hero { padding:26px 30px; border-radius:20px; color:#fff; background:linear-gradient(115deg,#17324d 0%,#126e75 62%,#27a39a 100%); margin-bottom:20px; box-shadow:0 12px 30px rgba(18,75,91,.13); }
.hero h1 { color:#fff !important; margin:0 0 5px 0; font-size:2rem; }
.hero p { color:#e2f4f3; margin:0; }
.section-note { color:#64748b; font-size:.92rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='hero'><h1>CarePlan · Healthcare Resource Intelligence</h1><p>Understand operational trends, compare forecasting models, and plan resource capacity.</p></div>", unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_data()


@st.cache_data(show_spinner="Evaluating forecasting models…")
def cached_evaluation(data, departments):
    """Cache model evaluation so widget changes do not retrain the models."""
    return evaluate_all(data, departments)


def validate_uploaded_csv(file_obj):
    data = pd.read_csv(file_obj)
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Department"] = data["Department"].astype("string").str.strip()
    data = data.dropna(subset=["Date", "Department"])
    data = data[data["Department"] != ""].copy()
    numeric = [c for c in REQUIRED_COLUMNS if c not in ("Date", "Department")]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[numeric].isna().any().any():
        bad = [c for c in numeric if data[c].isna().any()]
        raise ValueError("Blank or non-numeric values found in: " + ", ".join(bad))
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Numeric columns must contain finite values only.")
    data[numeric] = data[numeric].clip(lower=0)
    data["Available Beds"] = data["Available Beds"].clip(lower=1)
    data["Occupied Beds"] = data[["Occupied Beds", "Available Beds"]].min(axis=1)
    data["Equipment in Use"] = data[["Equipment in Use", "Equipment Available"]].min(axis=1)
    if data.empty:
        raise ValueError("No usable records found in the uploaded file.")
    return data.sort_values(["Department", "Date"]).reset_index(drop=True)


with st.sidebar:
    st.header("Workspace")
    uploaded_file = st.file_uploader("Upload a hospital CSV", type=["csv"])
    st.caption("Use the template to match the required columns.")
    st.download_button("Download CSV template", pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(index=False),
                       "healthcare_resources_template.csv", "text/csv", use_container_width=True)
    st.divider()

try:
    raw = validate_uploaded_csv(uploaded_file) if uploaded_file else get_data()
except Exception as exc:
    st.error(f"Could not load this dataset: {exc}")
    st.stop()

source_name = "Uploaded CSV" if uploaded_file else "Included sample dataset"
departments = sorted(raw["Department"].dropna().unique().tolist())
if not departments:
    st.error("No departments are available in this dataset.")
    st.stop()

with st.sidebar:
    chosen_depts = st.multiselect("Departments", departments, default=departments)
    if not chosen_depts:
        chosen_depts = departments
    horizon = st.select_slider("Forecast horizon", options=[7, 14, 30], value=14, format_func=lambda x: f"{x} days")
    target_rate = st.slider("Target bed occupancy", 0.60, 0.95, 0.85, 0.05)
    model_preference = st.selectbox("Forecast model", ["Auto-select best ML model", "Ridge Regression", "Random Forest"])
    st.divider()
    st.caption("Planning assumptions are illustrative. They are not clinical staffing or inventory standards.")
    beds_per_nurse = st.number_input("Occupied beds per nurse", 1.0, 10.0, 5.0, 0.5)
    equipment_target = st.slider("Target equipment utilization", 0.50, 0.95, 0.80, 0.05)

selected_raw = raw[raw["Department"].isin(chosen_depts)].copy()
if selected_raw.empty:
    st.warning("Choose at least one department to continue.")
    st.stop()
df = add_metrics(selected_raw)
latest_date = df["Date"].max()
current = df[df["Date"] == latest_date]
total_beds = int(current["Available Beds"].sum())
occupied_beds = int(current["Occupied Beds"].sum())
occupancy = occupied_beds / total_beds * 100 if total_beds else 0

try:
    evaluation = cached_evaluation(selected_raw, tuple(chosen_depts))
    auto_model = select_best_model(evaluation)
    chosen_model = auto_model if model_preference == "Auto-select best ML model" else model_preference
    forecast = build_forecast(selected_raw, chosen_depts, horizon, target_rate, chosen_model)
except Exception as exc:
    st.error(f"Forecasting could not be completed: {exc}")
    st.info("Each selected department needs at least 60 daily observations for model evaluation and at least 14 usable observations for forecasting.")
    st.stop()

risk_count = forecast.loc[forecast["Status"] == "Potential shortage", "Department"].nunique()
st.caption(f"DATA SOURCE: {source_name.upper()}  ·  LATEST RECORD: {latest_date:%d %b %Y}  ·  DEPARTMENTS: {len(chosen_depts)}")
metric_cols = st.columns(4)
metric_cols[0].metric("Beds available", f"{total_beds:,}")
metric_cols[1].metric("Beds occupied", f"{occupied_beds:,}")
metric_cols[2].metric("Current occupancy", f"{occupancy:.1f}%")
metric_cols[3].metric("Departments with forecast risk", f"{risk_count}")

# One overview, one analytical workspace, one forecast workspace, one resource workspace, one data utility.
tab_overview, tab_insights, tab_forecast, tab_resources, tab_data = st.tabs([
    "Overview", "Trends & Utilization", "Forecast & Model Lab", "Resource Planning", "Data Explorer"
])

with tab_overview:
    st.subheader("Operational snapshot")
    st.markdown("<p class='section-note'>A compact view of current capacity and forecast pressure. Detailed time-series analysis lives in the Trends and Forecast tabs.</p>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])
    with left:
        dept_now = current.groupby("Department", as_index=False).agg(
            Occupied=("Occupied Beds", "sum"), Available=("Available Beds", "sum"))
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Occupied", x=dept_now["Department"], y=dept_now["Occupied"], marker_color="#138a8a"))
        fig.add_trace(go.Bar(name="Unoccupied capacity", x=dept_now["Department"],
                             y=(dept_now["Available"] - dept_now["Occupied"]), marker_color="#c8dce8"))
        fig.update_layout(barmode="stack", title="Bed capacity by department", yaxis_title="Beds",
                          legend_title="", height=390, margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        dept_risk = forecast.groupby("Department", as_index=False).agg(
            Risk_Days=("Status", lambda s: int((s == "Potential shortage").sum())),
            Peak_Recommended=("Recommended Beds", "max"), Existing=("Existing Capacity", "last"))
        dept_risk["Planning status"] = np.where(dept_risk["Risk_Days"] > 0, "Review capacity", "No shortage flagged")
        st.markdown("**Forecast capacity watchlist**")
        st.dataframe(dept_risk.rename(columns={"Risk_Days":"Risk days", "Peak_Recommended":"Peak beds needed"}),
                     use_container_width=True, hide_index=True)
        st.info("Risk days count forecast dates when recommended beds exceed the latest recorded capacity.")
    st.divider()
    st.markdown("**Forecast configuration**")
    a, b, c = st.columns(3)
    a.metric("Selected model", chosen_model)
    b.metric("Forecast window", f"{horizon} days")
    c.metric("Target occupancy", f"{target_rate:.0%}")

with tab_insights:
    st.subheader("Historical trends and operational utilization")
    st.markdown("<p class='section-note'>Explore the selected departments over time. These charts replace the previous separate historical and utilization dashboards to avoid repeating the same comparisons.</p>", unsafe_allow_html=True)
    trend_metric = st.selectbox("Trend to inspect", ["Occupied Beds", "Patient Admissions", "Bed Occupancy Rate (%)",
                                                       "Equipment Utilization (%)", "Medicine Used Units"])
    trend = df.groupby("Date", as_index=False)[trend_metric].sum() if trend_metric not in ["Bed Occupancy Rate (%)", "Equipment Utilization (%)"] else df.groupby("Date", as_index=False)[trend_metric].mean()
    fig = px.line(trend, x="Date", y=trend_metric, markers=True, title=f"{trend_metric} over time",
                  color_discrete_sequence=["#0f8b8d"])
    fig.update_layout(height=390, margin=dict(l=10,r=10,t=55,b=10), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        occupancy_dept = df.groupby("Department", as_index=False)["Bed Occupancy Rate (%)"].mean()
        fig = px.bar(occupancy_dept, x="Department", y="Bed Occupancy Rate (%)", color="Bed Occupancy Rate (%)",
                     color_continuous_scale=["#c7e8e5", "#0f8b8d"], title="Average bed occupancy by department")
        fig.add_hline(y=85, line_dash="dash", line_color="#e58a55", annotation_text="Illustrative 85% reference")
        fig.update_layout(height=350, showlegend=False, coloraxis_showscale=False, margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        utilization = df.groupby("Department", as_index=False).agg(
            Equipment=("Equipment Utilization (%)", "mean"),
            Medicine=("Medicine Usage vs Stock (%)", "mean"))
        util_long = utilization.melt(id_vars="Department", var_name="Indicator", value_name="Average (%)")
        fig = px.bar(util_long, x="Department", y="Average (%)", color="Indicator", barmode="group",
                     color_discrete_sequence=["#3676a8", "#e6a15a"], title="Equipment and medicine indicators")
        fig.update_layout(height=350, margin=dict(l=10,r=10,t=55,b=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Occupancy and utilization indicators are descriptive summaries, not universal clinical thresholds.")

with tab_forecast:
    st.subheader("Demand forecast and model evaluation")
    st.markdown("<p class='section-note'>Models are evaluated chronologically on the latest 30 observations. Each test prediction is made using only earlier records.</p>", unsafe_allow_html=True)
    if evaluation["Test days"].eq(0).any():
        st.warning("At least one selected department has fewer than 60 observations. Its evaluation metrics are unavailable.")
    st.markdown("**Model comparison · lower error is better**")
    display_eval = evaluation.copy()
    st.dataframe(display_eval.round(2), use_container_width=True, hide_index=True)
    model_long = evaluation.melt(id_vars="Department", value_vars=["Ridge MAE", "Random Forest MAE", "Seasonal Naive MAE"],
                                 var_name="Model", value_name="MAE")
    fig = px.bar(model_long, x="Department", y="MAE", color="Model", barmode="group",
                 color_discrete_sequence=["#0f8b8d", "#4779a8", "#e4a15b"], title="Held-out MAE by department and model")
    fig.update_layout(height=390, margin=dict(l=10,r=10,t=55,b=10), legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.info(f"Auto-select currently chooses **{auto_model}** based on the lowest average department MAE among the two ML models. The seasonal-naive model is a reference baseline, not an ML model.")
    st.divider()
    st.markdown(f"**{chosen_model} · {horizon}-day forecast**")
    hist = selected_raw.groupby("Date", as_index=False)["Occupied Beds"].sum().tail(60)
    future = forecast.groupby("Date", as_index=False).agg(
        Predicted=("Predicted Occupied Beds", "sum"), Recommended=("Recommended Beds", "sum"),
        Existing=("Existing Capacity", "sum"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Occupied Beds"], name="Historical occupied", mode="lines",
                             line=dict(color="#0f8b8d", width=2.5)))
    fig.add_trace(go.Scatter(x=future["Date"], y=future["Predicted"], name="Predicted demand", mode="lines+markers",
                             line=dict(color="#e18b55", width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=future["Date"], y=future["Recommended"], name="Recommended capacity", mode="lines",
                             line=dict(color="#4779a8", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=future["Date"], y=future["Existing"], name="Existing capacity", mode="lines",
                             line=dict(color="#9aa6b2", width=1.5)))
    fig.add_vline(x=latest_date, line_dash="dot", line_color="#64748b", annotation_text="Forecast begins")
    fig.update_layout(height=430, title="Historical demand transitioning into forecast", yaxis_title="Beds",
                      hovermode="x unified", margin=dict(l=10,r=10,t=55,b=10), legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    shortages = forecast[forecast["Status"] == "Potential shortage"]
    if not shortages.empty:
        st.warning(f"Potential capacity pressure: {shortages['Date'].nunique()} forecast dates across {shortages['Department'].nunique()} department(s).")
    else:
        st.success("No bed-capacity shortage is flagged under the selected assumptions and forecast horizon.")
    shown = forecast.copy()
    shown["Predicted Occupied Beds"] = shown["Predicted Occupied Beds"].round(1)
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.download_button("Download bed forecast CSV", forecast.to_csv(index=False),
                       f"bed_forecast_{horizon}days.csv", "text/csv")

with tab_resources:
    st.subheader("Multi-resource planning")
    st.markdown("<p class='section-note'>One shared workspace for beds, nursing estimates, medicine usage, and equipment demand.</p>", unsafe_allow_html=True)
    resources = build_all_resource_forecasts(selected_raw, chosen_depts, horizon, target_occupancy=target_rate,
                                              beds_per_nurse=beds_per_nurse,
                                              equipment_target_utilization=equipment_target, model_name=chosen_model)
    resource_names = ["Beds", "Nurses", "Medicines", "Medical Equipment"]
    resource_choice = st.selectbox("Resource category", resource_names)
    view = resources[resources["Resource"] == resource_choice].copy()
    if view.empty:
        st.warning("No forecast rows are available for this resource.")
    else:
        totals = view.groupby("Date", as_index=False).agg(
            Predicted=("Predicted Demand", "sum"), Recommended=("Recommended Quantity", "sum"),
            Available=("Current Available", "sum"))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=totals["Date"], y=totals["Predicted"], name="Predicted demand", mode="lines+markers",
                                 line=dict(color="#0f8b8d", width=2.5)))
        fig.add_trace(go.Scatter(x=totals["Date"], y=totals["Recommended"], name="Recommended quantity", mode="lines",
                                 line=dict(color="#e4a15b", width=2.2, dash="dash")))
        fig.add_trace(go.Scatter(x=totals["Date"], y=totals["Available"], name="Current available", mode="lines",
                                 line=dict(color="#4779a8", width=2, dash="dot")))
        fig.update_layout(title=f"{resource_choice}: demand and availability", height=390, yaxis_title="Quantity",
                          hovermode="x unified", margin=dict(l=10,r=10,t=55,b=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
        risk = view[view["Shortage / Surplus"] < 0]
        if not risk.empty:
            st.warning(f"Potential {resource_choice.lower()} shortage on {risk['Date'].nunique()} forecast date(s).")
        else:
            st.success(f"No {resource_choice.lower()} shortage flagged under the current planning assumptions.")
        shown = view.copy()
        shown["Predicted Demand"] = shown["Predicted Demand"].round(1)
        st.dataframe(shown, use_container_width=True, hide_index=True)
        st.download_button(f"Download {resource_choice.lower().replace(' ', '_')} forecast CSV",
                           view.to_csv(index=False), f"{resource_choice.lower().replace(' ', '_')}_forecast.csv", "text/csv")
    with st.expander("How resource recommendations are estimated"):
        st.markdown("""
        - **Beds:** predicted occupied beds divided by the target occupancy rate.
        - **Nurses:** predicted occupied beds divided by the user-selected beds-per-nurse ratio.
        - **Medicines:** predicted daily usage plus an illustrative 10% buffer.
        - **Medical equipment:** predicted equipment use divided by the target utilization rate.

        These simplified assumptions do not model patient acuity, shift coverage, medicine expiry, delivery lead times, or equipment types. They must not be treated as clinical or operational standards.
        """)

with tab_data:
    st.subheader("Dataset explorer")
    st.markdown("<p class='section-note'>Filter and export records when you need to inspect the underlying data. This is a utility view, not another analytics dashboard.</p>", unsafe_allow_html=True)
    min_date, max_date = selected_raw["Date"].min().date(), selected_raw["Date"].max().date()
    date_range = st.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filtered = selected_raw[(selected_raw["Date"] >= pd.Timestamp(date_range[0])) &
                                (selected_raw["Date"] <= pd.Timestamp(date_range[1]))]
    else:
        filtered = selected_raw[selected_raw["Date"].dt.date == date_range]
    st.caption(f"{len(filtered):,} records · {filtered['Department'].nunique()} departments")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download filtered records", filtered.to_csv(index=False),
                       "healthcare_filtered_data.csv", "text/csv")

st.divider()
st.caption("Educational decision-support prototype using synthetic sample data. Forecasts are estimates, not clinical advice or validated hospital operational recommendations.")
