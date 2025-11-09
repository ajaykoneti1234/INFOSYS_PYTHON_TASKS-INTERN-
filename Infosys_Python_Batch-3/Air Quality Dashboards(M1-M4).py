import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ------------------ CONFIG ------------------
DATA_PATH = r"C:\Users\Admin\Cleaned_AIR_quality_data2.csv"  # change path if needed
CITY_COL = "City"
DATE_COL = "Date"
POLLUTANTS = ["PM2.5","PM10","NO","NO2","NOx","NH3","CO","SO2","O3","Benzene","Toluene","Xylene"]
WHO_LIMITS = {"PM2.5":25, "PM10":50, "O3":100}
# --------------------------------------------

# ========== Utility functions ==========
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL])
    df.columns = [c.strip() for c in df.columns]
    df = df.sort_values(DATE_COL)
    return df

def evaluate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mae

def prepare_lstm(series, window=24):
    X, y = [], []
    for i in range(len(series)-window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    X = np.array(X)[...,None]
    y = np.array(y)
    return X, y

def build_lstm(window=24):
    model = Sequential()
    model.add(LSTM(64, input_shape=(window,1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

# ========== Streamlit Page Config ==========
st.set_page_config(page_title="Air Quality Dashboard", layout="wide")
st.markdown("<style> .stApp { background-color: #f7fbf7; } </style>", unsafe_allow_html=True)
st.title("🌍 Air Quality Dashboards — Compact View (M1 → M4)")

# ========== Load Data ==========
df = load_data()
if DATE_COL not in df.columns:
    st.error(f"Date column '{DATE_COL}' not found in dataset.")
    st.stop()

cities = sorted(df[CITY_COL].dropna().unique().tolist())

# ========== Tabs for Milestones ==========
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 M1: Data Explorer",
    "📈 M2: Forecast Engine",
    "🚨 M3: Alert System",
    "🌐 M4: Combined Dashboard"
])

# -----------------------------------------------------------
# M1 - Data Explorer (Compact Grid)
# -----------------------------------------------------------
with tab1:
    st.subheader("M1 — Data Controls & Exploration")

    # Controls row (compact)
    c1, c2, c3 = st.columns([1.2, 1.2, 1.2])
    with c1:
        city_sel = st.selectbox("Select City", ["All"] + cities, key="m1_city")
    with c2:
        start_date = st.date_input("Start Date", df[DATE_COL].min().date(), key="m1_start")
    with c3:
        end_date = st.date_input("End Date", df[DATE_COL].max().date(), key="m1_end")

    pollutants = st.multiselect("Select Pollutants", POLLUTANTS, default=["PM2.5","PM10","O3"], key="m1_pols")

    # Filter data
    df_m1 = df.copy()
    if city_sel != "All":
        df_m1 = df_m1[df_m1[CITY_COL] == city_sel]
    df_m1 = df_m1[(df_m1[DATE_COL] >= pd.to_datetime(start_date)) & (df_m1[DATE_COL] <= pd.to_datetime(end_date))]

    st.markdown(f"**Filtered rows:** {len(df_m1)}")

    # Layout panels: 2 rows
    # Row 1: Time Series (wide) + Data Quality summary
    r1c1, r1c2 = st.columns([2, 1])
    with r1c1:
        st.markdown("**Time Series**")
        fig, ax = plt.subplots(figsize=(9,3))
        for p in pollutants:
            if p in df_m1.columns:
                ax.plot(df_m1[DATE_COL], df_m1[p], label=p)
        ax.legend(fontsize=8)
        ax.set_xlabel("Date")
        ax.set_ylabel("Concentration")
        ax.grid(alpha=0.2)
        st.pyplot(fig)

    with r1c2:
        st.markdown("**Data Quality**")
        quality = df_m1[pollutants].isna().mean().to_frame("Missing%") * 100
        st.dataframe(quality.style.format("{:.2f}%"))

    # Row 2: Correlation + Statistical Summary
    r2c1, r2c2 = st.columns([1,1])
    with r2c1:
        st.markdown("**Pollutant Correlations**")
        corr = df_m1[pollutants].corr()
        fig, ax = plt.subplots(figsize=(5,3))
        sns.heatmap(corr, annot=True, cmap="vlag", ax=ax, fmt=".2f")
        st.pyplot(fig)

    with r2c2:
        st.markdown("**Statistical Summary**")
        desc = df_m1[pollutants].describe().T
        st.dataframe(desc)

    # Row 3: Distributions (small grid)
    st.markdown("**Distribution Analysis**")
    dist_cols = st.columns(3)
    for i, p in enumerate(pollutants):
        with dist_cols[i % 3]:
            fig, ax = plt.subplots(figsize=(3.2,2.2))
            sns.histplot(df_m1[p].dropna(), kde=True, ax=ax)
            ax.set_title(p, fontsize=9)
            ax.set_xlabel("")
            st.pyplot(fig)

# -----------------------------------------------------------
# M2 - Forecast Engine (Compact)
# -----------------------------------------------------------
with tab2:
    st.subheader("M2 — Forecast Engine (ARIMA | PROPHET | LSTM)")

    # Controls row
    c1, c2, c3 = st.columns([1,1,1])
    with c1:
        model_type = st.selectbox("Model", ["ARIMA","PROPHET","LSTM"], key="m2_model")
    with c2:
        pollutant = st.selectbox("Pollutant", POLLUTANTS, index=0, key="m2_pollutant")
    with c3:
        horizon = st.number_input("Horizon (periods)", min_value=1, max_value=200, value=24, key="m2_horizon")

    # Data selection
    city_for_m2 = st.selectbox("Choose City for Forecast", ["All"] + cities, key="m2_city_select")
    df_m2 = df.copy()
    if city_for_m2 != "All":
        df_m2 = df_m2[df_m2[CITY_COL] == city_for_m2]
    df_ts = df_m2[[DATE_COL, pollutant]].dropna().rename(columns={DATE_COL:"ds", pollutant:"y"})

    # Layout: historical + forecast metrics side-by-side
    left, right = st.columns([2,1])
    with left:
        st.markdown("**Historical Series**")
        fig, ax = plt.subplots(figsize=(8,3))
        if not df_ts.empty:
            ax.plot(df_ts["ds"], df_ts["y"], label="Historical")
        ax.set_xlabel("Date")
        ax.set_ylabel(pollutant)
        ax.grid(alpha=0.2)
        st.pyplot(fig)

    with right:
        st.markdown("**Data Stats**")
        if not df_ts.empty:
            st.write(df_ts["y"].describe())
        else:
            st.info("No data available for selected pollutant/city.")

    # Run forecast button
    if st.button("Run Forecast", key="m2_run"):
        if len(df_ts) < 30:
            st.error("Not enough data for reliable forecasting (need >= 30 rows).")
        else:
            if model_type == "ARIMA":
                try:
                    m = ARIMA(df_ts["y"], order=(3,1,2)).fit()
                    forecast = m.get_forecast(steps=horizon)
                    pred = forecast.predicted_mean
                    ci = forecast.conf_int()
                    fig, ax = plt.subplots(figsize=(8,3))
                    ax.plot(df_ts["ds"], df_ts["y"], label="Actual")
                    future_index = pd.date_range(df_ts["ds"].iloc[-1], periods=horizon+1, freq="D")[1:]
                    ax.plot(future_index, pred, label="ARIMA Forecast")
                    ax.fill_between(future_index, ci.iloc[:,0], ci.iloc[:,1], alpha=0.2)
                    ax.legend()
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"ARIMA error: {e}")

            elif model_type == "PROPHET":
                try:
                    m = Prophet()
                    m.fit(df_ts)
                    future = m.make_future_dataframe(periods=horizon)
                    forecast = m.predict(future)
                    fig = m.plot(forecast)
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"Prophet error: {e}")

            elif model_type == "LSTM":
                try:
                    series = df_ts["y"].values
                    window = min(24, max(3, len(series)//4))
                    X, y = prepare_lstm(series, window)
                    model = build_lstm(window)
                    model.fit(X, y, epochs=5, verbose=0)
                    preds = []
                    cur = series[-window:]
                    for _ in range(horizon):
                        x = cur.reshape(1, window, 1)
                        p = float(model.predict(x, verbose=0)[0,0])
                        preds.append(p)
                        cur = np.roll(cur, -1)
                        cur[-1] = p
                    future_index = pd.date_range(df_ts["ds"].iloc[-1], periods=horizon+1, freq="D")[1:]
                    fig, ax = plt.subplots(figsize=(8,3))
                    ax.plot(df_ts["ds"], df_ts["y"], label="Actual")
                    ax.plot(future_index, preds, label="LSTM Forecast")
                    ax.legend()
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"LSTM error: {e}")

# -----------------------------------------------------------
# M3 - Alert System (Compact)
# -----------------------------------------------------------
with tab3:
    st.subheader("M3 — Alert System & AQI Overview")

    # Controls
    col1, col2 = st.columns([1,1])
    with col1:
        alert_city = st.selectbox("Select Location", ["All"] + cities, key="m3_city")
    with col2:
        show_sim = st.checkbox("Show 7-day simulated outlook", value=True, key="m3_sim")

    df_m3 = df.copy()
    if alert_city != "All":
        df_m3 = df_m3[df_m3[CITY_COL] == alert_city]
    if df_m3.empty:
        st.info("No data for selected city.")
    else:
        latest = df_m3.sort_values(DATE_COL).iloc[-1]
        # Row 1: AQI chart and quick metrics
        a1, a2, a3 = st.columns([1,1,1])
        with a1:
            st.markdown("**Current AQI**")
            fig, ax = plt.subplots(figsize=(3,3))
            aqi_val = latest.get("AQI", np.nan)
            vals = [aqi_val, 500 - aqi_val] if pd.notna(aqi_val) else [0,0]
            ax.pie(vals, labels=[f"AQI: {aqi_val:.0f}" if pd.notna(aqi_val) else "N/A",""],
                   startangle=90, colors=["#ffcc66","lightgray"], wedgeprops=dict(width=0.4))
            ax.set_title(latest.get("AQI_Bucket", "Unknown"))
            st.pyplot(fig)
        with a2:
            st.markdown("**Recent Pollutants**")
            recent = df_m3.sort_values(DATE_COL).tail(1)[list(WHO_LIMITS.keys())].T
            recent.columns = ["Concentration"]
            recent["WHO_Limit"] = recent.index.map(WHO_LIMITS)
            st.table(recent.round(2))
        with a3:
            st.markdown("**Quick Stats**")
            st.write(f"Date: {latest[DATE_COL]}")
            st.write(f"AQI Bucket: {latest.get('AQI_Bucket', 'Unknown')}")
            st.write(f"Data points (city): {len(df_m3)}")

        # Row 2: Alerts + 7-day (simulated)
        b1, b2 = st.columns([1.5, 2.5])
        with b1:
            st.markdown("**Active Alerts**")
            alerts = []
            for p, lim in WHO_LIMITS.items():
                val = latest.get(p, np.nan)
                if pd.notna(val) and val > lim:
                    alerts.append(f"{p} = {val:.1f} (Limit {lim}) ⚠️")
            if alerts:
                for a in alerts:
                    st.warning(a)
            else:
                st.success("No active alerts — all within WHO limits.")
        with b2:
            if show_sim:
                st.markdown("**7-Day AQI Outlook (Simulated)**")
                days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
                cats = ["Good","Moderate","Unhealthy for Sensitive","Unhealthy","Poor"]
                forecast_aqi = np.random.choice(cats, size=7, p=[0.3,0.4,0.2,0.05,0.05])
                color_map = {
                    "Good":"#00e400",
                    "Moderate":"#ffff00",
                    "Unhealthy for Sensitive":"#ff7e00",
                    "Unhealthy":"#ff0000",
                    "Poor":"#800080"
                }
                fig, ax = plt.subplots(figsize=(8,1.2))
                for i, cat in enumerate(forecast_aqi):
                    ax.bar(i, 1, color=color_map[cat])
                    ax.text(i, 0.5, cat, ha="center", va="center", fontsize=8)
                ax.set_xticks(range(7))
                ax.set_xticklabels(days)
                ax.set_yticks([])
                st.pyplot(fig)

# -----------------------------------------------------------
# M4 - Combined Compact Dashboard (All panels aligned)
# -----------------------------------------------------------
with tab4:
    st.subheader("M4 — Compact Web Dashboard (Overview)")

    # Sidebar-like controls but placed at top for compactness
    top1, top2, top3, top4 = st.columns([1.2,1.2,1.2,0.6])
    with top1:
        city_dash = st.selectbox("Monitoring Station", cities, key="m4_city")
    with top2:
        timeframe = st.selectbox("Time Range", ["Last 24 Hours", "Last 7 Days", "Last 30 Days"], key="m4_tf")
    with top3:
        pol_forecast = st.selectbox("Forecast Variable", ["PM2.5","PM10","O3","AQI"], key="m4_pol")
    with top4:
        admin_mode = st.checkbox("Admin Mode", key="m4_admin")

    df_m4 = df[df[CITY_COL] == city_dash].sort_values(DATE_COL)
    if timeframe == "Last 24 Hours":
        df_m4 = df_m4.tail(24)
    elif timeframe == "Last 7 Days":
        df_m4 = df_m4.tail(7*24)
    elif timeframe == "Last 30 Days":
        df_m4 = df_m4.tail(30*24)

    if df_m4.empty:
        st.info("No data for selected station/time range.")
    else:
        latest_row = df_m4.iloc[-1]
        aqi_val = latest_row.get("AQI", np.nan)
        aqi_cat = latest_row.get("AQI_Bucket", "Unknown")

        # Row 1: AQI gauge + Trends
        r1c1, r1c2 = st.columns([1,2])
        with r1c1:
            st.markdown("**Current AQI**")
            fig, ax = plt.subplots(figsize=(3,3))
            vals = [aqi_val, 500 - aqi_val] if pd.notna(aqi_val) else [0,0]
            ax.pie(vals, labels=[f"{aqi_val:.0f}" if pd.notna(aqi_val) else "N/A",""],
                   startangle=90, colors=["#ffa500","lightgray"], wedgeprops=dict(width=0.4))
            ax.text(0,0, aqi_cat, ha='center', va='center', fontsize=10)
            st.pyplot(fig)
        with r1c2:
            st.markdown("**Pollutant Trends**")
            fig, ax = plt.subplots(figsize=(8,3))
            for p in ["PM2.5","PM10","O3"]:
                if p in df_m4.columns:
                    ax.plot(df_m4[DATE_COL], df_m4[p], label=p)
            ax.legend(fontsize=8)
            ax.set_xlabel("Date")
            ax.set_ylabel("µg/m³")
            st.pyplot(fig)

        # Row 2: Forecast + Distribution
        r2c1, r2c2 = st.columns([1.5,1.5])
        with r2c1:
            st.markdown("**PM2.5 Forecast (Sample)**")
            try:
                df_ts = df_m4[[DATE_COL,"PM2.5"]].rename(columns={DATE_COL:"ds","PM2.5":"y"}).dropna()
                if len(df_ts) > 30:
                    m = Prophet()
                    m.fit(df_ts)
                    future = m.make_future_dataframe(periods=24)
                    forecast = m.predict(future)
                    fig2, ax2 = plt.subplots(figsize=(7,3))
                    ax2.plot(df_ts["ds"], df_ts["y"], label="Historical")
                    ax2.plot(forecast["ds"].tail(24), forecast["yhat"].tail(24), label="Forecast")
                    ax2.legend()
                    st.pyplot(fig2)
                else:
                    st.info("Not enough data for forecasting.")
            except Exception as e:
                st.error(f"Forecast error: {e}")
        with r2c2:
            st.markdown("**PM2.5 Distribution**")
            fig3, ax3 = plt.subplots(figsize=(7,3))
            if "PM2.5" in df_m4.columns:
                sns.histplot(df_m4["PM2.5"].dropna(), kde=True, ax=ax3)
            ax3.set_title("PM2.5 Distribution")
            st.pyplot(fig3)

        # Row 3: Alerts + Stats
        r3c1, r3c2 = st.columns([1,1])
        with r3c1:
            st.markdown("**Active Alerts**")
            msgs = []
            for p, lim in WHO_LIMITS.items():
                val = latest_row.get(p, np.nan)
                if pd.notna(val) and val > lim:
                    msgs.append(f"⚠ {p} {val:.1f} > WHO {lim}")
            if msgs:
                for m in msgs:
                    st.warning(m)
            else:
                st.success("✅ All pollutants within WHO limits.")
        with r3c2:
            st.markdown("**Statistical Summary (Selected Pollutants)**")
            cols_shown = [c for c in ["PM2.5","PM10","O3"] if c in df_m4.columns]
            if cols_shown:
                st.dataframe(df_m4[cols_shown].describe().T)
            else:
                st.info("Selected pollutant columns not found.")

        # Admin panel (optional)
        if admin_mode:
            st.markdown("---")
            st.subheader("Admin: Upload / Simulate")
            uploaded_file = st.file_uploader("Upload new CSV", type=["csv"])
            if uploaded_file is not None:
                try:
                    df_new = pd.read_csv(uploaded_file, parse_dates=[DATE_COL])
                    st.success("Upload OK")
                    st.dataframe(df_new.head())
                    if st.button("Simulate Retrain"):
                        st.info("Retraining model (simulated)...")
                        st.success("Retrain complete ✅")
                except Exception as e:
                    st.error(f"Upload error: {e}")

# End of script