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
DATA_PATH = r"C:\Users\Admin\Cleaned_AIR_quality_data2.csv"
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

# ========== Streamlit Layout ==========

st.set_page_config(page_title="Air Quality Dashboard", layout="wide")

st.title("🌍 Air Quality Data Explorer & Forecast System")

tab1, tab2, tab3 = st.tabs(["📊 M1: Data Explorer", "📈 M2: Forecast Engine", "🚨 M3: Alert System"])

df = load_data()
cities = sorted(df[CITY_COL].dropna().unique().tolist())

# -----------------------------------------------------------
# M1 - Data Explorer
# -----------------------------------------------------------
with tab1:
    st.subheader("M1: Data Controls & Exploration")

    col1, col2, col3 = st.columns(3)
    with col1:
        city = st.selectbox("Select City", ["All"] + cities)
    with col2:
        start_date = st.date_input("Start Date", df[DATE_COL].min().date())
    with col3:
        end_date = st.date_input("End Date", df[DATE_COL].max().date())

    pollutants = st.multiselect("Select Pollutants", POLLUTANTS, default=["PM2.5","PM10","O3"])

    # Filter
    df_filtered = df.copy()
    if city != "All":
        df_filtered = df_filtered[df_filtered[CITY_COL] == city]
    df_filtered = df_filtered[(df_filtered[DATE_COL] >= pd.to_datetime(start_date)) &
                              (df_filtered[DATE_COL] <= pd.to_datetime(end_date))]

    st.write(f"Filtered rows: {len(df_filtered)}")

    # Data Quality
    st.subheader("Data Quality Report")
    quality = df_filtered[pollutants].isna().mean().to_frame("Missing%") * 100
    st.dataframe(quality)

    # Time Series
    st.subheader("Time Series View")
    fig, ax = plt.subplots(figsize=(10,4))
    for p in pollutants:
        if p in df_filtered.columns:
            ax.plot(df_filtered[DATE_COL], df_filtered[p], label=p)
    ax.legend()
    ax.set_xlabel("Date")
    ax.set_ylabel("Concentration")
    st.pyplot(fig)

    # Statistical Summary
    st.subheader("Statistical Summary")
    st.dataframe(df_filtered[pollutants].describe().T)

    # Correlation
    st.subheader("Pollutant Correlations")
    corr = df_filtered[pollutants].corr()
    fig, ax = plt.subplots(figsize=(7,5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    # Distribution
    st.subheader("Distribution Analysis")
    for p in pollutants:
        fig, ax = plt.subplots()
        sns.histplot(df_filtered[p], kde=True, ax=ax)
        ax.set_title(f"{p} Distribution")
        st.pyplot(fig)

# -----------------------------------------------------------
# M2 - Forecast Engine
# -----------------------------------------------------------
with tab2:
    st.subheader("M2: Forecast Models (ARIMA, PROPHET, LSTM)")

    col1, col2, col3 = st.columns(3)
    with col1:
        model_type = st.selectbox("Select Model", ["ARIMA","PROPHET","LSTM"])
    with col2:
        pollutant = st.selectbox("Select Pollutant", POLLUTANTS, index=0)
    with col3:
        horizon = st.number_input("Forecast Horizon (hours or days)", min_value=1, max_value=200, value=24)

    if st.button("Run Forecast"):
        df_ts = df_filtered[[DATE_COL, pollutant]].dropna().rename(columns={DATE_COL:"ds", pollutant:"y"})

        if len(df_ts) < 30:
            st.error("Not enough data for forecasting.")
        else:
            if model_type == "ARIMA":
                model = ARIMA(df_ts["y"], order=(3,1,2)).fit()
                forecast = model.get_forecast(steps=horizon)
                pred = forecast.predicted_mean
                ci = forecast.conf_int()
                # Plot
                fig, ax = plt.subplots()
                ax.plot(df_ts["ds"], df_ts["y"], label="Actual")
                future_index = pd.date_range(df_ts["ds"].iloc[-1], periods=horizon+1, freq="D")[1:]
                ax.plot(future_index, pred, label="Forecast")
                ax.fill_between(future_index, ci.iloc[:,0], ci.iloc[:,1], color='gray', alpha=0.2)
                ax.legend()
                st.pyplot(fig)

            elif model_type == "PROPHET":
                m = Prophet()
                m.fit(df_ts)
                future = m.make_future_dataframe(periods=horizon)
                forecast = m.predict(future)
                fig1 = m.plot(forecast)
                st.pyplot(fig1)

            elif model_type == "LSTM":
                series = df_ts["y"].values
                window = min(24, len(series)//4)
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
                fig, ax = plt.subplots()
                ax.plot(df_ts["ds"], df_ts["y"], label="Actual")
                ax.plot(future_index, preds, label="Forecast (LSTM)")
                ax.legend()
                st.pyplot(fig)

# -----------------------------------------------------------
# M3 - Alert System
# -----------------------------------------------------------
with tab3:
    st.subheader("M3: Air Quality Alerts")

    city_alert = st.selectbox("Select Location", ["All"] + cities, key="alert_city")
    df_latest = df.copy()
    if city_alert != "All":
        df_latest = df_latest[df_latest[CITY_COL] == city_alert]
    latest = df_latest.sort_values(DATE_COL).iloc[-1]

    st.write(f"**Latest Date:** {latest[DATE_COL].date()}")
    aqi_val = latest.get("AQI", np.nan)
    aqi_cat = latest.get("AQI_Bucket", "Unknown")

    # Donut chart for AQI
    fig, ax = plt.subplots(figsize=(3,3))
    vals = [aqi_val, 500 - aqi_val] if pd.notna(aqi_val) else [0,0]
    ax.pie(vals, labels=[f"AQI: {aqi_val:.0f}" if pd.notna(aqi_val) else "N/A", ""],
           startangle=90, colors=["orange","lightgray"], wedgeprops=dict(width=0.4))
    plt.title(f"Category: {aqi_cat}")
    st.pyplot(fig)

    # Pollutant concentrations vs WHO limits
    st.subheader("Pollutant Concentrations vs WHO Limits")
    df_poll = df_latest.sort_values(DATE_COL).tail(1)[list(WHO_LIMITS.keys())].T
    df_poll.columns = ["Concentration"]
    df_poll["WHO_Limit"] = df_poll.index.map(WHO_LIMITS)
    st.bar_chart(df_poll[["Concentration","WHO_Limit"]])

    # 7-day forecast simulation (using AQI categories)
    st.subheader("7-Day AQI Outlook (Simulated)")
    days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    cats = ["Good","Moderate","Unhealthy for Sensitive","Unhealthy","Poor"]
    forecast_aqi = np.random.choice(cats, size=7, p=[0.3,0.4,0.2,0.05,0.05])
    color_map = {
        "Good":"#00e400",
        "Moderate":"#ffff00",
        "Unhealthy for Sensitive":"#ff7e00",
        "Unhealthy":"#ff0000",
        "Poor":"#800080"
    }
    fig, ax = plt.subplots(figsize=(7,1))
    for i, cat in enumerate(forecast_aqi):
        ax.bar(i, 1, color=color_map[cat])
        ax.text(i, 0.5, cat, ha="center", va="center", fontsize=8)
    ax.set_xticks(range(7))
    ax.set_xticklabels(days, rotation=45)
    ax.set_yticks([])
    st.pyplot(fig)

    # Active alerts
    st.subheader("Active Alerts")
    alerts = []
    for p, lim in WHO_LIMITS.items():
        val = latest.get(p, np.nan)
        if pd.notna(val) and val > lim:
            alerts.append(f"{p} = {val:.1f} (Limit {lim}) ⚠️")
    if alerts:
        st.warning("\n".join(alerts))
    else:
        st.success("No active alerts! Air quality within limits.")

