import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Smart City Water Analytics",
    layout="wide"
)

# Load dataset
df = pd.read_csv("data/water_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

def calculate_risk(row):
    risk = 0

    if row["pressure_bar"] < 2.8:
        risk += 35

    if row["flow_rate_lpm"] > 25:
        risk += 30

    if row["pipe_age_years"] > 20:
        risk += 25

    if row["hour"] >= 0 and row["hour"] <= 5:
        risk += 10

    return min(risk, 100)

df["risk_score"] = df.apply(calculate_risk, axis=1)

df["risk_level"] = df["risk_score"].apply(
    lambda x: "High" if x >= 70 else "Medium" if x >= 40 else "Low"
)

# Load trained models
consumption_model = joblib.load("models/consumption_model.pkl")
leakage_model = joblib.load("models/leakage_model.pkl")
state_encoder = joblib.load("models/state_encoder.pkl")
district_encoder = joblib.load("models/district_encoder.pkl")
area_encoder = joblib.load("models/area_encoder.pkl")
material_encoder = joblib.load("models/material_encoder.pkl")

st.title("Smart City Water Consumption & Leakage Analytics")

menu = st.sidebar.selectbox(
    
    "Select Module",
    [
        "Home",
        "Consumption Analytics",
        "Leakage Detection",
        "Zone-wise Map",
        "Prediction System",
        "Alerts & Recommendations"
    ]
)
st.sidebar.subheader("Global Filters")

selected_states = st.sidebar.multiselect(
    "Select States",
    options=df["state"].unique(),
    default=df["state"].unique()
)

selected_districts = st.sidebar.multiselect(
    "Select Districts",
    options=df["district"].unique(),
    default=df["district"].unique()
)

selected_areas = st.sidebar.multiselect(
    "Select Areas",
    options=df["area"].unique(),
    default=df["area"].unique()
)

selected_risk = st.sidebar.multiselect(
    "Select Risk Level",
    options=df["risk_level"].unique(),
    default=df["risk_level"].unique()
)

filtered_global_df = df[
    (df["state"].isin(selected_states)) &
    (df["district"].isin(selected_districts)) &
    (df["area"].isin(selected_areas)) &
    (df["risk_level"].isin(selected_risk))
]
# Home Page
if menu == "Home":

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        len(filtered_global_df)
    )

    col2.metric(
        "Total Zones",
        filtered_global_df["area"].nunique()
    )

    col3.metric(
        "Leakage Cases",
        int(filtered_global_df["leak_status"].sum())
    )

    col4.metric(
        "Avg Risk Score",
        round(filtered_global_df["risk_score"].mean(), 2)
    )

    st.dataframe(filtered_global_df.head(20))

    st.write("""
    This project analyzes smart city water consumption and detects possible
    leakage using machine learning. It uses sensor-like data such as flow rate,
    pressure, temperature, humidity, pipe age, population and zone information.
    """)

    st.subheader("Dataset Preview")
    st.dataframe(filtered_global_df.head(20))


# Consumption Analytics Page
elif menu == "Consumption Analytics":
    st.subheader("Water Consumption Analytics")

    selected_zone = st.selectbox("Select Zone", df["area"].unique())

    filtered_df = df[df["area"] == selected_zone]

    fig1 = px.line(
        filtered_df,
        x="timestamp",
        y="water_consumption_liters",
        title=f"Water Consumption Trend - {selected_zone}"
    )

    st.plotly_chart(fig1, use_container_width=True)
    

    zone_usage = df.groupby("area")["water_consumption_liters"].mean().reset_index()

    fig2 = px.bar(
        zone_usage,
        x="area",
        y="water_consumption_liters",
        title="Average Water Consumption by Zone"
    )

    st.plotly_chart(fig2, use_container_width=True)
    st.subheader("Hourly Consumption Pattern")

    hourly_usage = filtered_global_df.groupby("hour")["water_consumption_liters"].mean().reset_index()

    fig_hourly = px.line(
        hourly_usage,
        x="hour",
        y="water_consumption_liters",
        markers=True,
        title="Average Hourly Water Consumption"
    )

    st.plotly_chart(fig_hourly, use_container_width=True)


# Leakage Detection Page
elif menu == "Leakage Detection":
    st.subheader("Leakage Detection Analysis")

    leak_summary = df["leak_status"].value_counts().reset_index()
    leak_summary.columns = ["Leak Status", "Count"]

    leak_summary["Leak Status"] = leak_summary["Leak Status"].replace({
        0: "No Leak",
        1: "Leak"
    })

    fig3 = px.pie(
        leak_summary,
        names="Leak Status",
        values="Count",
        title="Leakage Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Detected Leakage Records")
    leak_data = df[df["leak_status"] == 1]
    st.dataframe(leak_data)
    st.subheader("Leakage Risk Score Analysis")

    risk_count = filtered_global_df["risk_level"].value_counts().reset_index()

    risk_count.columns = [
    "Risk Level",
    "Count"
]

    fig_risk = px.bar(
    risk_count,
    x="Risk Level",
    y="Count",
    title="Risk Level Distribution"
)

    st.plotly_chart(fig_risk, use_container_width=True)

    high_risk = filtered_global_df[
    filtered_global_df["risk_level"] == "High"
]
    st.subheader("High Risk Records")

    st.dataframe(
    high_risk[
        [
            "area",
            "flow_rate_lpm",
            "pressure_bar",
            "pipe_age_years",
            "risk_score",
            "risk_level"
        ]
    ]
)

# Zone-wise Map Page
elif menu == "Zone-wise Map":
    st.subheader("Zone-wise Smart City Water Map")

    fig4 = px.scatter_mapbox(
        filtered_global_df,
        lat="latitude",
        lon="longitude",
        color="risk_level",
        size="flow_rate_lpm",
        hover_name="area",
        hover_data=[
    "pressure_bar",
    "pipe_age_years",
    "water_consumption_liters",
    "leak_severity",
    "risk_score",
    "risk_level"
],
        zoom=11,
        title="Smart City Water Leakage Map"
    )

    fig4.update_layout(mapbox_style="open-street-map")
    fig4.update_layout(height=600)

    st.plotly_chart(fig4, use_container_width=True)


# Prediction Page
elif menu == "Prediction System":
    st.subheader("Predict Water Consumption and Leakage")

    zone = st.selectbox("Zone", df["area"].unique())
    material = st.selectbox("Pipe Material", df["pipe_material"].unique())

    flow_rate = st.number_input("Flow Rate LPM", min_value=0.0, max_value=150.0, value=25.0)
    pressure = st.number_input("Pressure Bar", min_value=0.0, max_value=10.0, value=3.5)
    temperature = st.number_input("Temperature", min_value=0.0, max_value=50.0, value=30.0)
    humidity = st.number_input("Humidity", min_value=0.0, max_value=100.0, value=60.0)
    pipe_age = st.number_input("Pipe Age Years", min_value=1, max_value=100, value=15)
    population = st.number_input("Population", min_value=100, max_value=50000, value=5000)
    day_of_week = st.slider("Day of Week", 0, 6, 2)
    hour = st.slider("Hour", 0, 23, 12)

    if st.button("Predict"):
        zone_encoded = zone_encoder.transform([zone])[0]
        material_encoded = material_encoder.transform([material])[0]

        input_data = [[
            zone_encoded,
            flow_rate,
            pressure,
            temperature,
            humidity,
            pipe_age,
            material_encoded,
            population,
            day_of_week,
            hour
        ]]

        consumption_prediction = consumption_model.predict(input_data)[0]
        leak_prediction = leakage_model.predict(input_data)[0]
        leak_probability = leakage_model.predict_proba(input_data)[0][1]

        st.success(f"Predicted Water Consumption: {consumption_prediction:.2f} liters")

        if leak_prediction == 1:
            st.error(f"Leakage Detected! Leakage Probability: {leak_probability:.2f}")
        else:
            st.success(f"No Leakage Detected. Leakage Probability: {leak_probability:.2f}")

        if leak_probability > 0.75:
            st.error("Risk Level: High. Immediate inspection required.")
        elif leak_probability > 0.45:
            st.warning("Risk Level: Medium. Monitor pressure and flow.")
        else:
            st.info("Risk Level: Low. System looks normal.")


# Alerts Page
elif menu == "Alerts & Recommendations":
    st.subheader("Leakage Alerts and Recommendations")

    alerts = filtered_global_df[
    (filtered_global_df["leak_status"] == 1) |
    (filtered_global_df["risk_level"] == "High")
][
    [
        "timestamp",
        "area",
        "flow_rate_lpm",
        "pressure_bar",
        "pipe_age_years",
        "pipe_material",
        "leak_severity",
        "risk_score",
        "risk_level"
    ]
]

    st.dataframe(alerts)
    high_risk_count = len(
    alerts[alerts["risk_level"] == "High"]
)

    medium_risk_count = len(
    alerts[alerts["risk_level"] == "Medium"]
)

    col1, col2 = st.columns(2)

    col1.metric("High Risk Alerts", high_risk_count)
    col2.metric("Medium Risk Alerts", medium_risk_count)
    csv = alerts.to_csv(index=False)

    st.download_button(
    label="Download Leakage Alert Report",
    data=csv,
    file_name="leakage_alert_report.csv",
    mime="text/csv"
)
    st.subheader("Recommendations")

    st.warning("Low pressure with high flow rate may indicate pipe leakage.")
    st.info("Older pipelines should be inspected regularly.")
    st.info("High night-time consumption may indicate hidden leakage.")
    st.info("Zones with repeated leakage should be prioritized for maintenance.")