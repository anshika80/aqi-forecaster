import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from xgboost import XGBRegressor
from google import genai

st.set_page_config(page_title="Delhi AQI Forecaster", page_icon="🌫️")
st.title("🌫️ Delhi AQI Forecaster with Explainable AI")
st.caption("XGBoost + SHAP + Gemini | Data: CPCB (2015-2020) and Open-Meteo")

MODEL_NAME = "gemini-3.5-flash"
ADVISORY_LANGUAGE = "simple English"

FRIENDLY = {
    "AQI": "today's AQI",
    "AQI_roll7": "7-day average AQI",
    "AQI_lag1": "yesterday's AQI",
    "AQI_lag2": "AQI two days ago",
    "AQI_lag7": "AQI a week ago",
    "wind": "wind speed",
    "temp": "temperature",
    "rain": "rainfall",
    "month": "time of year",
}


@st.cache_resource
def load_assets():
    df = pd.read_csv("features.csv", index_col=0, parse_dates=True)
    target = df["target"]
    features = df.drop(columns="target")

    # Same time-based 80/20 split as in the notebook
    split = int(len(features) * 0.8)
    train_X, train_y = features.iloc[:split], target.iloc[:split]
    test = features.iloc[split:]

    # Retrain with the same settings used in the notebook
    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(train_X, train_y)
    return model, test, shap.TreeExplainer(model)

def category(aqi):
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"


model, test, explainer = load_assets()

default_date = pd.Timestamp("2019-11-01")
if default_date not in test.index:
    default_date = test.index[-30]

picked = st.date_input(
    "Pick a date (the forecast is for the next day)",
    value=default_date.date(),
    min_value=test.index.min().date(),
    max_value=test.index.max().date(),
)
ts = pd.Timestamp(picked)

if ts not in test.index:
    st.warning("No data for this date. Please pick another one.")
    st.stop()

row = test.loc[[ts]]
pred = float(model.predict(row)[0])

col1, col2 = st.columns(2)
col1.metric("Predicted AQI (next day)", f"{pred:.0f}")
col2.metric("Category", category(pred))

sv = pd.Series(explainer.shap_values(row)[0], index=row.columns)
top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(8)

st.subheader("Why this prediction? (SHAP)")
fig, ax = plt.subplots(figsize=(6, 3.5))
colors = ["#d9534f" if v > 0 else "#5cb85c" for v in top[::-1]]
top[::-1].plot.barh(ax=ax, color=colors)
ax.set_xlabel("Effect on predicted AQI (red raises, green lowers)")
st.pyplot(fig)

st.subheader("Health advisory (Gemini)")
if st.button("Generate advisory"):
    try:
        client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
        reasons = ", ".join(
            f"{FRIENDLY.get(f, f)} ({'raising' if v > 0 else 'lowering'} AQI)"
            for f, v in top.head(3).items()
        )
        prompt = (
            f"The predicted AQI for Delhi tomorrow is {pred:.0f} ({category(pred)}). "
            f"Main factors according to the model: {reasons}. "
            f"Write a 3-line health advisory in {ADVISORY_LANGUAGE} "
            "for children, elderly people and people with asthma. "
            "Do not give a medical diagnosis, only general precautions."
        )
        resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        st.info(resp.text)
    except Exception as e:
        st.error(f"Could not generate the advisory: {e}")

st.caption(
    "Limitation: the model is trained on Delhi data from 2015-2020 and is not a "
    "real-time forecaster. This is an educational project."
)
