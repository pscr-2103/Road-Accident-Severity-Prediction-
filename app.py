"""
app.py - Streamlit UI for Road Accident Severity Prediction
"""

import streamlit as st
import numpy as np
import joblib, os

MODEL_PATH   = os.path.join("model", "model.pkl")
SCALER_PATH  = os.path.join("model", "scaler.pkl")
ENCODER_PATH = os.path.join("model", "label_encoder.pkl")
META_PATH    = os.path.join("model", "meta.pkl")
FEATS_PATH   = os.path.join("model", "features.pkl")

@st.cache_resource
def load_artifacts():
    model       = joblib.load(MODEL_PATH)
    scaler      = joblib.load(SCALER_PATH)
    le          = joblib.load(ENCODER_PATH)
    target_maps = joblib.load(META_PATH)
    feats       = joblib.load(FEATS_PATH)
    return model, scaler, le, target_maps, feats

st.set_page_config(page_title="Road Accident Severity Predictor", page_icon="🚗", layout="centered")
st.title("🚗 Road Accident Severity Predictor")
st.markdown("Predict whether an accident is likely to be **High** or **Low** severity.")
st.divider()

if not os.path.exists(MODEL_PATH):
    st.error("⚠️ Model not found. Run `python train.py` first.")
    st.stop()

model, scaler, le, target_maps, feats = load_artifacts()
global_mean = target_maps.get('global_mean', 0.5)

# ── Inputs ─────────────────────────────────────────────────────────────────────
st.subheader("📋 Weather Conditions")
col1, col2 = st.columns(2)
with col1:
    temperature   = st.number_input("🌡️ Temperature (°F)",     min_value=-50.0, max_value=150.0, value=72.0,  step=0.5)
    humidity      = st.number_input("💧 Humidity (%)",          min_value=0.0,   max_value=100.0, value=60.0,  step=1.0)
    visibility    = st.number_input("👁️ Visibility (mi)",      min_value=0.0,   max_value=20.0,  value=10.0,  step=0.5)
    wind_speed    = st.number_input("💨 Wind Speed (mph)",      min_value=0.0,   max_value=150.0, value=5.0,   step=0.5)
    pressure      = st.number_input("🔵 Pressure (in)",         min_value=25.0,  max_value=35.0,  value=29.9,  step=0.1)
with col2:
    wind_chill    = st.number_input("🥶 Wind Chill (°F)",       min_value=-80.0, max_value=150.0, value=70.0,  step=0.5)
    precipitation = st.number_input("🌧️ Precipitation (in)",   min_value=0.0,   max_value=10.0,  value=0.0,   step=0.01)
    distance      = st.number_input("📏 Accident Distance (mi)",min_value=0.0,   max_value=50.0,  value=0.5,   step=0.1)
    duration      = st.number_input("⏱️ Duration (min)",        min_value=0.0,   max_value=500.0, value=30.0,  step=5.0)

weather_choice = st.selectbox("🌦️ Weather Condition", options=list(le.classes_))

st.subheader("⏰ Time")
col3, col4 = st.columns(2)
with col3:
    hour        = st.slider("🕐 Hour of Day",  min_value=0, max_value=23, value=8)
    day_of_week = st.selectbox("📅 Day of Week", list(range(7)),
                                format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x])
with col4:
    month          = st.slider("📆 Month", min_value=1, max_value=12, value=6)
    sunrise_sunset = st.selectbox("🌅 Day/Night", ["Day", "Night"])
    timezone       = st.selectbox("🕰️ Timezone", ["US/Eastern", "US/Central", "US/Pacific", "US/Mountain"])

st.subheader("🛣️ Road Features")
col5, col6 = st.columns(2)
with col5:
    stop           = st.checkbox("🛑 Stop Sign")
    traffic_signal = st.checkbox("🚦 Traffic Signal")
    crossing       = st.checkbox("🚶 Crossing")
    junction       = st.checkbox("🔀 Junction")
    give_way       = st.checkbox("⬇️ Give Way")
with col6:
    station        = st.checkbox("🚉 Station Nearby")
    roundabout     = st.checkbox("🔄 Roundabout")
    amenity        = st.checkbox("🏪 Amenity")
    bump           = st.checkbox("🚧 Speed Bump")
    no_exit        = st.checkbox("🚫 No Exit")
    railway        = st.checkbox("🚂 Railway")
    traffic_calming= st.checkbox("🐢 Traffic Calming")

st.subheader("📍 Location")
col7, col8 = st.columns(2)
with col7:
    lat   = st.number_input("🌐 Latitude",  min_value=24.0, max_value=50.0,   value=37.0,  step=0.1)
    lng   = st.number_input("🌐 Longitude", min_value=-125.0, max_value=-65.0, value=-95.0, step=0.1)
with col8:
    state_input  = st.text_input("🗺️ State (e.g. CA)", value="CA")
    city_input   = st.text_input("🏙️ City (e.g. Los Angeles)", value="Los Angeles")

st.divider()

if st.button("🔍 Predict Severity", use_container_width=True):
    try:
        # Derived features
        is_rush_hour = 1 if (7 <= hour <= 9) or (16 <= hour <= 19) else 0
        is_weekend   = 1 if day_of_week >= 5 else 0
        is_night     = 1 if hour < 6 or hour >= 21 else 0

        # Encode
        weather_enc  = int(le.transform([weather_choice])[0])
        sunrise_enc  = 0 if sunrise_sunset == "Day" else 1
        tz_map       = {"US/Eastern": 0, "US/Central": 1, "US/Pacific": 2, "US/Mountain": 3}
        timezone_enc = tz_map.get(timezone, 0)

        # Target encoding for location
        state_enc  = target_maps.get('State',  {}).get(state_input,  global_mean)
        city_enc   = target_maps.get('City',   {}).get(city_input,   global_mean)
        county_enc = global_mean
        zip_enc    = global_mean

        # Road feature count & interactions
        stop_v    = int(stop);   signal_v = int(traffic_signal)
        cross_v   = int(crossing); junc_v = int(junction)
        road_count = stop_v + signal_v + cross_v + junc_v + int(give_way) + int(station)

        feat_dict = {
            'Temperature(F)': temperature, 'Humidity(%)': humidity,
            'Visibility(mi)': visibility,  'Wind_Speed(mph)': wind_speed,
            'Pressure(in)': pressure,      'Wind_Chill(F)': wind_chill,
            'Precipitation(in)': precipitation, 'Distance(mi)': distance,
            'Duration_min': duration,
            'Weather_Condition': weather_enc, 'Sunrise_Sunset': sunrise_enc,
            'Timezone': timezone_enc,
            'Junction': junc_v, 'Traffic_Signal': signal_v,
            'Crossing': cross_v, 'Give_Way': int(give_way),
            'Stop': stop_v, 'Station': int(station),
            'Roundabout': int(roundabout), 'Amenity': int(amenity),
            'Bump': int(bump), 'No_Exit': int(no_exit),
            'Railway': int(railway), 'Traffic_Calming': int(traffic_calming),
            'Road_Feature_Count': road_count,
            'Stop_x_Signal':     stop_v * signal_v,
            'Stop_x_Crossing':   stop_v * cross_v,
            'Signal_x_Crossing': signal_v * cross_v,
            'Stop_x_Junction':   stop_v * junc_v,
            'Night_x_Stop':      is_night * stop_v,
            'Rush_x_Signal':     is_rush_hour * signal_v,
            'Weekend_x_Stop':    is_weekend * stop_v,
            'Dist_x_Stop':       distance * stop_v,
            'Dist_x_Signal':     distance * signal_v,
            'Start_Lat': lat, 'Start_Lng': lng,
            'State_target_enc':  state_enc,
            'City_target_enc':   city_enc,
            'County_target_enc': county_enc,
            'Zipcode_target_enc':zip_enc,
            'Hour': hour, 'DayOfWeek': day_of_week, 'Month': month,
            'Is_Rush_Hour': is_rush_hour, 'Is_Weekend': is_weekend, 'Is_Night': is_night,
        }

        X = np.array([[feat_dict.get(f, 0.0) for f in feats]])
        pred  = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

        st.divider()
        if pred == 1:
            st.error("🔴 **HIGH SEVERITY** accident predicted!")
            st.metric("Confidence", f"{proba[1]*100:.1f}%")
            st.warning("⚠️ High-risk conditions. Exercise extreme caution.")
        else:
            st.success("🟢 **LOW SEVERITY** accident predicted.")
            st.metric("Confidence", f"{proba[0]*100:.1f}%")
            st.info("✅ Conditions appear relatively safe.")

        c1, c2 = st.columns(2)
        c1.metric("Low Severity",  f"{proba[0]*100:.1f}%")
        c2.metric("High Severity", f"{proba[1]*100:.1f}%")
        st.progress(float(proba[1]), text="High Severity Risk")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("Model: XGBoost (optimized) | Dataset: US Accidents (Kaggle)")
