import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_generator import FEATURES, generate_city
from src.model import risk_level, train_model
from src.recommender import recommend

st.set_page_config(page_title="Urban Climate Intelligence", page_icon="🌡️", layout="wide")
st.title("🌡️ AI-Powered Urban Climate Intelligence & Adaptive Cooling Platform")

@st.cache_data
def load_data(uploaded=None):
    return pd.read_csv(uploaded) if uploaded else generate_city()

@st.cache_resource
def get_model(df):
    return train_model(df)

uploaded = st.sidebar.file_uploader("Upload your own city CSV (optional)", type="csv")
df = load_data(uploaded)
model, metrics, importance = get_model(df)
df["predicted_temp"] = model.predict(df[FEATURES])
df["risk"] = df["predicted_temp"].apply(risk_level)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg temp", f"{df.predicted_temp.mean():.1f} °C")
c2.metric("Hottest zone", f"{df.predicted_temp.max():.1f} °C")
c3.metric("Extreme/High zones", int(df.risk.isin(["Extreme", "High"]).sum()))
c4.metric("Model R²", f"{metrics['R²']:.2f}")

left, right = st.columns(2)
grid = df.pivot(index="row", columns="col", values="predicted_temp")
left.plotly_chart(px.imshow(grid, color_continuous_scale="YlOrRd",
                  title="Urban Heat Map (°C)", labels=dict(color="°C")), use_container_width=True)
right.plotly_chart(px.bar(importance, orientation="h", title="What drives urban heat?",
                  labels=dict(value="Importance", index="Feature")), use_container_width=True)

st.subheader("🎯 Zone-level cooling recommendations")
hot = df.sort_values("predicted_temp", ascending=False).head(10)
choice = st.selectbox("Select a hotspot zone", hot.apply(
    lambda r: f"Zone ({int(r.row)}, {int(r.col)}) – {r.predicted_temp:.1f} °C", axis=1))
idx = hot.index[list(hot.apply(lambda r: f"Zone ({int(r.row)}, {int(r.col)}) – {r.predicted_temp:.1f} °C", axis=1)).index(choice)]
zone = df.loc[idx]
st.write(f"**Risk level:** {zone.risk}")
recs = recommend(zone, model, FEATURES)
if recs:
    st.dataframe(pd.DataFrame(recs), use_container_width=True, hide_index=True)
else:
    st.success("This zone is already well adapted.")

st.subheader("🧪 What-if simulator")
s1, s2, s3 = st.columns(3)
canopy = s1.slider("Canopy cover", 0.0, 0.9, float(zone.canopy_cover))
albedo = s2.slider("Roof/surface albedo", 0.05, 0.45, float(zone.albedo))
traffic = s3.slider("Traffic index", 0.0, 1.0, float(zone.traffic_index))
sim = zone[FEATURES].copy()
sim["canopy_cover"], sim["albedo"], sim["traffic_index"] = canopy, albedo, traffic
new_t = model.predict(pd.DataFrame([sim]))[0]
st.metric("Simulated temperature", f"{new_t:.1f} °C", f"{new_t - zone.predicted_temp:+.1f} °C")
