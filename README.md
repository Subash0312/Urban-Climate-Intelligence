# 🌡️ AI-Powered Urban Climate Intelligence and Adaptive Cooling Recommendation Platform

An AI platform that **predicts urban heat hotspots**, explains **what causes them**, and recommends
**data-driven cooling strategies** (trees, cool roofs, water bodies, etc.) with estimated temperature reduction.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![License](https://img.shields.io/badge/License-MIT-green)

## 🚨 Problem
Cities are heating faster than rural areas because of concrete, low vegetation and traffic
(the **Urban Heat Island** effect). Planners lack a simple tool to see *where* heat is worst and *what to do* about it.

## 💡 Solution
1. **Predict** land surface temperature per city zone using a Random Forest model.
2. **Explain** the key drivers (vegetation, building density, albedo, etc.).
3. **Recommend** the best cooling interventions per hotspot, with estimated °C reduction.
4. **Simulate** what-if scenarios using interactive sliders.

## ✨ Features
- Interactive urban heat map
- Heat risk classification (Low / Moderate / High / Extreme)
- Feature importance analysis
- Adaptive cooling recommendations with estimated impact
- What-if scenario simulator
- Upload your own city CSV

## 🧱 Project Structure
```
urban-climate-ai/
├── app.py                  # Streamlit dashboard
├── src/
│   ├── data_generator.py   # Synthetic city data (replace with real data)
│   ├── model.py            # ML heat prediction
│   └── recommender.py      # Cooling recommendation engine
├── requirements.txt
└── LICENSE
```

## 🚀 Getting Started
```bash
git clone https://github.com/<your-username>/urban-climate-ai.git
cd urban-climate-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 📊 Custom Data Format
Your CSV needs these columns: `row, col, ndvi, canopy_cover, building_density, albedo,
water_distance_km, traffic_index, population_density, land_surface_temp`

## 🛠️ Tech Stack
Python · scikit-learn · Pandas · NumPy · Plotly · Streamlit

## 🗺️ Roadmap
- [ ] Real satellite data (Landsat / Sentinel-2 via Google Earth Engine)
- [ ] IoT sensor integration
- [ ] Heat-wave forecasting with LSTM
- [ ] Cost-benefit analysis per intervention
- [ ] Deploy on Streamlit Cloud

## 📄 License
MIT – see [LICENSE](LICENSE).

> ⚠️ Current version uses synthetic data for demonstration. Estimated cooling values are model-based approximations.
