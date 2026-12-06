"""Heat prediction model."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .data_generator import FEATURES

TARGET = "land_surface_temp"


def train_model(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {"MAE (°C)": mean_absolute_error(y_te, pred), "R²": r2_score(y_te, pred)}
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    return model, metrics, importance


def risk_level(temp: float) -> str:
    if temp >= 38: return "Extreme"
    if temp >= 35: return "High"
    if temp >= 32: return "Moderate"
    return "Low"
