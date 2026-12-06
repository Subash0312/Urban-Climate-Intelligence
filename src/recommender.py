"""Rule-based adaptive cooling recommendations with estimated cooling impact."""
import pandas as pd


def recommend(zone: pd.Series, model, features) -> list[dict]:
    base = model.predict(pd.DataFrame([zone[features]]))[0]
    interventions = [
        ("Urban tree planting", zone.canopy_cover < 0.35,
         {"canopy_cover": min(zone.canopy_cover + 0.25, 0.9),
          "ndvi": min(zone.ndvi + 0.10, 0.85)}),
        ("Cool / reflective roofs", zone.albedo < 0.22 and zone.building_density > 0.5,
         {"albedo": min(zone.albedo + 0.15, 0.45)}),
        ("Green roofs & vertical gardens", zone.building_density > 0.6,
         {"ndvi": min(zone.ndvi + 0.12, 0.85)}),
        ("Water features / blue infrastructure", zone.water_distance_km > 1.5,
         {"water_distance_km": 0.3}),
        ("Cool pavements & traffic calming", zone.traffic_index > 0.5,
         {"traffic_index": zone.traffic_index * 0.6, "albedo": min(zone.albedo + 0.05, 0.45)}),
    ]
    results = []
    for name, applies, changes in interventions:
        if not applies:
            continue
        new_zone = zone[features].copy()
        for k, v in changes.items():
            new_zone[k] = v
        new_temp = model.predict(pd.DataFrame([new_zone]))[0]
        results.append({"Intervention": name,
                        "Estimated cooling (°C)": round(base - new_temp, 2),
                        "New temp (°C)": round(new_temp, 2)})
    return sorted(results, key=lambda d: -d["Estimated cooling (°C)"])
