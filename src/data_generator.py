"""Generates a synthetic city grid (replace with real satellite/IoT data later)."""
import numpy as np
import pandas as pd

FEATURES = ["ndvi", "canopy_cover", "building_density", "albedo",
            "water_distance_km", "traffic_index", "population_density"]


def generate_city(size: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    cx = cy = size / 2
    for r in range(size):
        for c in range(size):
            dist = np.hypot(r - cx, c - cy) / (size / 2)  # 0 = centre, 1 = edge
            building = np.clip(0.9 - 0.6 * dist + rng.normal(0, 0.07), 0.05, 0.98)
            ndvi = np.clip(0.15 + 0.6 * dist - 0.2 * building + rng.normal(0, 0.05), 0.02, 0.85)
            canopy = np.clip(ndvi * 0.9 + rng.normal(0, 0.05), 0.0, 0.9)
            albedo = np.clip(0.12 + 0.15 * (1 - building) + rng.normal(0, 0.02), 0.05, 0.4)
            water = np.clip(rng.uniform(0.1, 4.0), 0.1, 5.0)
            traffic = np.clip(building * 0.8 + rng.normal(0, 0.1), 0.0, 1.0)
            pop = np.clip(building * 12000 + rng.normal(0, 800), 200, 15000)
            lst = (28 + 9 * building - 7 * ndvi - 4 * canopy - 6 * albedo
                   + 0.6 * water + 2.5 * traffic + rng.normal(0, 0.5))
            rows.append(dict(row=r, col=c, ndvi=ndvi, canopy_cover=canopy,
                             building_density=building, albedo=albedo,
                             water_distance_km=water, traffic_index=traffic,
                             population_density=pop, land_surface_temp=lst))
    return pd.DataFrame(rows)
