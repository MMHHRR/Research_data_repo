"""Build the web-optimised tract polygon layer for the demo map.

Input
  us_research/data/tract_2020.shp       full-resolution tract polygons (EPSG:4326)
  data/analysis_dataset.csv             reproduced tract-level values

Output
  demo/tract_shapes.js                  simplified, projected polygons + map values

The polygons are simplified in lon/lat, projected with the same Albers CONUS
projection as the state boundary layer (states_geo.js), and quantised to 0.01
map units (about 0.01 px at the full-US view).
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHAPEFILE = ROOT.parent / "us_research" / "data" / "tract_2020.shp"
STATES_JS = ROOT / "demo" / "states_geo.js"
OUT = ROOT / "demo" / "tract_shapes.js"

SIMPLIFY_DEG = 0.01
MAP_W, MAP_H, MAP_PAD = 1000, 560, 14
QUANT = 100


def albers_constants(states):
    deg = np.pi / 180
    p1, p2, p0, l0 = 29.5 * deg, 45.5 * deg, 37.5 * deg, -96 * deg
    n = (np.sin(p1) + np.sin(p2)) / 2
    C = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(C - 2 * n * np.sin(p0)) / n

    xs, ys = [], []
    for feature in states["features"]:
        geom = feature["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            for ring in poly:
                a = np.asarray(ring, dtype=float)
                lon = a[:, 0] * deg
                lat = a[:, 1] * deg
                theta = n * (lon - l0)
                rho = np.sqrt(C - 2 * n * np.sin(lat)) / n
                xs.append(rho * np.sin(theta))
                ys.append(rho0 - rho * np.cos(theta))
    allx = np.concatenate(xs)
    ally = np.concatenate(ys)
    scale = min((MAP_W - 2 * MAP_PAD) / (allx.max() - allx.min()),
                (MAP_H - 2 * MAP_PAD) / (ally.max() - ally.min()))
    ox = (MAP_W - (allx.max() - allx.min()) * scale) / 2 - allx.min() * scale
    oy = (MAP_H - (ally.max() - ally.min()) * scale) / 2 + ally.max() * scale
    return n, C, rho0, l0, scale, ox, oy


def main() -> None:
    states = json.loads(STATES_JS.read_text().split("=", 1)[1].strip().rstrip(";"))
    n, C, rho0, l0, scale, ox, oy = albers_constants(states)
    deg = np.pi / 180

    df = pd.read_csv(ROOT / "data" / "analysis_dataset.csv", dtype={"tract": str})
    df = df.dropna(subset=["resident_ndvi", "mobility_ndvi", "diff_ndvi"]).reset_index(drop=True)

    gdf = gpd.read_file(SHAPEFILE)
    gdf["tract"] = gdf["tract"].astype(str).str.zfill(11)
    gdf = gdf.set_index("tract").loc[df["tract"]].reset_index()
    geom = gdf.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True)

    coords: list[int] = []
    ring_start: list[int] = [0]
    tract_ring_start: list[int] = [0]

    for shape in geom:
        if shape is None or shape.is_empty:
            tract_ring_start.append(len(ring_start) - 1)
            continue
        polys = [shape] if shape.geom_type == "Polygon" else list(shape.geoms)
        for poly in polys:
            for ring in [poly.exterior, *poly.interiors]:
                a = np.asarray(ring.coords, dtype=float)
                lon = a[:, 0] * deg
                lat = a[:, 1] * deg
                theta = n * (lon - l0)
                rho = np.sqrt(C - 2 * n * np.sin(lat)) / n
                x = (rho * np.sin(theta)) * scale + ox
                y = oy - (rho0 - rho * np.cos(theta)) * scale
                qx = np.rint(x * QUANT).astype(int).tolist()
                qy = np.rint(y * QUANT).astype(int).tolist()
                for xx, yy in zip(qx, qy):
                    coords.append(xx)
                    coords.append(yy)
                ring_start.append(len(coords) // 2)
        tract_ring_start.append(len(ring_start) - 1)

    payload = {
        "tract": df["tract"].tolist(),
        "rbe": df["resident_ndvi"].round(3).tolist(),
        "mbe": df["mobility_ndvi"].round(3).tolist(),
        "diff": df["diff_ndvi"].round(4).tolist(),
        "mhlth": [None if pd.isna(v) else round(float(v), 1) for v in df["mental_distress"]],
        "metro": (df["in_metro"].astype(str).str.strip() == "True").astype(int).tolist(),
        "coords": coords,
        "ringStart": ring_start,
        "tractRingStart": tract_ring_start,
    }
    OUT.write_text(
        "window.TRACT_SHAPES = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )
    print(f"{len(df):,} tracts, {len(ring_start) - 1:,} rings, "
          f"{len(coords) // 2:,} vertices, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
