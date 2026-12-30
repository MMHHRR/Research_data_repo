"""Shared utilities for reproducing the main-text analyses."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
DEMO_DIR = BASE_DIR / "demo"
RESULTS_JSON = OUT_DIR / "results.json"

for d in (FIG_DIR, TAB_DIR, DEMO_DIR):
    d.mkdir(parents=True, exist_ok=True)

OUTCOME = "mental_distress"
ACS_COV = [
    "median_age",
    "median_income",
    "pop_density_sqmi",
    "pct_65plus",
    "pct_white_nh",
    "pct_black_nh",
    "pct_hispanic",
    "no_hs",
    "poverty_pct",
    "unemployment",
    "no_insurance",
    "no_vehicle_pct",
]
BEH_COV = ["smoking", "poor_sleep"]
ALL_COV = ACS_COV + BEH_COV


def load_analysis_data() -> pd.DataFrame:
    """Load the 82,890 CONUS census tracts with exposure, health, covariates, and centroids."""
    df = pd.read_csv(DATA_DIR / "analysis_dataset.csv", dtype={"tract": str})
    df = df.dropna(subset=["resident_ndvi", "mobility_ndvi", "diff_ndvi"]).reset_index(drop=True)
    cg = pd.read_csv(DATA_DIR / "tract_centroids.csv", dtype={"tract": str})
    df = df.merge(cg, on="tract", how="left").dropna(subset=["lat", "lon"]).reset_index(drop=True)
    df["_metro"] = (df["in_metro"].astype(str).str.strip() == "True").astype(int)
    return df


def wmean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(values, weights=weights))


def wstd(values: np.ndarray, weights: np.ndarray) -> float:
    s = np.asarray(values, dtype=float)
    m = np.average(s, weights=weights)
    return float(np.sqrt(np.average((s - m) ** 2, weights=weights)))


def standardize_df(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Population-weighted z-score standardization (weights = totalpop18plus)."""
    w = df["totalpop18plus"].values
    df_s = df.copy()
    for col in cols:
        v = df[col].values
        ok = ~np.isnan(v)
        if ok.sum() > 0:
            m = np.average(v[ok], weights=w[ok])
            s = wstd(v[ok], w[ok])
            df_s[col] = (v - m) / s
    return df_s


def make_knn(sub: pd.DataFrame, k: int = 10) -> libpysal.weights.KNN:
    """Row-standardized K-nearest-neighbor spatial weights on projected centroids."""
    lat0 = np.radians(39.0)
    x = sub["lon"].values * 111320.0 * np.cos(lat0)
    y = sub["lat"].values * 110540.0
    w = libpysal.weights.KNN(np.column_stack([x, y]), k=k)
    w.transform = "r"
    return w


def star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def setup_matplotlib() -> None:
    """Configure publication-style Matplotlib defaults."""
    font_path = DATA_DIR / "Graphik-Regular.ttf"
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = "Graphik"
    else:
        family = "DejaVu Sans"

    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 8,
            "axes.edgecolor": "#4d4d4d",
            "axes.linewidth": 0.7,
            "axes.labelcolor": "#1a1a1a",
            "text.color": "#1a1a1a",
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def update_results_json(section: str, payload: dict) -> None:
    """Persist structured results to outputs/results.json and demo/data.js."""
    data = {}
    if RESULTS_JSON.exists():
        data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    data[section] = payload
    RESULTS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    (DEMO_DIR / "data.js").write_text(
        "window.PAPER_RESULTS = " + json.dumps(data, indent=2) + ";\n",
        encoding="utf-8",
    )


def render_table_jpg(df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Render a clean publication-style table image (JPG)."""
    setup_matplotlib()
    nrows, ncols = df.shape
    fig_w = max(7.5, ncols * 1.45)
    fig_h = max(2.2, 0.9 + nrows * 0.42)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", pad=10)

    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.45)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#f1f5f9")
            cell.set_text_props(weight="bold", color="#1a1a1a")
        else:
            cell.set_facecolor("#ffffff")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
