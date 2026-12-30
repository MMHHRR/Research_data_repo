"""Reproduce Figure 1 and Section 3.1 descriptive statistics."""

from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from shapely.geometry import Point

from common import (
    DATA_DIR,
    FIG_DIR,
    TAB_DIR,
    load_analysis_data,
    setup_matplotlib,
    update_results_json,
    wmean,
    wstd,
)

CONUS_EXCL = {"02", "15", "60", "66", "69", "72", "78"}

FIPS_TO_ABBR = {
    1: "AL", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC",
    12: "FL", 13: "GA", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY",
    22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO",
    30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC",
    38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD",
    47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI",
    56: "WY",
}


def main() -> None:
    setup_matplotlib()
    df = load_analysis_data()
    w = df["totalpop18plus"].values

    rbe = df["resident_ndvi"].values
    mbe = df["mobility_ndvi"].values
    diff = df["diff_ndvi"].values

    rbe_wmean, rbe_wsd = wmean(rbe, w), wstd(rbe, w)
    mbe_wmean, mbe_wsd = wmean(mbe, w), wstd(mbe, w)
    diff_wmean, diff_wsd = wmean(diff, w), wstd(diff, w)

    overest_weighted_pct = 100.0 * (rbe_wmean - mbe_wmean) / mbe_wmean
    overest_unweighted_pct = 100.0 * (rbe.mean() - mbe.mean()) / mbe.mean()

    f_stat = float(np.var(rbe, ddof=1) / np.var(mbe, ddof=1))
    f_pval = float(2 * min(
        stats.f.cdf(f_stat, len(rbe) - 1, len(mbe) - 1),
        1 - stats.f.cdf(f_stat, len(rbe) - 1, len(mbe) - 1),
    ))

    ols_fit = sm.OLS(rbe, sm.add_constant(mbe)).fit()
    slope = float(ols_fit.params[1])
    intercept = float(ols_fit.params[0])
    r2 = float(ols_fit.rsquared)

    zones = [("West", -126, -100), ("Central", -100, -90), ("East", -90, -66)]
    zone_stats = []
    for zname, lo, hi in zones:
        sub = df[(df["lon"] >= lo) & (df["lon"] < hi)]
        pct = 100.0 * (sub["resident_ndvi"].mean() - sub["mobility_ndvi"].mean()) / sub["mobility_ndvi"].mean()
        zone_stats.append(
            {
                "zone": zname,
                "lon_range": [lo, hi],
                "n_tracts": int(len(sub)),
                "rbe_mean": round(float(sub["resident_ndvi"].mean()), 4),
                "mbe_mean": round(float(sub["mobility_ndvi"].mean()), 4),
                "overestimation_pct": round(float(pct), 2),
            }
        )

    ov_rows = []
    for col, lab in [("resident_ndvi", "RBE"), ("mobility_ndvi", "MBE"), ("diff_ndvi", "RBE-MBE")]:
        v = df[col].values
        ov_rows.append(
            {
                "Variable": lab,
                "Weighted_Mean": round(wmean(v, w), 4),
                "Weighted_SD": round(wstd(v, w), 4),
                "Unweighted_Mean": round(float(v.mean()), 4),
                "Unweighted_SD": round(float(v.std(ddof=1)), 4),
                "Min": round(float(v.min()), 4),
                "P25": round(float(np.percentile(v, 25)), 4),
                "Median": round(float(np.median(v)), 4),
                "P75": round(float(np.percentile(v, 75)), 4),
                "Max": round(float(v.max()), 4),
            }
        )
    pd.DataFrame(ov_rows).to_csv(TAB_DIR / "Figure1_stats.csv", index=False)

    print("=== Figure 1 / Section 3.1: Exposure Discrepancy ===")
    print(f"N tracts: {len(df):,} (MSA: {int(df['_metro'].sum()):,}, non-MSA: {int((df['_metro'] == 0).sum()):,})")
    print(f"RBE weighted mean={rbe_wmean:.3f} (SD={rbe_wsd:.3f}) | MBE weighted mean={mbe_wmean:.3f} (SD={mbe_wsd:.3f})")
    print(f"Overestimation: weighted={overest_weighted_pct:.1f}%, unweighted={overest_unweighted_pct:.1f}%")
    print(f"Variance-ratio F={f_stat:.3f}, p={f_pval:.2e} | OLS RBE~MBE: slope={slope:.3f}, R2={r2:.3f}")

    df["lon_bin"] = pd.cut(df["lon"], bins=np.linspace(-126, -66, 61))
    tr = df.groupby("lon_bin", observed=False)["diff_ndvi"].agg(["mean", "sem", "count"]).reset_index()
    tr["lon_mid"] = [iv.mid for iv in tr["lon_bin"]]
    tr = tr.dropna(subset=["mean", "sem"])
    transect_data = [
        {
            "lon": round(float(row["lon_mid"]), 2),
            "mean": round(float(row["mean"]), 5),
            "ci": round(float(1.96 * row["sem"]), 5),
            "n": int(row["count"]),
        }
        for _, row in tr.iterrows()
    ]

    rng = np.random.default_rng(42)
    idx = rng.choice(len(df), size=min(2500, len(df)), replace=False)
    sample_pts = [
        {
            "mbe": round(float(df["mobility_ndvi"].iloc[i]), 4),
            "rbe": round(float(df["resident_ndvi"].iloc[i]), 4),
            "diff": round(float(df["diff_ndvi"].iloc[i]), 4),
            "metro": int(df["_metro"].iloc[i]),
            "mhlth": round(float(df["mental_distress"].iloc[i]), 2) if pd.notna(df["mental_distress"].iloc[i]) else None,
        }
        for i in idx
    ]

    state_grp = (
        df.groupby("state", as_index=False)
        .agg(
            n_tracts=("tract", "count"),
            rbe_mean=("resident_ndvi", "mean"),
            mbe_mean=("mobility_ndvi", "mean"),
            diff_mean=("diff_ndvi", "mean"),
            mhlth_mean=("mental_distress", "mean"),
        )
    )
    state_grp["overest_pct"] = 100.0 * (state_grp["rbe_mean"] - state_grp["mbe_mean"]) / state_grp["mbe_mean"]
    state_grp["abbr"] = state_grp["state"].astype(int).map(FIPS_TO_ABBR)
    state_grp.to_csv(TAB_DIR / "Figure1_states.csv", index=False)

    state_summary = [
        {
            "abbr": row["abbr"],
            "n_tracts": int(row["n_tracts"]),
            "rbe": round(float(row["rbe_mean"]), 4),
            "mbe": round(float(row["mbe_mean"]), 4),
            "diff": round(float(row["diff_mean"]), 4),
            "overest_pct": round(float(row["overest_pct"]), 2),
            "mhlth": round(float(row["mhlth_mean"]), 2),
        }
        for _, row in state_grp.dropna(subset=["abbr"]).iterrows()
    ]

    map_idx = rng.choice(len(df), size=min(3500, len(df)), replace=False)
    map_points = [
        {
            "tract": str(df["tract"].iloc[i]),
            "lat": round(float(df["lat"].iloc[i]), 3),
            "lon": round(float(df["lon"].iloc[i]), 3),
            "rbe": round(float(df["resident_ndvi"].iloc[i]), 3),
            "mbe": round(float(df["mobility_ndvi"].iloc[i]), 3),
            "diff": round(float(df["diff_ndvi"].iloc[i]), 4),
            "mhlth": round(float(df["mental_distress"].iloc[i]), 1) if pd.notna(df["mental_distress"].iloc[i]) else None,
            "metro": int(df["_metro"].iloc[i]),
        }
        for i in map_idx
    ]

    update_results_json(
        "section3_1",
        {
            "n_tracts": int(len(df)),
            "n_msa": int(df["_metro"].sum()),
            "n_non_msa": int((df["_metro"] == 0).sum()),
            "rbe_weighted_mean": round(rbe_wmean, 4),
            "rbe_weighted_sd": round(rbe_wsd, 4),
            "mbe_weighted_mean": round(mbe_wmean, 4),
            "mbe_weighted_sd": round(mbe_wsd, 4),
            "diff_weighted_mean": round(diff_wmean, 4),
            "diff_weighted_sd": round(diff_wsd, 4),
            "overestimation_weighted_pct": round(overest_weighted_pct, 2),
            "overestimation_unweighted_pct": round(overest_unweighted_pct, 2),
            "f_stat": round(f_stat, 4),
            "f_pval": f_pval,
            "ols_slope": round(slope, 4),
            "ols_intercept": round(intercept, 4),
            "ols_r2": round(r2, 4),
            "zones": zone_stats,
            "transect": transect_data,
            "scatter_sample": sample_pts,
            "state_summary": state_summary,
            "map_points": map_points,
            "descriptive_table": ov_rows,
        },
    )

    shp_path = DATA_DIR / "tract_2020.shp"
    if shp_path.exists():
        print("Rendering Figure1.jpg...")
        gdf = gpd.read_file(shp_path)
        gdf["tract"] = gdf["tract"].astype(str).str.zfill(11)
        plot_df = gdf.merge(df[["tract", "resident_ndvi", "mobility_ndvi", "diff_ndvi"]], on="tract", how="inner")
        plot_df = plot_df[~plot_df["tract"].str[:2].isin(CONUS_EXCL)].to_crs("EPSG:5070")

        ink = "#1a1a1a"
        fig = plt.figure(figsize=(9.5, 4.0))
        gs = fig.add_gridspec(2, 2, width_ratios=[2.5, 1], height_ratios=[2.5, 1], hspace=0.8, wspace=0.05)
        axa = fig.add_subplot(gs[:, 0])
        axb = fig.add_subplot(gs[0, 1])
        axap = fig.add_subplot(gs[1, 1])

        plot_df.plot(column="diff_ndvi", cmap="RdBu", linewidth=0, ax=axa)
        axa.set_title("(a) RBE - MBE", fontsize=9, color=ink)
        axa.set_axis_off()
        cb = fig.colorbar(axa.collections[0], ax=axa, orientation="horizontal", shrink=0.1, aspect=30, pad=0.03)
        cb.outline.set_edgecolor("none")
        pa = axa.get_position()
        cb.ax.set_position([pa.x0 + 0.02, pa.y0 + 0.08, 0.30 * pa.width, 0.04 * pa.height])

        cities = [
            ("New York", (-74.01, 40.71), 90000.0),
            ("Los Angeles", (-118.24, 34.05), 90000.0),
            ("Chicago", (-87.63, 41.88), 90000.0),
            ("Houston", (-95.37, 29.76), 90000.0),
        ]
        cc = gpd.GeoSeries([Point(lon, lat) for _, (lon, lat), _ in cities], crs="EPSG:4326").to_crs("EPSG:5070")
        for i, (nm, _, hw) in enumerate(cities):
            cx, cy = cc.iloc[i].x, cc.iloc[i].y
            sub = plot_df.cx[cx - hw : cx + hw, cy - hw : cy + hw]
            if nm == "Los Angeles":
                lat = sub.geometry.centroid.to_crs("EPSG:4326").y
                sub = sub[lat >= 33.5]
            ax_in = fig.add_axes([0.17 + i * 0.1, 0.05, 0.15, 0.15])
            sub.plot(column="diff_ndvi", cmap="RdBu", linewidth=0, ax=ax_in)
            ax_in.text(0.5, 1.2, nm, transform=ax_in.transAxes, ha="center", va="top", fontsize=8, color=ink)
            ax_in.set_axis_off()

        axb.scatter(mbe, rbe, s=1.0, c=diff, cmap="RdBu", alpha=0.65, linewidths=0)
        lo_v, hi_v = min(mbe.min(), rbe.min()), max(mbe.max(), rbe.max())
        axb.plot([lo_v, hi_v], [lo_v, hi_v], ls="--", color="#4d4d4d", lw=0.9, zorder=1)
        xs = np.linspace(mbe.min(), mbe.max(), 50)
        axb.plot(xs, intercept + slope * xs, color="#2f4c6d", lw=1)
        axb.text(0.05, 0.88, f"slope={slope:.3f}  R$^2$={r2:.3f}", transform=axb.transAxes, fontsize=7.5)
        axb.set_xlabel("MBE")
        axb.set_ylabel("RBE")
        axb.set_title("(b) Correlation analysis", fontsize=9, color=ink)
        for sp in ("top", "right"):
            axb.spines[sp].set_visible(False)

        xc = [d["lon"] for d in transect_data]
        ym = np.array([d["mean"] for d in transect_data])
        yc = np.array([d["ci"] for d in transect_data])
        axap.plot(xc, ym, color="#2f4c6d", lw=1)
        axap.fill_between(xc, ym - yc, ym + yc, color="#2f4c6d", alpha=0.25, edgecolor="none")
        axap.axhline(0, color="#4d4d4d", lw=0.7, ls="--")
        for b in (-100, -90):
            axap.axvline(b, color="#9e9e9e", lw=0.7, ls=":")
        for zs in zone_stats:
            lo, hi = zs["lon_range"]
            axap.text((lo + hi) / 2, 0.94, f"{zs['overestimation_pct']:.1f}%",
                      transform=axap.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=ink)
        axap.set_xlabel("Longitude")
        axap.set_ylabel("RBE - MBE")
        axap.set_title("(c) East-west transect (95% CI)", fontsize=9, color=ink)
        for sp in ("top", "right"):
            axap.spines[sp].set_visible(False)

        out_fig = FIG_DIR / "Figure1.jpg"
        plt.savefig(out_fig, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
