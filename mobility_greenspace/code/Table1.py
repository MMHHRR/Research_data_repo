"""Reproduce Table 1 (Spatial Error Models) and Section 3.2 2SLS IV check."""

from __future__ import annotations

import numpy as np
import pandas as pd
from esda.moran import Moran
from scipy import sparse, stats
from scipy.spatial import cKDTree
from spreg import GM_Error, OLS

from common import (
    ALL_COV,
    DATA_DIR,
    OUTCOME,
    TAB_DIR,
    load_analysis_data,
    make_knn,
    render_table_jpg,
    standardize_df,
    star,
    update_results_json,
    wstd,
)


def fit_sem(df: pd.DataFrame, df_s: pd.DataFrame, w2, exposure_col: str, label: str) -> dict:
    """Fit GM_Error SEM for one exposure and compute spatial diagnostics."""
    y = df[OUTCOME].values
    x_cols = [exposure_col] + ALL_COV
    x_mat = np.nan_to_num(np.column_stack([df_s[c].values for c in x_cols]), nan=0.0)

    model = GM_Error(y, x_mat, w=w2, name_y="mhlth", name_x=[label] + ALL_COV, vm=True)
    ols = OLS(y, x_mat)

    b = float(np.asarray(model.betas).ravel()[1])
    se = float(np.asarray(model.std_err).ravel()[1])
    p = float(model.z_stat[1][1])
    lam = float(np.asarray(model.betas).ravel()[-1])

    u = np.asarray(model.u).ravel()
    eps = u - lam * np.asarray(w2.sparse.dot(u)).ravel()
    mi = Moran(eps, w2, permutations=99)

    w_pop = df["totalpop18plus"].values
    exp_sd = wstd(df[exposure_col].values, w_pop)
    b_per_01 = b * (0.1 / exp_sd)
    se_per_01 = se * (0.1 / exp_sd)

    return {
        "model": label,
        "exposure_col": exposure_col,
        "n_obs": int(len(y)),
        "beta": round(b, 4),
        "se": round(se, 4),
        "ci_lo": round(b - 1.96 * se, 4),
        "ci_hi": round(b + 1.96 * se, 4),
        "p_value": float(p),
        "sig": star(p),
        "beta_per_01_ndvi": round(b_per_01, 4),
        "ci_lo_01": round(b_per_01 - 1.96 * se_per_01, 4),
        "ci_hi_01": round(b_per_01 + 1.96 * se_per_01, 4),
        "lambda": round(lam, 4),
        "moran_i": round(float(mi.I), 4),
        "moran_p": round(float(mi.p_sim), 4),
        "aic": int(round(float(ols.aic))),
    }


def conley_meat(A: np.ndarray, u: np.ndarray, tree: cKDTree, coords: np.ndarray, cutoff_km: float) -> np.ndarray:
    """Bartlett-kernel spatial HAC meat accumulated block-wise."""
    n, k = A.shape
    block = 2000 if cutoff_km <= 250 else 1500
    ag = A * u[:, None]
    meat = np.zeros((k, k))
    for s in range(0, n, block):
        e = min(s + block, n)
        pairs = cKDTree(coords[s:e]).sparse_distance_matrix(tree, cutoff_km, output_type="ndarray")
        d = pairs["v"]
        keep = pairs["j"] > s + pairs["i"]
        rows = pairs["i"][keep].astype(np.int64)
        cols = pairs["j"][keep].astype(np.int64)
        vals = (1.0 - d[keep] / cutoff_km).astype(np.float64)
        kmat = sparse.csr_matrix((vals, (rows, cols)), shape=(e - s, n))
        meat += 2.0 * (ag[s:e].T @ (kmat @ ag))
        meat += ag[s:e].T @ ag[s:e]
    return meat


def run_2sls_iv(df: pd.DataFrame) -> dict:
    """Run 2SLS with precipitation IV and Conley spatial-HAC SEs."""
    ppt = pd.read_parquet(DATA_DIR / "ppt_weekly_mean.parquet")
    ppt["year"] = pd.to_datetime(ppt["week"]).dt.year
    ppt_yr = ppt[ppt["year"] == 2023].groupby("county_fips")["ppt_mean"].mean()
    df_iv = df.copy()
    df_iv["county_fips"] = df_iv["tract"].str[:5]
    df_iv["ppt_iv"] = df_iv["county_fips"].map(ppt_yr)

    ok = df_iv["ppt_iv"].notna() & df_iv[OUTCOME].notna()
    sub = df_iv.loc[ok].reset_index(drop=True)
    sub_s = standardize_df(sub, ["mobility_ndvi", "ppt_iv"] + ALL_COV)

    y = sub[OUTCOME].values.astype(float)
    cov_mat = np.nan_to_num(np.column_stack([sub_s[c].values for c in ALL_COV]), nan=0.0)
    ones = np.ones((len(sub), 1))
    mbe = np.nan_to_num(sub_s["mobility_ndvi"].values[:, None], nan=0.0)
    iv = np.nan_to_num(sub_s["ppt_iv"].values[:, None], nan=0.0)

    X = np.hstack([ones, mbe, cov_mat])
    Z = np.hstack([ones, iv, cov_mat])

    ztzi = np.linalg.inv(Z.T @ Z)
    pzx = Z @ (ztzi @ (Z.T @ X))
    xhx = pzx.T @ X
    b = np.linalg.solve(xhx, pzx.T @ y)
    u = y - X @ b
    beta_iv = float(b[1])

    lat0 = np.radians(39.0)
    coords = np.column_stack([sub["lon"].values * 111.320 * np.cos(lat0), sub["lat"].values * 110.540])
    tree = cKDTree(coords)
    xhx_inv = np.linalg.inv(xhx)

    bw_results = []
    for cutoff in [50, 100, 250, 500]:
        meat = conley_meat(pzx, u, tree, coords, cutoff)
        vcov = xhx_inv @ meat @ xhx_inv
        se = float(np.sqrt(vcov[1, 1]))
        pval = float(2 * (1 - stats.norm.cdf(abs(beta_iv / se))))
        bw_results.append(
            {
                "cutoff_km": cutoff,
                "beta": round(beta_iv, 4),
                "se": round(se, 4),
                "ci_lo": round(beta_iv - 1.96 * se, 4),
                "ci_hi": round(beta_iv + 1.96 * se, 4),
                "p_value": pval,
            }
        )

    return {"n_obs": int(len(sub)), "beta": round(beta_iv, 4), "bandwidths": bw_results}


def main() -> None:
    df = load_analysis_data()
    df = df.loc[df[OUTCOME].notna()].reset_index(drop=True)
    df_s = standardize_df(df, ["resident_ndvi", "mobility_ndvi", "diff_ndvi"] + ALL_COV)

    print("=== Table 1 / Section 3.2: Spatial Error Models ===")
    w2 = make_knn(df, k=10)
    m1 = fit_sem(df, df_s, w2, "resident_ndvi", "M1 (RBE)")
    m2 = fit_sem(df, df_s, w2, "mobility_ndvi", "M2 (MBE)")

    tab1 = pd.DataFrame([m1, m2])
    tab1.to_csv(TAB_DIR / "Table1.csv", index=False)

    disp = pd.DataFrame(
        [
            {
                "Model": m["model"],
                "Beta (95% CI)": f"{m['beta']:.3f}{m['sig']} ({m['ci_lo']:.3f}, {m['ci_hi']:.3f})",
                "Per 0.1 NDVI": f"{m['beta_per_01_ndvi']:.3f}",
                "Controls": "Yes (14)",
                "N": f"{m['n_obs']:,}",
                "Lambda": f"{m['lambda']:.3f}",
                "Moran's I": f"{m['moran_i']:.3f} (p={m['moran_p']:.3f})",
                "AIC": f"{m['aic']:,}",
            }
            for m in (m1, m2)
        ]
    )
    render_table_jpg(disp, "Table 1. Spatial Error Models (SEM) of Mental Distress on Green Space Exposure", TAB_DIR / "Table1.jpg")

    for m in (m1, m2):
        print(
            f"{m['model']:<10} | beta={m['beta']:+.3f} [{m['ci_lo']:+.3f}, {m['ci_hi']:+.3f}] {m['sig']} | "
            f"per 0.1 NDVI={m['beta_per_01_ndvi']:+.3f} | lambda={m['lambda']:.3f} | "
            f"Moran's I={m['moran_i']:.3f} (p={m['moran_p']:.3f}) | AIC={m['aic']:,}"
        )

    print("\nRunning 2SLS Precipitation IV check (Conley spatial-HAC)...")
    iv_res = run_2sls_iv(df)
    pd.DataFrame(iv_res["bandwidths"]).to_csv(TAB_DIR / "Table1_IV.csv", index=False)
    for row in iv_res["bandwidths"]:
        print(
            f"  Conley {row['cutoff_km']:>3} km: beta={row['beta']:+.3f} "
            f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}] (SE={row['se']:.4f})"
        )

    update_results_json(
        "section3_2",
        {
            "table1": [m1, m2],
            "rbe_to_mbe_ratio_sd": round(abs(m1["beta"]) / abs(m2["beta"]), 4),
            "rbe_to_mbe_ratio_01ndvi": round(abs(m1["beta_per_01_ndvi"]) / abs(m2["beta_per_01_ndvi"]), 4),
            "iv_2sls": iv_res,
        },
    )


if __name__ == "__main__":
    main()
