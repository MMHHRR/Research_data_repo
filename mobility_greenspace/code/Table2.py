"""Reproduce Table 2: MBE effects by mean travel distance in vulnerable MSA groups."""

from __future__ import annotations

import json
import pandas as pd

from common import (
    ALL_COV,
    OUTCOME,
    RESULTS_JSON,
    TAB_DIR,
    load_analysis_data,
    render_table_jpg,
    standardize_df,
    update_results_json,
)
from Figure3 import fit_bin_interaction


def main() -> None:
    df = load_analysis_data()
    y_ok = df[OUTCOME].notna().values

    print("=== Table 2 / Section 3.4: Vulnerable MSA Groups by Travel Distance ===")
    msa_mask = (df["_metro"].values == 1) & y_ok
    df_msa = df.loc[msa_mask].reset_index(drop=True)
    df_msa_s = standardize_df(df_msa, ["mobility_ndvi", "mean_dist_km"] + ALL_COV)
    y_msa = df_msa[OUTCOME].values

    pq = pd.qcut(df_msa["poverty_pct"].fillna(df_msa["poverty_pct"].median()), 3, labels=False, duplicates="drop")
    aq = pd.qcut(df_msa["pct_65plus"].fillna(df_msa["pct_65plus"].median()), 3, labels=False, duplicates="drop")
    pov_hi = (pq == 2).values
    old_hi = (aq == 2).values
    no_veh = (
        df_msa["no_vehicle_pct"].fillna(df_msa["no_vehicle_pct"].median())
        > df_msa["no_vehicle_pct"].median()
    ).values

    dims = [
        ("High Poverty (%)", pov_hi, "poverty_pct"),
        ("High Aging (%)", old_hi, "pct_65plus"),
        ("Low Vehicle (%)", no_veh, "no_vehicle_pct"),
    ]
    dlabs = ["<20", "20-30", "30-50", ">=50"]
    table2_rows = []
    table2_payload = []
    disp_rows = []

    for dname, flag, drop_cov in dims:
        cov_model = [c for c in ALL_COV if c != drop_cov]
        res = fit_bin_interaction(
            df_msa.loc[flag].reset_index(drop=True),
            df_msa_s.loc[flag].reset_index(drop=True),
            y_msa[flag],
            "mean_dist_km",
            [20, 30, 50],
            cov_model,
        )
        table2_payload.append({"group": dname, "bins": dlabs, **res})
        disp = {"Vulnerable Group": dname}
        print(f"  {dname} (n={sum(res['n']):,}):")
        for i, lb in enumerate(dlabs):
            sig = "" if i == 0 else res["sig_ints"][i - 1]
            print(f"    {lb:<6} km (n={res['n'][i]:,}): {res['slope'][i]:+.3f} [{res['lo'][i]:+.3f}, {res['hi'][i]:+.3f}] {sig or 'Ref'}")
            disp[f"{lb} km"] = f"{res['slope'][i]:.3f}{sig}\n({res['lo'][i]:.3f}, {res['hi'][i]:.3f})"
            table2_rows.append(
                {
                    "group": dname,
                    "dist_bin": lb,
                    "n": res["n"][i],
                    "beta": res["slope"][i],
                    "ci_lo": res["lo"][i],
                    "ci_hi": res["hi"][i],
                    "interaction_p": None if i == 0 else res["p_ints"][i - 1],
                    "sig": sig,
                }
            )
        disp_rows.append(disp)

    pd.DataFrame(table2_rows).to_csv(TAB_DIR / "Table2.csv", index=False)
    render_table_jpg(
        pd.DataFrame(disp_rows),
        "Table 2. MBE Effects on Mental Distress by Mean Travel Distance in Vulnerable MSA Groups",
        TAB_DIR / "Table2.jpg",
    )

    prev = json.loads(RESULTS_JSON.read_text(encoding="utf-8")).get("section3_4", {}) if RESULTS_JSON.exists() else {}
    prev["table2"] = table2_payload
    update_results_json("section3_4", prev)


if __name__ == "__main__":
    main()
