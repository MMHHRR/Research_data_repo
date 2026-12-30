"""Reproduce Figure 2 and Section 3.3: Stratified RBE and MBE associations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.patches import Patch
from spreg import GM_Error

from common import (
    ALL_COV,
    FIG_DIR,
    OUTCOME,
    TAB_DIR,
    load_analysis_data,
    make_knn,
    setup_matplotlib,
    standardize_df,
    star,
    update_results_json,
)


def tertile(v: np.ndarray) -> list[tuple[str, np.ndarray]]:
    q = pd.qcut(v, 3, labels=False, duplicates="drop")
    return [("Low", q == 0), ("Middle", q == 1), ("High", q == 2)]


def halve(v: np.ndarray, lab_lo: str, lab_hi: str) -> list[tuple[str, np.ndarray]]:
    med = np.median(v)
    return [(lab_lo, v <= med), (lab_hi, v > med)]


def main() -> None:
    setup_matplotlib()
    df = load_analysis_data()
    y_ok = df[OUTCOME].notna().values
    df_s = standardize_df(df, ["resident_ndvi", "mobility_ndvi"] + ALL_COV)
    y = df[OUTCOME].values

    minority = (100.0 - df["pct_white_nh"].fillna(df["pct_white_nh"].median())).values
    veh = df["no_vehicle_pct"].fillna(df["no_vehicle_pct"].median()).values
    ins = df["no_insurance"].fillna(df["no_insurance"].median()).values
    metro = df["_metro"].values == 1

    panels = [
        (
            "(a) Economic",
            [
                ("Poverty", tertile(df["poverty_pct"].fillna(df["poverty_pct"].median()).values), "poverty_pct"),
                ("Unemployment", tertile(df["unemployment"].fillna(df["unemployment"].median()).values), "unemployment"),
            ],
        ),
        (
            "(b) Demographic",
            [
                ("Aging (65+)", tertile(df["pct_65plus"].fillna(df["pct_65plus"].median()).values), "pct_65plus"),
                ("Minority (non-White)", tertile(minority), "pct_white_nh"),
            ],
        ),
        (
            "(c) Living conditions",
            [
                ("Metro status", [("MSA", metro), ("non-MSA", ~metro)], None),
                ("Vehicle access", halve(veh, "with vehicle", "no vehicle"), "no_vehicle_pct"),
                ("Insurance", halve(ins, "insured", "uninsured"), "no_insurance"),
            ],
        ),
    ]

    print("=== Figure 2 / Section 3.3: Stratified SEM Effects ===")
    rows = []
    for pname, specs in panels:
        for gname, groups, drop_cov in specs:
            cov_model = [c for c in ALL_COV if c != drop_cov]
            for glab, gflag in groups:
                gm = gflag & y_ok
                ts = df.loc[gm].reset_index(drop=True)
                dss = df_s.loc[gm].reset_index(drop=True)
                w2 = make_knn(ts, k=10)
                for ex, exp_lab in [("resident_ndvi", "RBE"), ("mobility_ndvi", "MBE")]:
                    x_mat = np.nan_to_num(
                        np.column_stack([dss[ex].values] + [dss[c].values for c in cov_model]),
                        nan=0.0,
                    )
                    s = GM_Error(y[gm], x_mat, w=w2, name_y="mhlth", name_x=[exp_lab] + cov_model, vm=True)
                    b = float(np.asarray(s.betas).ravel()[1])
                    se = float(np.sqrt(np.diag(np.asarray(s.vm)))[1])
                    p = float(np.asarray(s.z_stat)[1, 1])
                    rows.append(
                        {
                            "panel": pname,
                            "group": gname,
                            "label": glab,
                            "exposure": exp_lab,
                            "n": int(gm.sum()),
                            "beta": round(b, 4),
                            "se": round(se, 4),
                            "ci_lo": round(b - 1.96 * se, 4),
                            "ci_hi": round(b + 1.96 * se, 4),
                            "p_value": float(p),
                            "sig": star(p),
                        }
                    )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TAB_DIR / "Figure2.csv", index=False)
    print(res_df[["panel", "group", "label", "exposure", "n", "beta", "ci_lo", "ci_hi", "sig"]].to_string(index=False))

    update_results_json("section3_3", {"strata": rows})

    ink = "#1a1a1a"
    pal = {
        ("(a) Economic", "Poverty"): "#1f77b4",
        ("(a) Economic", "Unemployment"): "#6baed6",
        ("(b) Demographic", "Aging (65+)"): "#d62728",
        ("(b) Demographic", "Minority (non-White)"): "#ff7f0e",
        ("(c) Living conditions", "Metro status"): "#17becf",
        ("(c) Living conditions", "Vehicle access"): "#2ca02c",
        ("(c) Living conditions", "Insurance"): "#9467bd",
    }

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 5.2))
    bw = 0.36
    for ax, (pname, specs) in zip(axes, panels):
        sub = res_df[res_df["panel"] == pname]
        x = 0.0
        positions, xtick = [], []
        for gname, groups, _ in specs:
            base = pal[(pname, gname)]
            for glab, _ in groups:
                positions.append(x)
                xtick.append(f"{gname.split(' ')[0]}\n{glab}")
                for ex, off in [("RBE", -bw / 2 - 0.02), ("MBE", bw / 2 + 0.02)]:
                    r = sub[(sub["group"] == gname) & (sub["label"] == glab) & (sub["exposure"] == ex)]
                    b, se = r["beta"].iloc[0], r["se"].iloc[0]
                    fc = mcolors.to_rgba(base, alpha=0.35 if ex == "RBE" else 0.65)
                    ec = mcolors.to_rgba(base, alpha=0.75) if ex == "RBE" else "none"
                    ax.bar(
                        x + off,
                        b,
                        width=bw,
                        color=fc,
                        edgecolor=ec,
                        linewidth=1.0 if ex == "RBE" else 0.0,
                        yerr=1.96 * se,
                        capsize=1.8,
                        error_kw={"ecolor": ink, "lw": 0.6, "capthick": 0.6},
                    )
                    cap = 1.96 * se
                    ylab = b + cap + 0.016 if b >= 0 else b - cap - 0.016
                    ax.text(
                        x + off,
                        ylab,
                        f"{b:.3f}",
                        ha="center",
                        va="bottom" if b >= 0 else "top",
                        fontsize=6.5,
                        color=ink,
                    )
                x += 1.0
            x += 0.9
        ax.axhline(0, color="#9e9e9e", lw=0.8, ls="--")
        ax.set_xticks(positions)
        ax.set_xticklabels(xtick, fontsize=8)
        ax.set_ylabel("Coefficient (beta)")
        ax.set_title(pname, fontsize=10, color=ink, pad=6)
        ax.margins(x=0.02, y=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    handles = [
        Patch(fc="#b2b2b2", alpha=0.40, label="RBE", edgecolor="#808080"),
        Patch(fc="#b2b2b2", alpha=0.85, label="MBE"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_fig = FIG_DIR / "Figure2.jpg"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
