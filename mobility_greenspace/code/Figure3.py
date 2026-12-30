"""Reproduce Figure 3: Activity-space moderation (MSA vs non-MSA)."""

from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from spreg import GM_Error

from common import (
    ALL_COV,
    FIG_DIR,
    OUTCOME,
    RESULTS_JSON,
    TAB_DIR,
    load_analysis_data,
    make_knn,
    setup_matplotlib,
    standardize_df,
    star,
    update_results_json,
)


def bin_flags(v: np.ndarray, edges: list[float]) -> list[np.ndarray]:
    bounds = (
        [(-np.inf, edges[0])]
        + [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
        + [(edges[-1], np.inf)]
    )
    return [((v >= a) & (v < b)).astype(float) for a, b in bounds]


def fit_bin_interaction(
    df_sub: pd.DataFrame,
    df_s_sub: pd.DataFrame,
    y_sub: np.ndarray,
    vcol: str,
    edges: list[float],
    cov_list: list[str],
) -> dict:
    """Fit SEM interaction model: MHLTH ~ MBE + D2..D4 + MBE*D2..D4 + covariates."""
    w2 = make_knn(df_sub, k=10)
    mbe = df_s_sub["mobility_ndvi"].values
    cov = [np.nan_to_num(df_s_sub[c].values, nan=0.0) for c in cov_list]
    v = df_sub[vcol].fillna(df_sub[vcol].median()).values
    flags = bin_flags(v, edges)
    k_bins = len(flags)
    dums = flags[1:]
    cols = [mbe] + dums + [mbe * d for d in dums] + cov
    lab_cols = (
        ["MBE"]
        + [f"D{i + 2}" for i in range(k_bins - 1)]
        + [f"MBE x D{i + 2}" for i in range(k_bins - 1)]
        + cov_list
    )
    x_mat = np.nan_to_num(np.column_stack(cols), nan=0.0)
    s = GM_Error(y_sub, x_mat, w=w2, name_y="mhlth", name_x=lab_cols, vm=True)
    b = np.asarray(s.betas).ravel()
    vm = np.asarray(s.vm)
    se = np.sqrt(np.diag(vm))
    z = np.asarray(s.z_stat)

    def sse(i: int, j: int | None = None) -> float:
        return float(se[i]) if j is None else float(np.sqrt(vm[i, i] + vm[j, j] + 2 * vm[i, j]))

    int_idx = [k_bins + (k - 1) for k in range(2, k_bins + 1)]
    slopes = [(float(b[1]), sse(1))] + [(float(b[1] + b[ii]), sse(1, ii)) for ii in int_idx]
    return {
        "slope": [round(x[0], 4) for x in slopes],
        "se": [round(x[1], 4) for x in slopes],
        "lo": [round(x[0] - 1.96 * x[1], 4) for x in slopes],
        "hi": [round(x[0] + 1.96 * x[1], 4) for x in slopes],
        "p_ints": [float(z[ii, 1]) for ii in int_idx],
        "sig_ints": [star(float(z[ii, 1])) for ii in int_idx],
        "n": [int(f.sum()) for f in flags],
    }


def main() -> None:
    setup_matplotlib()
    df = load_analysis_data()
    y_ok = df[OUTCOME].notna().values
    df_s = standardize_df(df, ["mobility_ndvi", "mean_dwell_min", "mean_dist_km"] + ALL_COV)
    y = df[OUTCOME].values

    specs = [
        ("(a) Time (mean dwell, min)", "mean_dwell_min", "dwell", [20, 25, 30]),
        ("(b) Space (mean dist, km)", "mean_dist_km", "dist", [20, 30, 50]),
    ]
    groups = [("MSA", 1), ("non-MSA", 0)]

    print("=== Figure 3 / Section 3.4: Activity-Space Moderation ===")
    fig3_payload = []
    fig3_rows = []
    for ptitle, vcol, tag, edges in specs:
        labs = (
            [f"<{edges[0]}"]
            + [f"{edges[i]}-{edges[i + 1]}" for i in range(len(edges) - 1)]
            + [f">={edges[-1]}"]
        )
        series = {}
        for gname, mflag in groups:
            sub_mask = (df["_metro"].values == mflag) & y_ok
            res = fit_bin_interaction(
                df.loc[sub_mask].reset_index(drop=True),
                df_s.loc[sub_mask].reset_index(drop=True),
                y[sub_mask],
                vcol,
                edges,
                ALL_COV,
            )
            series[gname] = res
            for i, lb in enumerate(labs):
                fig3_rows.append(
                    {
                        "dimension": tag,
                        "metro_group": gname,
                        "bin": lb,
                        "n": res["n"][i],
                        "slope": res["slope"][i],
                        "ci_lo": res["lo"][i],
                        "ci_hi": res["hi"][i],
                        "interaction_p": None if i == 0 else res["p_ints"][i - 1],
                        "interaction_sig": "Ref" if i == 0 else res["sig_ints"][i - 1],
                    }
                )
        fig3_payload.append({"title": ptitle, "tag": tag, "labs": labs, "series": series})

    pd.DataFrame(fig3_rows).to_csv(TAB_DIR / "Figure3.csv", index=False)

    ink = "#1a1a1a"
    hcol = {"MSA": "#2c7bb6", "non-MSA": "#d7191c"}
    bw = 0.36
    offs = {"MSA": -bw / 2, "non-MSA": bw / 2}
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 7.2))
    for ax, pdata in zip(axes, fig3_payload):
        xs = np.arange(len(pdata["labs"]))
        ax.axhline(0, color="#9e9e9e", lw=0.8, zorder=1)
        ax.axhline(-0.218, color="#adadad", lw=0.7, ls="--", zorder=1)
        for gname in ["MSA", "non-MSA"]:
            s_res = pdata["series"][gname]
            c = hcol[gname]
            xb = xs + offs[gname]
            ax.bar(
                xb,
                s_res["slope"],
                width=bw,
                color=c,
                alpha=0.75,
                yerr=[[s - l for s, l in zip(s_res["slope"], s_res["lo"])], [h - s for s, h in zip(s_res["slope"], s_res["hi"])]],
                capsize=3,
                error_kw={"ecolor": ink, "lw": 0.8},
                zorder=3,
            )
            for i, (sl, lo, hi) in enumerate(zip(s_res["slope"], s_res["lo"], s_res["hi"])):
                sig = "" if i == 0 else s_res["sig_ints"][i - 1]
                if pdata["tag"] == "dist" and gname == "non-MSA" and i == 0:
                    ylab, valign = sl - 0.05, "bottom"
                elif sl >= 0:
                    ylab, valign = hi + 0.012, "bottom"
                else:
                    ylab, valign = lo - 0.012, "top"
                ax.text(xb[i], ylab, f"{sl:+.3f}{sig}", ha="center", va=valign, fontsize=6, color=c)
        ax.set_xticks(xs)
        ax.set_xticklabels(pdata["labs"], fontsize=8)
        ax.set_ylabel("MBE simple slope (per SD)")
        ax.set_title(pdata["title"], fontsize=10, color=ink, pad=10)
        ax.margins(y=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        leg_bars = ax.legend(
            handles=[Patch(fc=hcol[g], ec="none", label=f"{g} (n={sum(pdata['series'][g]['n']):,})") for g in ["MSA", "non-MSA"]],
            frameon=False,
            fontsize=7,
            loc="lower right",
        )
        ax.legend(
            handles=[Line2D([0], [0], color="#adadad", ls="--", lw=0.9, label="MBE overall = -0.218")],
            frameon=False,
            fontsize=6.5,
            loc="upper left",
        )
        ax.add_artist(leg_bars)
        if pdata["tag"] == "dist":
            ax.set_ylim(-0.7, 0.35)

    plt.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.05, hspace=0.32)
    out_fig3 = FIG_DIR / "Figure3.jpg"
    plt.savefig(out_fig3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig3}")

    prev = json.loads(RESULTS_JSON.read_text(encoding="utf-8")).get("section3_4", {}) if RESULTS_JSON.exists() else {}
    prev["fig3"] = fig3_payload
    update_results_json("section3_4", prev)


if __name__ == "__main__":
    main()
