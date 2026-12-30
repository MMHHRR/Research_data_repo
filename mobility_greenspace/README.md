# Main-Text Reproduction Package & Interactive Demo

**Paper:** *Daily mobility shapes unequal mental health benefits of green space*  
**Sample:** 82,890 census tracts in the contiguous United States (68,220 MSA; 14,670 non-MSA)

> **Large dataset:** `data/analysis_dataset.csv` (~24 MB) is stored on Google Drive
> rather than in Git. Download it and place it at `data/analysis_dataset.csv`
> before running the reproduction scripts:
> https://drive.google.com/file/d/1hhWP_C9G9Z_OLyic__nsF9xvzkWr-Jeb/view?usp=sharing
>
> The file has 82,905 tract rows. Fifteen lack exposure values and are dropped
> by `load_analysis_data()`, leaving the 82,890 complete-case tracts used in
> every analysis.

---

## Folder Structure

```
mobility_greenspace/
├── README.md
├── requirements.txt
├── data/
│   ├── analysis_dataset.csv        # Google Drive — see above; 82,905 rows, 82,890 complete-case tracts
│   ├── tract_centroids.csv         # Tract lat/lon centroids for KNN spatial weights & Conley SEs
│   ├── ppt_weekly_mean.parquet     # PRISM county-level precipitation (2SLS IV check)
│   └── Graphik-Regular.ttf         # Publication figure font (optional)
├── code/
│   ├── common.py                   # Shared data loading, standardization, KNN weights, table/JSON helpers
│   ├── Figure1.py                  # Section 3.1 + Figure1.jpg + Figure1_stats.csv + Figure1_states.csv
│   ├── Table1.py                   # Section 3.2 + Table1.csv + Table1.jpg + Table1_IV.csv
│   ├── Figure2.py                  # Section 3.3 + Figure2.jpg + Figure2.csv
│   ├── Figure3.py                  # Section 3.4 + Figure3.jpg + Figure3.csv
│   ├── Table2.py                   # Section 3.4 + Table2.csv + Table2.jpg
│   ├── build_tract_shapes.py       # Simplified tract polygons → demo/tract_shapes.js
│   └── run_all.py                  # Runs all scripts sequentially
├── outputs/
│   ├── figures/                    # Figure1.jpg, Figure2.jpg, Figure3.jpg
│   ├── tables/                     # Table1.csv, Table1.jpg, Table2.csv, Table2.jpg, etc.
│   └── results.json                # Machine-readable summary of all reproduced results
└── demo/
    ├── index.html                  # Interactive map (open directly in any browser)
    ├── styles.css
    ├── app.js                      # Map, measure switches and tract/state details
    ├── data.js                     # Auto-generated from outputs/results.json
    ├── tract_shapes.js             # 82,890 simplified tract polygons + map values
    ├── states_geo.js               # State boundary polygons for the map
    └── vendor/fonts/               # Local fonts (the page makes no network requests)
```

---

## How to Reproduce All Main-Text Results

From this folder:

```bash
python -m pip install -r requirements.txt
python code/run_all.py
```

Or run individual items:

```bash
python code/Figure1.py
python code/Table1.py
python code/Figure2.py
python code/Figure3.py
python code/Table2.py
```

---

## Interactive Demo

Open `demo/index.html` directly in any web browser, or serve locally:

```bash
python3 -m http.server 8080 --directory demo
```

The map shows all 82,890 census-tract polygons (canvas-rendered, simplified for the web).
Switch the colouring between
RBE − MBE, RBE, MBE and mental distress; switch
between tracts and the 49 state summaries; hover for a preview and
click any tract or state to open its detail card. The current measure’s
distribution histogram is always visible; its black line marks the national
mean in the overview and the selected tract/state after a click. The page is
self-contained — all fonts are vendored and no network requests are made.

The browser polygons are rebuilt from the full `tract_2020.shp` with:

```bash
python code/build_tract_shapes.py
```

That rebuild step needs the original `tract_2020.shp` at
`../us_research/data/tract_2020.shp`; the generated `demo/tract_shapes.js` is
already included, so opening the demo does not require the shapefile.

Zoom with the +/− buttons or the scroll wheel, drag to pan, and use the State
dropdown to jump to a state (the US button resets the view).
