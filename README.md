# Roller Coaster Exploratory Data Analysis (EDA)

Exploratory Data Analysis workflow in Python using `pandas`, `matplotlib`, and `seaborn` on `coaster_db.csv`.

## Project Files (`coaster_eda_lab/`)
- [`coaster_db.csv`](coaster_eda_lab/coaster_db.csv) — Raw roller coaster dataset (`1,087` rows × `56` columns).
- [`coaster_db_cleaned.csv`](coaster_eda_lab/coaster_db_cleaned.csv) — Cleaned and deduplicated dataset (`990` rows × `13` columns).
- [`coaster_eda.py`](coaster_eda_lab/coaster_eda.py) — Standalone Python script running all EDA steps and saving charts to `outputs/`.
- [`roller_coaster_eda.ipynb`](coaster_eda_lab/roller_coaster_eda.ipynb) — Executed Jupyter Notebook with inline tables and plots.

## Key Visualizations
![Univariate Plots](coaster_eda_lab/outputs/univariate_plots.png)
![Correlation Heatmap](coaster_eda_lab/outputs/correlation_heatmap.png)
![Fastest Locations](coaster_eda_lab/outputs/fastest_locations.png)

## How to Run
```bash
cd coaster_eda_lab
pip install pandas matplotlib seaborn jupyter
python coaster_eda.py
```
Or open the interactive notebook:
```bash
jupyter notebook roller_coaster_eda.ipynb
```
