import json, os, pandas as pd, numpy as np
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
f = os.path.join(d["hkust_raw_power"], "Chart PV_PVIGR_Data_03_Jul_2025_16_Jul_2025.csv")
x = pd.read_csv(f)
t = pd.to_datetime(x["Time"], format="%m/%d/%y, %I:%M %p")
c = "Optimizer 2.2.21- Production - Power (W)"
print("rows:", len(x), "| span:", t.min(), "->", t.max())
print("index step (min):", pd.Series(np.diff(t).astype("timedelta64[s]").astype(float)/60).mode().iloc[0])
print("present frac (all rows):", round(x[c].notna().mean(), 4))
tp = t[x[c].notna()]
g = pd.Series(np.diff(tp).astype("timedelta64[s]").astype(float)/60)
g = g[g < 60]
print("\ngap distribution between present samples:")
print(g.value_counts(normalize=True).sort_index().head(6).round(4).to_string())
print("\nmean cadence (min):", round(g.mean(), 3))
