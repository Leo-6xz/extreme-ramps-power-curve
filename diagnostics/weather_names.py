import json, os, pandas as pd, sys
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
m = d["hkust_merged"]
f = os.path.join(m, "weather", "weather_merged.csv")
cols = list(pd.read_csv(f, nrows=0).columns)
print(f"{len(cols)} columns in weather_merged.csv:")
for c in cols:
    print("   ", c)
e = os.path.join(os.path.dirname(m), "extracted", "weather", "USTAWS_Weather.csv")
if os.path.exists(e):
    ec = list(pd.read_csv(e, nrows=0).columns)
    print(f"\n{len(ec)} columns in extracted USTAWS_Weather.csv:")
    for c in ec:
        print("   ", c)
    print("\nin extracted but not merged:", sorted(set(ec) - set(cols)))
