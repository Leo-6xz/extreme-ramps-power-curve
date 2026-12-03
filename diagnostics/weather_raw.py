import json, os, pandas as pd, numpy as np
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
for fn in sorted(os.listdir(d["hkust_raw_weather"])):
    x = pd.read_csv(os.path.join(d["hkust_raw_weather"], fn), nrows=200000)
    print(f"\n=== {fn}  rows={len(x)}  cols={list(x.columns)}")
    print(x.head(3).to_string())
