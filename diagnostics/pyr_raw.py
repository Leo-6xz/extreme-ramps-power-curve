import json, os, pandas as pd
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
x = pd.ExcelFile(os.path.join(d["hkust_raw_micro"], "Time3.xlsx")).parse("dev9010F240100001")
x["DateTime"] = pd.to_datetime(x["DateTime"])
c = [k for k in x.columns if "Pyranometer" in k]
print("span:", x.DateTime.min(), "->", x.DateTime.max())
print(x[c].describe().round(3).to_string())
print("\nnonzero fraction:")
print((x[c] != 0).mean().round(4).to_string())
print("\nmidday sample:")
print(x[(x.DateTime.dt.hour == 12)][["DateTime"] + c].head(8).to_string())
