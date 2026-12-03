import json, os, pandas as pd, numpy as np
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
x = pd.ExcelFile(os.path.join(d["hkust_raw_micro"], "Time3.xlsx")).parse("dev9010F240100001")
x["DateTime"] = pd.to_datetime(x["DateTime"])
s = x["Pyranometer1_Sensor1 []"]
sent = s.abs().ge(999)
print("sentinel frac:", round(sent.mean(), 4))
day = (x.DateTime.dt.hour >= 8) & (x.DateTime.dt.hour < 16) & ~sent
v = s[day].to_numpy()
rep = np.concatenate(([False], v[1:] == v[:-1]))
print("daylight samples:", len(v))
print("repeat-of-previous frac:", round(rep.mean(), 4))
runs = pd.Series([len(r) for r in "".join("1" if b else "0" for b in rep).split("0") if r])
print("\nrepeat-run lengths:")
print(runs.value_counts().sort_index().head(6).to_string())
for c in ["Temp_1 []", "Humi_1 []"]:
    w = x.loc[day, c].to_numpy()
    print(f"{c:14} repeat frac: {round(float(np.mean(w[1:] == w[:-1])), 4)}")
