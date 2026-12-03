import json, os, pandas as pd, numpy as np
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
rows = []
for t in range(1, 10):
    f = os.path.join(d["hkust_raw_micro"], f"Time{t}.xlsx")
    x = pd.ExcelFile(f).parse("dev9010F240100001", usecols=["DateTime", "Humi_1 []", "Humi_2 []", "Temp_1 []"])
    x["DateTime"] = pd.to_datetime(x["DateTime"])
    for c in ["Humi_1 []", "Humi_2 []", "Temp_1 []"]:
        v = x[c].to_numpy()
        rows.append({"file": f"Time{t}", "start": x.DateTime.min().date(),
                     "end": x.DateTime.max().date(), "col": c,
                     "repeat_frac": round(float(np.mean(v[1:] == v[:-1])), 4),
                     "n_unique": int(pd.Series(v).nunique())})
print(pd.DataFrame(rows).pivot(index=["file","start","end"], columns="col", values="repeat_frac").to_string())
