import json, os, pandas as pd
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
rows = []
for t in range(1, 10):
    f = os.path.join(d["hkust_raw_micro"], f"Time{t}.xlsx")
    x = pd.ExcelFile(f).parse("dev9010F240100001", usecols=["DateTime","Humi_1 []","Humi_2 []"])
    x["DateTime"] = pd.to_datetime(x["DateTime"])
    r = {"file": f"Time{t}", "start": str(x.DateTime.min().date()), "end": str(x.DateTime.max().date())}
    for c in ["Humi_1 []", "Humi_2 []"]:
        v = x[c].dropna()
        r[c + " at99.9"] = round(float(v.ge(99.9).mean()), 4)
        r[c + " min"] = round(float(v.min()), 2)
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
