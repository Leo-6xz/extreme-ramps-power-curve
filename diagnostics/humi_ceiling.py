import json, os, pandas as pd, numpy as np
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
x = pd.ExcelFile(os.path.join(d["hkust_raw_micro"], "Time3.xlsx")).parse("dev9010F240100001", usecols=["DateTime","Humi_1 []","Humi_2 []"])
for c in ["Humi_1 []", "Humi_2 []"]:
    v = x[c].dropna()
    print(f"\n{c}: max={v.max()}  frac_at_max={round(float((v==v.max()).mean()),4)}  frac_ge_99={round(float(v.ge(99).mean()),4)}")
    print(v.value_counts().head(5).to_string())
