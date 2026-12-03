import json, os, pandas as pd
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
f = os.path.join(d["hkust_raw_micro"], "Time1.xlsx")
xl = pd.ExcelFile(f)
print("sheets:", xl.sheet_names)
x = xl.parse(xl.sheet_names[0], nrows=5)
print("shape of first sheet (5 rows):", x.shape)
print("columns:", list(x.columns))
print(x.to_string())
