import json, os, pandas as pd
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
xl = pd.ExcelFile(os.path.join(d["hkust_raw_micro"], "Time1.xlsx"))
for sh in xl.sheet_names:
    x = xl.parse(sh, nrows=1)
    print(f"{sh:22} {x.shape[1]:3} cols | pyr={'Pyranometer1_Sensor1 []' in x.columns} | " +
          f"soil={'SoilMoisture []' in x.columns} | " +
          f"TC={sum('TC' in c for c in x.columns)} | " +
          f"Temp={sum(c.startswith('Temp_') for c in x.columns)}")
x = xl.parse("dev9010C231200001")
x["DateTime"] = pd.to_datetime(x["DateTime"])
cols = [c for c in ["Temp_1 []", "Humi_1 []", "Met_Speed_1 []"] if c in x.columns]
g = x.set_index("DateTime").resample("D")[cols].mean()
print("\nfirst 15 daily means, dev9010C231200001:")
print(g.head(15).round(2).to_string())
print("\nlast 5:")
print(g.tail(5).round(2).to_string())
