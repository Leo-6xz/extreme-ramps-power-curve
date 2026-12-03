import json, os, pandas as pd, numpy as np, sys
sys.path.insert(0, r"C:\causality\PINN")
from qc.solar import solar_position
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
ext = os.path.join(os.path.dirname(d["hkust_merged"]), "extracted")
rad = pd.read_csv(os.path.join(ext, "microclimate", "PVIGR_Rad.csv"), parse_dates=["DateTime"]).set_index("DateTime").resample("1h").mean()
wx  = pd.read_csv(os.path.join(ext, "weather", "USTAWS_Weather.csv"), parse_dates=["DateTime"]).set_index("DateTime").resample("1h").mean()
j = rad.join(wx["GHI_Wm2"], how="inner")
j.index = j.index.tz_localize("Asia/Hong_Kong", ambiguous="NaT", nonexistent="NaT")
j = j[j.index.notna()]
el = solar_position(j.index.tz_convert("UTC"), 22.338, 114.264)["elevation"].to_numpy()
k = j[el > 20]
print("n =", len(k))
print(k.describe().round(1).to_string())
print("\ncorrelation:\n", k.corr().round(3).to_string())
print("\nRad_22deg identical to Rad_3deg?", bool((k["Rad_22deg"] == k["Rad_3deg"]).all()))
print("ratio Rad_3deg / GHI  median", round(float((k["Rad_3deg"]/k["GHI_Wm2"]).median()), 3))
print("ratio Rad_22deg / GHI median", round(float((k["Rad_22deg"]/k["GHI_Wm2"]).median()), 3))
