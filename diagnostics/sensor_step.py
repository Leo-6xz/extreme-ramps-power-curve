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
k = j[(el > 30) & (j["GHI_Wm2"] > 300)].copy()
k["ratio22"] = k["Rad_22deg"] / k["GHI_Wm2"]
m = k.groupby(k.index.to_period("M"))["ratio22"].agg(["median", "count"])
print("rooftop 22deg / station GHI, by month:")
print(m.round(3).to_string())
