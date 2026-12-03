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
j["ratio"] = j["Rad_3deg"] / j["GHI_Wm2"]
el = solar_position(j.index.tz_convert("UTC"), 22.338, 114.264)["elevation"].to_numpy()
j["elev"] = el
k = j[(el > 15) & j["ratio"].between(0, 2)]
print("ratio by hour of day:")
print(k.groupby(k.index.hour)["ratio"].agg(["median", "count"]).round(3).to_string())
print("\nratio by month:")
print(k.groupby(k.index.month)["ratio"].agg(["median", "count"]).round(3).to_string())
print("\nratio by solar elevation band:")
b = pd.cut(k["elev"], [15, 30, 45, 60, 75, 90])
print(k.groupby(b, observed=True)["ratio"].agg(["median", "count"]).round(3).to_string())
