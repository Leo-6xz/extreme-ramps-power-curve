import json, os, pandas as pd, numpy as np, sys
sys.path.insert(0, r"C:\causality\PINN")
from qc.solar import solar_position
d = json.load(open(r"C:\causality\PINN\config\paths.json"))
ext = os.path.join(os.path.dirname(d["hkust_merged"]), "extracted")
rad = pd.read_csv(os.path.join(ext, "microclimate", "PVIGR_Rad.csv"), parse_dates=["DateTime"]).set_index("DateTime").resample("1h").mean()
wx  = pd.read_csv(os.path.join(ext, "weather", "USTAWS_Weather.csv"), parse_dates=["DateTime"]).set_index("DateTime").resample("1h").mean()
print("lag = hours the STATION series is shifted before comparison")
print("negative lag means the station leads the rooftop")
rows = []
for lag in range(-3, 4):
    g = wx["GHI_Wm2"].shift(lag)
    j = pd.concat([rad["Rad_3deg"], g], axis=1).dropna()
    j.index = j.index.tz_localize("Asia/Hong_Kong", ambiguous="NaT", nonexistent="NaT")
    j = j[j.index.notna()]
    el = solar_position(j.index.tz_convert("UTC"), 22.338, 114.264)["elevation"].to_numpy()
    k = j[el > 15]
    if len(k) < 500:
        continue
    r = float(k.corr().iloc[0, 1])
    ratio = (k["Rad_3deg"] / k["GHI_Wm2"]).replace([np.inf, -np.inf], np.nan).dropna()
    by_hour = ratio.groupby(ratio.index.hour).median()
    rows.append({"lag_h": lag, "r": round(r, 4), "median_ratio": round(float(ratio.median()), 3),
                 "am_pm_slope": round(float(by_hour.loc[16] - by_hour.loc[8]), 3), "n": len(k)})
print(pd.DataFrame(rows).to_string(index=False))
print("\nthe correct lag maximises r and drives am_pm_slope toward zero")
