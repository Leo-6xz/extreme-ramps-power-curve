import json, os, glob
p = r"C:\causality\PINN\config\paths.json"
d = json.load(open(p))
r = glob.glob(os.path.join(d["root"], "Rooftop*", "raw_data"))[0]
d.update({"hkust_raw": r,
          "hkust_raw_power": os.path.join(r, "Raw_Power_download"),
          "hkust_raw_micro": os.path.join(r, "Raw_Microclimate_download"),
          "hkust_raw_weather": os.path.join(r, "Raw_Weather_download")})
json.dump(d, open(p, "w"), indent=2)
for k, v in d.items():
    print(f"{k:20} {'OK ' if os.path.exists(v) else 'MISSING'} {v}")
