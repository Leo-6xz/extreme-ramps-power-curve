import json, os, glob
root = r"C:\causality\PINN\Dataset"
hk = glob.glob(os.path.join(root, "Rooftop*", "**", "Baseline", "merged"), recursive=True)[0]
paths = {
    "root": root,
    "hkust_merged": hk,
    "hkust_power": os.path.join(hk, "power", "power_merged.csv"),
    "hkust_weather": os.path.join(hk, "weather", "weather_merged.csv"),
    "hot": os.path.join(root, "Wind SCADA_Hill of Towie Wind Farm"),
    "arena": glob.glob(os.path.join(root, "ARENA*"))[0],
    "nasa": glob.glob(os.path.join(root, "NWP*"))[0],
}
os.makedirs(os.path.join(r"C:\causality\PINN", "config"), exist_ok=True)
with open(r"C:\causality\PINN\config\paths.json", "w") as f:
    json.dump(paths, f, indent=2)
for k, v in paths.items():
    print(f"{k:16} {'OK ' if os.path.exists(v) else 'MISSING'} {v}")
