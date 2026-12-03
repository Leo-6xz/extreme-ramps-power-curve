import pandas as pd, numpy as np
p = r"C:\causality\PINN\Dataset\Rooftop PV Dataset_Hong Kong University of Science and Technology\processed_data\Baseline\merged\microclimate\dev9010C231200001.csv"
d = pd.read_csv(p, parse_dates=["DateTime"])
rows = []
for x in [c for c in d.columns if "TC" in c]:
    v = d[x].dropna()
    ok = v.between(-10, 100)
    sent = v.abs().ge(999)
    rows.append({"ch": x, "n": len(v),
                 "frac_ge999": round(sent.mean(), 4),
                 "frac_in_-10_100": round(ok.mean(), 4),
                 "frac_other": round((~ok & ~sent).mean(), 4),
                 "p01": round(v[ok].quantile(.01), 2),
                 "p99": round(v[ok].quantile(.99), 2)})
print(pd.DataFrame(rows).to_string(index=False))
