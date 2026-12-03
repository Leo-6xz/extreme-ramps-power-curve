import json, os, pandas as pd, numpy as np, sys
sys.path.insert(0, r"C:\causality\PINN")
from models import tft as TF
idx = pd.date_range("2016-01-01", periods=500, freq="1h", tz="UTC")
rng = np.random.default_rng(0)
X = pd.DataFrame({"power_now": rng.normal(0,1,500), "tod_sin": np.sin(np.arange(500))}, index=idx)
y = pd.Series(rng.normal(0,1,500), index=idx)
long = TF.to_long_frame(X, y)
ds = TF.build_dataset(long, 24, 1, ["tod_sin"], ["power_now"])
print("index columns:", list(ds.index.columns))
print(ds.index.head(3).to_string())
