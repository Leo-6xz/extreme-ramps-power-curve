import json
r = json.load(open(r"C:\causality\PINN\qc_out_hot_joined_2016\report.json"))
amb = {k: v for k, v in r["per_column"].items() if "AmbieTmp" in k}
print(len(amb), "ambient columns of an expected 21")
for k, v in list(amb.items())[:5]:
    print(f"{k[:44]:<44} usable={v['usable_frac']:.4f}  {v['flags']}")
print("\ntotal columns in report:", len(r["per_column"]))
