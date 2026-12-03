"""Find every place a boundary date is hardcoded, and where the setpoint
figures in Section VIII came from.

Reads only. The question it answers: were 0.0013 -> 0.0368 computed at
2022-01 (superseded) or 2022-09 (correct)?
"""
import os, re, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
SKIP = {".git", ".venv", "__pycache__", "Dataset", "literature",
        "hkust_pipeline", "node_modules"}
PATTERNS = {
    "2022-01 (SUPERSEDED cut)": r"2022[-_/]?01",
    "2022-09 (correct cut)":    r"2022[-_/]?09",
    "the setpoint figures":     r"0\.0368|0\.0013|28[- ]?fold",
    "partial curtailment":      r"0\.041|0\.048",
}
hits = {k: [] for k in PATTERNS}
for dp, dns, fns in os.walk(ROOT):
    dns[:] = [d for d in dns if d not in SKIP and not d.startswith(".")]
    for fn in fns:
        if not fn.endswith((".py", ".js", ".json", ".md", ".txt")):
            continue
        p = os.path.join(dp, fn)
        try:
            with open(p, encoding="utf-8", errors="replace") as fh:
                lines = fh.readlines()
        except OSError:
            continue
        for i, ln in enumerate(lines, 1):
            for label, pat in PATTERNS.items():
                if re.search(pat, ln):
                    hits[label].append((os.path.relpath(p, ROOT), i, ln.strip()[:120]))

for label in PATTERNS:
    rows = hits[label]
    print(f"\n{'=' * 72}\n{label}: {len(rows)} occurrence(s)")
    code = [r for r in rows if r[0].endswith((".py", ".js", ".json"))]
    docs = [r for r in rows if not r[0].endswith((".py", ".js", ".json"))]
    for where, rs in (("CODE", code), ("DOCS", docs)):
        if not rs:
            continue
        print(f"  -- {where} --")
        for f, n, t in rs[:25]:
            print(f"  {f}:{n}: {t}")
        if len(rs) > 25:
            print(f"  ... and {len(rs) - 25} more")

print(f"\n{'=' * 72}")
print("READ IT THIS WAY:")
print("  A 2022-01 in CODE that computes setpoint fractions means those")
print("  figures inherit the superseded cut and need recomputing.")
print("  A 2022-01 only in DOCS, describing the correction itself, is fine.")
print("  If neither date appears near the setpoint code, the boundary comes")
print("  from a config or an argument -- check config/ and the runner flags.")
