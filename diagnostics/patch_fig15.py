"""Patch make_figures.py: compute the Fig. 15 annotation from the data."""
import re, sys, io

p = sys.argv[1] if len(sys.argv) > 1 else 'make_figures.py'
s = io.open(p, encoding='utf-8').read()

old = '''    bot.text(g["n"].min() * 1.15, hi + pad * 0.28,
             f"13 arms within {100 * (hi - lo) / lo:.1f}%, "
             f"7 families, {g['n'].max() / g['n'].min():.0f}x parameter range",
             color=GREEN, fontsize=7)'''

new = '''    # Every quantity in this annotation is COMPUTED, not typed. The arm and
    # family counts were previously hardcoded, and the parameter ratio used a
    # fold-averaged smallest count (349.33 rather than 349), which disagreed
    # with the ratio quoted in the text by one unit.
    n_arms = int(len(ok))
    n_fam = int(g["family"].nunique())
    p_lo = int(round(g["n"].min()))
    p_hi = int(round(g["n"].max()))
    ratio = p_hi / p_lo
    bot.text(p_lo * 1.15, hi + pad * 0.28,
             f"{n_arms} arms within {100 * (hi - lo) / lo:.1f}%, "
             f"{n_fam} families, {ratio:.0f}x parameter range",
             color=GREEN, fontsize=7)
    print(f"  annotation: {n_arms} arms, {n_fam} families, "
          f"spread {100 * (hi - lo) / lo:.2f}%, "
          f"{p_lo:,} to {p_hi:,} params = {ratio:.2f}x")'''

if old not in s:
    print("ANCHOR NOT FOUND. The annotation block may have been edited.")
    m = re.search(r'bot\.text\([^)]*13 arms[^)]*\)', s, re.S)
    print("found instead:\n", m.group(0)[:400] if m else "nothing matching '13 arms'")
    sys.exit(1)

io.open(p, 'w', encoding='utf-8').write(s.replace(old, new))
print("patched", p)
