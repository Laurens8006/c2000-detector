#!/usr/bin/env python3
"""Zoekt regelmaat in pulses.csv: komen de pulsen op een kanaal ongeveer om de X seconden terug?

Gebruik:  python analyse_pulsen.py [pulses.csv] [minimaal aantal pulsen per kanaal, standaard 8]

Per kanaal met genoeg pulsen wordt de periode (2-8 s) gezocht waarbij de pulsen het meest op
dezelfde fase van de cyclus vallen. 'R' is 0 bij willekeurige tijden en 1 bij perfecte regelmaat.
'kans' is de kans dat willekeurige tijden dit toevallig zouden geven (klein = regelmatig).
"""
import cmath
import csv
import math
import sys
from collections import defaultdict


def analyse(path, min_n=8):
    per = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            per[(int(r["kanaal"]), r["mhz"])].append(float(r["epoch_s"]))
    rows = []
    for (ch, mhz), ts in per.items():
        # pulsen binnen 0,3 s samenvoegen: één puls kan twee meetmomenten raken
        ts.sort()
        t2 = [t for k, t in enumerate(ts) if k == 0 or t - ts[k - 1] > 0.3]
        n = len(t2)
        if n < min_n:
            continue
        best = (0.0, 0.0)
        for k in range(0, 121):                  # 2,0 tot 8,0 s in stappen van 0,05 s
            P = 2.0 + 0.05 * k
            R = abs(sum(cmath.exp(2j * math.pi * t / P) for t in t2)) / n
            if R > best[0]:
                best = (R, P)
        R, P = best
        p = min(1.0, math.exp(-n * R * R) * 121)  # Rayleigh, gecorrigeerd voor het aantal geprobeerde perioden
        rows.append((p, ch, mhz, n, P, R, t2[-1] - t2[0]))
    rows.sort()
    allt = sorted(t for v in per.values() for t in v)
    return rows, {k: len(v) for k, v in per.items()}, allt


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "pulses.csv"
    min_n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rows, counts, allt = analyse(path, min_n)
    print(f"{sum(counts.values())} pulsen op {len(counts)} kanalen in {path}")
    if len(allt) > 1:
        span = (allt[-1] - allt[0]) / 60
        print(f"Logboek loopt over {span:.1f} minuten, gemiddeld {len(allt) / max(span, 0.1):.1f} pulsen per minuut")
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
    print("Meeste pulsen per kanaal: " + ", ".join(f"{mhz} MHz x{n}" for (ch, mhz), n in top) + "\n")
    if not rows:
        print(f"Geen kanaal met minstens {min_n} pulsen, dus geen regelmaat te beoordelen. "
              "Laat de detector langer draaien, of probeer een lager minimum: python analyse_pulsen.py pulses.csv 4")
        return
    print(f"{'kanaal':>6} {'MHz':>9} {'pulsen':>6} {'periode':>8} {'R':>5} {'kans toeval':>12}  oordeel")
    for p, ch, mhz, n, P, R, span in rows[:15]:
        oordeel = "REGELMATIG" if p < 0.01 and R > 0.5 else "misschien" if p < 0.1 else "geen regelmaat"
        print(f"{ch:>6} {mhz:>9} {n:>6} {P:>7.2f}s {R:>5.2f} {p:>12.3g}  {oordeel}")
    print("\nEen terminal geeft volgens de handleiding van de Blu Eye ongeveer elke 4 s een puls. "
          "Mist de detector er sommige, dan zie je toch dezelfde periode (of een veelvoud).")


if __name__ == "__main__":
    main()
