#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eigenpruefung.py: Findet das Verfahren die Bruchpunkte wieder, wenn die Wahrheit so aussaehe wie das gewaehlte Modell?

Fuer ein Ergebnis der Phasenwahl werden erfundene Reihen aus einem angepassten Modell
gezogen: gleiche Jahre, gleiche Groessenordnung, gleiche uebrige Streuung. Die Reihen
gehen in kein Ergebnis ein. Gezaehlt wird, wie oft das Verfahren die Zahl und die Lage
der Bruchpunkte wiederfindet.

  wahrheit = "gewaehlt"   Modell mit den gewaehlten k Bruchpunkten
  wahrheit = "einer_weniger"  bestes Modell mit k - 1 Bruchpunkten: Wie oft meldet das
                          Verfahren dann trotzdem k oder mehr?
  wahrheit = "keiner"     Modell ohne Bruchpunkt: Fehlalarmrate bei genau dieser Reihe

Aufruf: python3 eigenpruefung.py <Ordner mit phasenwahl.py> <ergebnis.json> <Ausgabe.jsonl> <R> <B> <wahrheit> [...]
"""
import io
import json
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import phasenwahl as pw  # noqa: E402


def main():
    erg = json.load(io.open(sys.argv[2], encoding="utf-8"))
    aus, R, B = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    t = np.array(erg["ergebnis"]["anpassung"]["jahre"], dtype=float)
    y = np.array(erg["ergebnis"]["anpassung"]["werte"], dtype=float)
    k_gew = erg["ergebnis"]["k"]
    for wahrheit in sys.argv[6:]:
        k_w = {"gewaehlt": k_gew, "einer_weniger": max(k_gew - 1, 0), "keiner": 0}[wahrheit]
        na = pw.zaehl_anpassung(t, y, "moment", k_w)
        mu, s2, pos_w = na["mu"], na["s2"], list(na["pos"])
        s = float(np.sqrt(s2))
        rng = np.random.default_rng([20261217, k_w, len(t)])
        ks, lage_ok, abw = [], 0, []
        t0 = time.time()
        for r in range(R):
            ys = rng.poisson(mu * np.exp(rng.normal(0.0, s, t.size) - s2 / 2.0)).astype(float)
            kn = pw.kern(t, ys, B=B, saat=5000 + r)
            ks.append(kn["k"])
            if kn["k"] == k_w:
                d = [abs(a - b) for a, b in zip(kn["pos"], pos_w)]
                abw.extend(d)
                lage_ok += all(x <= 2 for x in d)
        N = len(ks)
        z = {"feld": erg.get("feld"), "wahrheit": wahrheit, "wahr_k": k_w, "wahre_bruchjahre": [int(t[i]) for i in pos_w],
             "s": s, "R": N, "B": B,
             "zu_wenig": sum(k < k_w for k in ks) / N, "richtig": sum(k == k_w for k in ks) / N,
             "zu_viel": sum(k > k_w for k in ks) / N, "richtig_und_lage_pm2": lage_ok / N,
             "mittlere_abweichung_jahre": float(np.mean(abw)) if abw else None,
             "verteilung_k": {str(i): ks.count(i) for i in sorted(set(ks))}, "sekunden": round(time.time() - t0, 1)}
        with open(aus, "a", encoding="utf-8") as f:
            f.write(json.dumps(z) + "\n")
        print(json.dumps(z), flush=True)


if __name__ == "__main__":
    main()
