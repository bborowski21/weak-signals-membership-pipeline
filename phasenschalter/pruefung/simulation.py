#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulation.py: Wie oft trifft die Phasenwahl die wahre Zahl der Bruchpunkte?

Erfundene Reihen mit bekannten Bruchpunkten, in Laenge und Groessenordnung den beiden
Feldern nachgebildet. Die Reihen dienen nur der Pruefung des Verfahrens und gehen in
kein Ergebnis ein. Je Zelle (Szenario mal Verfahren) R Reihen; gezaehlt wird, wie oft
das Verfahren zu wenige, die richtige Zahl und zu viele Bruchpunkte waehlt.

Aufruf: python3 simulation.py <Ordner mit phasenwahl.py> <Ausgabe.jsonl> <R> <B> <Zelle> [<Zelle> ...]
Zelle: Szenario:Verfahren, zum Beispiel q2:perm
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import phasenwahl as pw  # noqa: E402

SZENARIEN = {
    # name: (n, Start log-Mittel, Steigungen, Bruchpositionen, s, rho, Art)
    "q0": (43, 0.0, [0.21], [], 0.04, 0.0, "normal"),
    "q1": (43, 0.0, [0.33, 0.11], [19], 0.04, 0.0, "normal"),
    "q2": (43, 0.0, [0.33, 0.09, 0.14], [19, 35], 0.04, 0.0, "normal"),
    "p0": (57, 1.1, [0.115], [], 0.04, 0.0, "normal"),
    "p2": (57, 1.1, [0.14, -0.04, 0.16], [22, 32], 0.04, 0.0, "normal"),
    "q0s": (43, 0.0, [0.21], [], 0.08, 0.0, "normal"),
    "q2s": (43, 0.0, [0.33, 0.09, 0.14], [19, 35], 0.08, 0.0, "normal"),
    "q0ar3": (43, 0.0, [0.21], [], 0.04, 0.3, "normal"),
    "q0ar6": (43, 0.0, [0.21], [], 0.04, 0.6, "normal"),
    "q2ar3": (43, 0.0, [0.33, 0.09, 0.14], [19, 35], 0.04, 0.3, "normal"),
    "q2ar6": (43, 0.0, [0.33, 0.09, 0.14], [19, 35], 0.04, 0.6, "normal"),
    "q0t": (43, 0.0, [0.21], [], 0.04, 0.0, "t4"),
    "q2t": (43, 0.0, [0.33, 0.09, 0.14], [19, 35], 0.04, 0.0, "t4"),
    # Streuung haengt von der Groesse ab: kleine Jahre streuen staerker als das Varianzmodell annimmt
    "q0h": (43, 0.0, [0.21], [], 0.04, 0.0, "hetero"),
    "q2h": (43, 0.0, [0.33, 0.09, 0.14], [19, 35], 0.04, 0.0, "hetero"),
    # voruebergehende Abweichung: zwei Bruchpunkte, die sich fuer ein Modell mit einem Bruchpunkt fast aufheben
    "qm": (43, 3.0, [0.13, 0.0, 0.13], [16, 26], 0.04, 0.0, "normal"),
}

VERFAHREN = {
    # Vorgabe des Moduls: Zaehlmodell, Vorzeichenwechsel, s2 aus dem Nullmodell jeder Stufe,
    # Reihe ab dem Jahr nach der ersten Publikation
    "haupt": dict(),
    "haupt_nachnull": dict(beginn="nach_null"),
    "haupt_erste": dict(beginn="erste"),
    "haupt_voll": dict(beginn="voll"),
    "perm": dict(ziehung="permutation"),
    "diff": dict(gewichte="differenzen"),
    "wahr": dict(gewichte="wahr"),
    "ar1": dict(fehler="ar1"),
    "v1": dict(vorschau=1),
    "m1": dict(m_rand=1, m_zw=1),
    "m3": dict(m_rand=3, m_zw=3),
    # zum Vergleich: gewichtete kleinste Quadrate auf log y mit Permutation (Kim et al. 2000),
    # Reihe ab dem ersten Jahr, ab dem jedes Jahr mindestens eine Publikation hat
    "log_perm": dict(modell="log", ziehung="permutation", gewichte="differenzen", beginn="nach_null"),
    "log_gleich": dict(modell="log", ziehung="permutation", gewichte="gleich", beginn="nach_null"),
}


def erfinde(sz, rng):
    n, start, steig, bruch, s, rho, art = SZENARIEN[sz]
    mu = np.empty(n)
    mu[0] = start
    for i in range(1, n):
        mu[i] = mu[i - 1] + steig[sum(1 for x in bruch if i > x)]
    if art == "t4":
        e = rng.standard_t(4, n) * s / np.sqrt(2.0)  # Varianz der t-Verteilung mit 4 Freiheitsgraden ist 2
    else:
        e = rng.normal(0.0, s, n)
    if art == "hetero":
        e = e * (1.0 + 3.0 / np.sqrt(np.exp(mu)))
    if rho:
        f = e.copy()
        for i in range(1, n):
            f[i] = rho * f[i - 1] + np.sqrt(1.0 - rho * rho) * e[i]
        e = f
    y = rng.poisson(np.exp(mu + e)).astype(float)
    return np.arange(n, dtype=float), y, list(bruch), s * s


def zuschnitt(t, y, bruch, beginn):
    """Beginn der Reihe: "nach_null" nach dem letzten Jahr ohne Publikation, "erste" ab der ersten
    Publikation, "erste1" ab dem Jahr nach der ersten Publikation, "voll" alle Jahre."""
    if beginn == "nach_null":
        null = np.nonzero(y < 1)[0]
        a = 0 if null.size == 0 else int(null[-1]) + 1
    elif beginn == "voll":
        a = 0
    else:
        pos = np.nonzero(y >= 1)[0]
        a = int(pos[0]) if pos.size else y.size
        if beginn == "erste1":
            a += 1
    return t[a:], y[a:], [b - a for b in bruch]


def main():
    aus, R, B = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for zelle in sys.argv[5:]:
        sz, vf = zelle.split(":")
        opt = dict(VERFAHREN[vf])
        rng = np.random.default_rng([20261217, sum(map(ord, sz))])
        zu_wenig = richtig = zu_viel = lage_ok = 0
        ks = []
        t0 = time.time()
        for r in range(R):
            t, y, bruch, s2w = erfinde(sz, rng)
            o = dict(opt)
            t, y, bruch = zuschnitt(t, y, bruch, o.pop("beginn", "erste1"))
            if o.get("gewichte") == "wahr":
                o["gewichte"] = s2w
            if t.size < 12:
                continue
            k = pw.kern(t, y, B=B, saat=1000 + r, **o)
            ks.append(k["k"])
            if k["k"] < len(bruch):
                zu_wenig += 1
            elif k["k"] > len(bruch):
                zu_viel += 1
            else:
                richtig += 1
                if all(abs(p - b) <= 2 for p, b in zip(k["pos"], bruch)):
                    lage_ok += 1
        N = len(ks)
        erg = {"szenario": sz, "verfahren": vf, "R": N, "B": B, "wahr_k": len(SZENARIEN[sz][3]),
               "zu_wenig": zu_wenig / N, "richtig": richtig / N, "zu_viel": zu_viel / N,
               "richtig_und_lage_pm2": lage_ok / N, "verteilung_k": {str(i): ks.count(i) for i in sorted(set(ks))},
               "sekunden": round(time.time() - t0, 1)}
        with open(aus, "a", encoding="utf-8") as f:
            f.write(json.dumps(erg) + "\n")
        print(json.dumps(erg), flush=True)


if __name__ == "__main__":
    main()
