#!/usr/bin/env python3
"""T1 zur Referenzkohaerenz (Pruefbericht zum Scan vom 21.12.2026, Nr. 3, 4 und 5): synthetisch, liest keine Daten des
Projekts und schreibt nur in einen temporaeren Ordner.

  R1  Ziehung der Paare: alle Paare, wenn es wenige sind; sonst verschiedene, gleichverteilt ueber die Dokumente
  R2  Mittlere Ueberlappung: gleich der Rechnung ueber alle Paare; der Standardfehler trifft die Streuung der Ziehung
  R3  step02b_run_with_kati nach den neuen Rechenregeln: Topics ohne Referenzen ohne Wert, leere UID_ref ohne Wirkung,
      Zahl der Paare, Abdeckung je Jahr, auffaellige Jahre
  R4  ohne config.REF_BASISPAARE rechnet weiter der Weg des berichteten Laufs
  R5  Abbildung zur Referenzkohaerenz (Fig4): Beschriftung mit dem Wert an seinem Punkt, fehlende Werte, Phase ohne Werte, Werte
      jenseits der bisherigen Achse
  R6  Streudiagramm in step04b: Topics ohne Referenzen ohne Punkt, Zahl in der Legende

Aufruf (im Pipelineordner, braucht numpy, pandas, matplotlib):  python3 -I -B test_referenzen.py
"""
import contextlib
import io
import itertools
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def still(f, *a, **k):
    """Aufruf ohne Konsole; Rueckgabe (Ergebnis, Text)."""
    aus = io.StringIO()
    with contextlib.redirect_stdout(aus):
        erg = f(*a, **k)
    return erg, aus.getvalue()


def teil_r1_r2(s):
    ok(all(list(zip(*s.ziehe_paare(n, 10 ** 6, np.random.default_rng(1))[:2])) == list(itertools.combinations(range(n), 2))
           for n in (2, 3, 5, 40)), "R1 wenige Dokumente: alle Paare, jedes einmal")
    i, j, alle = s.ziehe_paare(45000, 50000, np.random.default_rng(1))
    anteil = np.histogram(i, bins=5, range=(0, 45000))[0] / len(i)
    soll = [(1 - k / 5) ** 2 - (1 - (k + 1) / 5) ** 2 for k in range(5)]
    ok(alle == 45000 * 44999 // 2 and len(set(zip(i, j))) == 50000 and (i < j).all() and j.max() < 45000
       and np.allclose(anteil, soll, atol=0.01), f"R1 viele Dokumente: 50.000 verschiedene Paare, gleichverteilt ({anteil.round(3)})")
    rng = np.random.default_rng(5)
    mengen = [set(rng.choice(400, size=rng.integers(5, 40), replace=False).tolist()) for _ in range(300)]
    werte = np.array([s.jaccard(a, b) for a, b in itertools.combinations(mengen, 2)])
    m, se, k = s.mittlere_ueberlappung(mengen, 10 ** 6, np.random.default_rng(1))
    ok(abs(m - werte.mean()) < 1e-15 and se == 0.0 and k == len(werte), "R2 alle Paare: exakter Mittelwert, Standardfehler 0")
    z = [s.mittlere_ueberlappung(mengen, 1000, np.random.default_rng([3, t])) for t in range(600)]
    sd, mse = np.std([x[0] for x in z], ddof=1), np.mean([x[1] for x in z])
    ok(abs(np.mean([x[0] for x in z]) - werte.mean()) < 4 * sd / np.sqrt(600) and abs(sd / mse - 1) < 0.12,
       f"R2 Stichprobe: ohne Verzerrung, Standardfehler wie die Streuung ueber 600 Ziehungen ({sd:.6f} und {mse:.6f})")
    ok(np.isnan(s.mittlere_ueberlappung([{1}], 10, rng)[0]) and s.mittlere_ueberlappung([], 10, rng)[2] == 0,
       "R2 weniger als zwei Dokumente: kein Wert")


def daten(w):
    """Vier Topics: 0 mit gemeinsamen Referenzen, 1 ohne, 2 mit nur einem Dokument mit Referenzen, 3 mit leeren
    Kennungen; Rauschen (-1) mit Referenzen. Jahre 2001 bis 2006, 2006 ohne Referenzen."""
    zeilen, refs = [], []
    for t, n in ((0, 30), (1, 25), (2, 25), (3, 25), (-1, 60)):
        for k in range(n):
            uid = f"X:{t}-{k}"
            jahr = 2001 + (len(zeilen) % 5)
            zeilen.append([uid, jahr, t])
            if t == 0:
                refs += [[uid, r] for r in ("R:a", "R:b", f"R:0{k}")]
            elif t == 2 and k == 0:
                refs.append([uid, "R:einzeln"])
            elif t == 3:
                refs.append([uid, ""])
            elif t == -1:
                refs += [[uid, f"R:n{k}"], [uid, f"R:n{(k + 1) % 60}"]]
    zeilen += [[f"X:spaet-{k}", 2006, -1] for k in range(25)]
    pd.DataFrame(zeilen, columns=["UID", "Year", "topic"]).to_csv(w / "topics.csv", index=False)
    pd.DataFrame(refs, columns=["UID", "UID_ref"]).to_csv(w / "refs.csv", index=False)


def teil_r3_r4(s, w):
    import config
    daten(w)
    argv = ["x", "--phase", "3", "--kati-refs", str(w / "refs.csv"), "--topics", str(w / "topics.csv"), "--out", str(w / "ro.csv")]
    alt, sys.argv = sys.argv, argv
    config.REF_BASISPAARE, config.REF_TOPICPAARE = 200000, 20000
    _, text = still(s.main)
    d = pd.read_csv(w / "ro.csv", index_col="topic")
    a = json.loads((w / "ro_abdeckung.json").read_text(encoding="utf-8"))
    ok(list(d.index) == [0, 1, 2, 3] and d.loc[[1, 2, 3], ["RO_topic", "ratio_vs_global"]].isna().all().all()
       and d.loc[0, "RO_topic"] == 0.5 and d.loc[0, "n_pairs"] == 435 and d.loc[0, "RO_topic_se"] == 0,
       f"R3 Topics ohne, mit einem und mit leeren Eintraegen: kein Wert statt 0 oder 1; Topic 0 exakt ({d['RO_topic'].tolist()})")
    # Basislinie von Hand: 30 Dokumente mit a, b und einem eigenen Eintrag, 1 einzelnes, 60 im Ring mit je zwei Nachbarn
    n = 30 + 1 + 60
    soll = (435 * 0.5 + 60 * (1 / 3)) / (n * (n - 1) / 2)
    ok(abs(d["RO_global"].iloc[0] - soll) < 1e-8 and abs(d.loc[0, "ratio_vs_global"] - 0.5 / soll) < 1e-3 and d["RO_global_se"].iloc[0] == 0,
       f"R3 Basislinie ueber alle Dokumente mit Referenzen, wie von Hand gerechnet ({d['RO_global'].iloc[0]} und {soll:.8f})")
    ok(d["n_docs_with_refs"].tolist() == [30, 0, 1, 0] and a["zeilen_ohne_kennung"] == 25 and a["mit_referenzen"] == n
       and a["topics"] == 4 and a["topics_mit_wert"] == 1, f"R3 Abdeckung gezaehlt ({a['mit_referenzen']} von {a['dokumente']})")
    ok(a["je_jahr"]["2006"] == [25, 0.0] and a["auffaellige_jahre"] == [2006] and "ACHTUNG: wenig Referenzen in den Jahren 2006" in text,
       "R3 Jahr ohne Referenzen faellt auf")
    _, _ = still(s.main)
    ok(pd.read_csv(w / "ro.csv", index_col="topic").equals(d), "R3 zweiter Lauf: dieselben Werte")
    (w / "leer.csv").write_text("UID,UID_ref\n", encoding="utf-8")
    sys.argv = argv[:4] + [str(w / "leer.csv")] + argv[5:]
    _, text = still(s.main)
    ok(pd.read_csv(w / "ro.csv", index_col="topic")["ratio_vs_global"].isna().all(), "R3 leere Liste: kein Wert, kein Abbruch")
    # R4: Weg des berichteten Laufs
    config.REF_BASISPAARE = None
    sys.argv = argv
    _, _ = still(s.main)
    b = pd.read_csv(w / "ro.csv", index_col="topic")
    ok(list(b.columns) == ["n_docs", "n_docs_with_refs", "coverage", "RO_topic", "RO_global", "n_refs_mean", "ratio_vs_global"]
       and b.loc[1, "ratio_vs_global"] == 0 and b.loc[3, "RO_topic"] == 1.0,
       "R4 ohne den Schalter: Spalten und Verhalten des berichteten Laufs (0 ohne Referenzen, 1 bei leeren Kennungen)")
    sys.argv = alt


def bild(p, w, werte):
    """Fig4 mit den Werten je Phase (None: Topic fehlt in der Tabelle); Rueckgabe: Achse und Konsole."""
    daten_ = {}
    for ph, v in werte.items():
        d = w / f"p{ph}"
        d.mkdir(exist_ok=True)
        pd.DataFrame({"topic": range(len(v)), "ratio_vs_global": v}).to_csv(d / f"reference_overlap_p{ph}.csv", index=False)
        p.PHASES[ph].update(dir=d, nr=ph)
        daten_[ph] = {"classified": pd.DataFrame({"signal_type": ["Weak Signal"] * len(v)}, index=range(len(v)))}
    bilder = []
    p.rp.save, alt = (lambda fig, *a, **k: bilder.append(fig)), p.rp.save
    try:
        _, text = still(p.fig5_ws_reference_coherence, daten_)
    finally:
        p.rp.save = alt
    ax = bilder[0].axes[0]
    # Beschriftungen mit einem Wert: Text, Zeile (1 oben, 0 unten) und Lage des Punkts auf der Achse, zu dem sie gehoeren
    marken = sorted((t.get_text(), int(round(t.xy[1])), round(float(t.xy[0]), 6)) for t in ax.texts if hasattr(t, "xy") and re.fullmatch(r"\d+\.\d\d", t.get_text()))
    return ax, marken, [t.get_text() for t in ax.texts], [t.get_text() for t in ax.get_yticklabels()], text


def teil_r5(w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import paper_figures_rp as p
    voll = [0.4, 3.0, 5.0, 8.0, 12.0]
    ax, marken, texte, y, _ = bild(p, w, {1: voll, 2: [7.7, 0.0, 9.0, 20.0]})
    # Seit dem 24.12.2026 traegt in jeder Zeile das Topic mit dem kleinsten Wert unter der Basislinie eine Beschriftung (vorher nur
    # in der unteren Zeile), der Wert steht mit zwei Nachkommastellen. Seit dem 27.12.2026 steht nur der Wert da, ohne Zeichen und
    # Kennung des Topics; geprueft wird deshalb, ob er an seinem Punkt steht (ein Wert von 0 liegt am linken Rand der Achse bei 0,2).
    ok(marken == [("0.00", 0, 0.2), ("0.40", 1, 0.4)] and ax.get_xlim()[1] == 140 and y[0].endswith("$n$ = 5") and y[1].endswith("$n$ = 4")
       and [t.get_text() for t in ax.get_xticklabels()] == ["0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"],
       "R5 Topic mit rho 0: Beschriftung in beiden Zeilen mit dem Wert, Achse wie bisher")
    ax, marken, texte, y, _ = bild(p, w, {1: voll, 2: [7.7, 0.432, 9.0, 20.0]})
    ok(marken == [("0.40", 1, 0.4), ("0.43", 0, 0.432)], "R5 kleinster Wert 0,432: Die Beschriftung nennt ihn und steht an seinem Punkt")
    ax, marken, texte, y, _ = bild(p, w, {1: voll, 2: [7.7, 8.9, 9.0, 20.0]})
    ok(marken == [("0.40", 1, 0.4)], "R5 untere Zeile mit allen Werten ueber der Basislinie: dort keine Beschriftung")
    ax, marken, texte, y, _ = bild(p, w, {1: [1.4, 3.0, 5.0], 2: [7.7, 8.9, 9.0, 20.0]})
    ok(marken == [], "R5 alle Werte beider Zeilen ueber der Basislinie: keine Beschriftung")
    ax, marken, texte, y, text = bild(p, w, {1: voll, 2: [np.nan, 0.5, 9.0, np.nan]})
    punkte = [len(c.get_offsets()) for c in ax.collections if len(c.get_offsets()) > 1]
    ok(marken == [("0.40", 1, 0.4), ("0.50", 0, 0.5)] and y[1].endswith("$n$ = 2 of 4") and punkte == [5, 2] and f"{p.phase_label(2)} [1]" in text
       and f"{p.phase_label(1)} [0]" in text,
       f"R5 fehlende Werte: kein Punkt, Zahl der Topics mit Wert an der Achse, Beschriftung am richtigen Punkt ({y[1].splitlines()[-1]}, {punkte})")
    ax, marken, texte, y, text = bild(p, w, {1: voll, 2: [np.nan] * 3})
    ok(y[1].endswith("$n$ = 0 of 3") and sum(t.startswith("median") for t in texte) == 1 and "Zeile bleibt leer" in text,
       "R5 Phase ohne Referenzen: leere Zeile mit Hinweis, kein Abbruch")
    ax, marken, texte, y, _ = bild(p, w, {1: voll, 2: [2.0, 400.0]})
    ok(ax.get_xlim()[1] == 520 and "200" in [t.get_text() for t in ax.get_xticklabels()], "R5 Wert ueber 140: Die Achse reicht weiter")
    plt.close("all")


def teil_r6(w):
    import matplotlib.pyplot as plt
    import step04b_cross_phase_viz as v
    n = 6
    df = pd.DataFrame({"signal_type": ["Weak Signal"] * n, "m_ws": np.linspace(0.55, 0.9, n)}, index=range(n))
    ro1 = pd.Series([1.0, 2.0, 0.0, 4.0, 5.0, 6.0], index=range(n))
    ro2 = pd.Series([1.0, np.nan, 0.0, 4.0, np.nan], index=range(5))
    legenden, zeichne = [], plt.savefig
    plt.savefig = lambda *a, **k: legenden.append([t.get_text() for t in plt.gca().get_legend().get_texts()])
    try:
        erg, _ = still(v.plot_ws_membership_scatter, df, df, ro1, ro2, w / "streu.png")
    finally:
        plt.savefig = zeichne
    ok(legenden[0][0].endswith("(n=6)") and legenden[0][1].endswith("(n=3 von 6 mit Referenzen)") and erg["n_below_baseline_p2"] == 1,
       f"R6 Legende nennt die Topics mit Referenzen, fehlende stehen nicht am unteren Rand ({legenden[0]})")


def main():
    import step02b_run_with_kati as s
    with tempfile.TemporaryDirectory(prefix="t1_refs_") as t:
        w = Path(t)
        teil_r1_r2(s)
        teil_r3_r4(s, w)
        teil_r5(w)
        teil_r6(w)
    fehler = [t for b, t in ERGEBNIS if not b]
    print(f"T1 Referenzkohaerenz: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
