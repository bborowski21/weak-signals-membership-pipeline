#!/usr/bin/env python3
"""Test zu grenzverschiebung.py (verschobene Phasengrenzen, Pipeline V2.7): synthetisch, liest keine Daten des Projekts.

  G1  Festwerte wie in der Pipeline: Jaccard-Schwelle, Reihenfolge der Konfigurationen, Muster der Laufkennung, Form des
      Eintrags im Zugriffsprotokoll.
  G2  ari gleicht sklearn; abgleich gleicht step05_sensitivity.wiederfinden, wenn alle Topics gemeinsame Publikationen
      haben, und einer Nachrechnung mit Mengen, wenn Topics ohne gemeinsame Publikation dazukommen.
  G3  Erfundenes Feld mit zwei Phasen, Grenze ein Jahr frueher und ein Jahr spaeter: alle Kennzahlen je Phase und Richtung von
      Hand nachgerechnet (gemeinsame Publikationen, wieder entstandene Topics, gleiche Konfiguration, klare und knappe Topics,
      Weak Signals, Anteile, Massstab), beide Richtungen zusammen, belastbare Topics, Tabellen je Phase und je Topic.
  G4  Leseregel: Urteil nur ab URTEIL_AB Topics; darunter kein Urteil. Mit herabgesetzter Schwelle beide Urteile, Abstaende zum
      kleinsten Wert und zum Median, Zahl der Startwerte darunter.
  G5  Feld mit einer Phase, deren Beginn verschoben ist (wie PIC): Publikationen ausserhalb des jeweils anderen Zeitraums
      zaehlen nicht als Abweichung.
  G6  Abweichende Dokumente (eine Publikation fehlt, eine zu viel, anderes Jahr): Rueckgabe 1, Ausgaben trotzdem, Warnung.
  G7  Abbrueche: andere Zahl der Phasen, uneinheitliche oder keine Verschiebung, Massstab fehlt, Zugehoerigkeiten passen nicht,
      Tabelle der belastbaren Topics passt nicht, Hauptfeld unter den verschobenen, falsche Laufkennung.
  G8  Zugriffsprotokoll: ein Eintrag je gelesener Zuordnung; keine Inhalte in Ausgaben und Konsole.
  G9  Aufruf als eigener Prozess mit -I -B.
  G10 --nur-pruefen liest nur das Hauptfeld, schreibt nichts und scheitert an dessen Eingaben (Publikationen ohne Jahr).

Aufruf (im Pipelineordner):  python3 -I -B test_grenzverschiebung.py [--ohne-pipeline]
  --ohne-pipeline laesst die Vergleiche mit sklearn und step05_sensitivity aus (Umgebung ohne diese Pakete); das steht dann
  in der Ausgabe.
"""
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import grenzverschiebung as gv  # noqa: E402

ERGEBNIS = []
K = gv.KONFIG
LAUF, MASS = "G-20990101", "C-20990101"


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def nah(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


# ---------------------------------------------------------------- erfundene Welt

def feld(name, phasen, wurzel=None):
    """Eintrag der Phasentabelle fuer ein erfundenes Feld (synthetisch: Regeln des berichteten Laufs, keine Pruefung der Pfade)."""
    return {"beschreibung": name, "synthetisch": True, "wurzel": wurzel or f"aus_{name}", "variante": "prior",
            "jahre_feld": {"y_min": phasen[0][0], "y_max": phasen[-1][1], "y_cutoff": phasen[-1][1], "current_year": phasen[-1][1]},
            "kati": {"art": "je_feld", "ordner": "k", "tag": "k", "refs": "r.csv"},
            "phasen": [{"nr": i + 1, "jahre": [a, b], "daten_roh": f"roh{i + 1}.csv", "daten_bereinigt": f"rein{i + 1}.csv",
                        "ausgabe": f"output_phase{i + 1}", "v26": {"neu_ab": min(a + 3, b), "kohorte_ab": max(a, b - 4)}}
                       for i, (a, b) in enumerate(phasen)],
            "paare": [{"von": i, "nach": i + 1, "ausgabe": f"output_cross_phase_{i}{i + 1}"} for i in range(1, len(phasen))]}


TABELLE = {"version": 1, "felder": {
    "h": feld("h", [(2001, 2005), (2006, 2010)]), "hf": feld("hf", [(2001, 2004), (2005, 2010)]),
    "hs": feld("hs", [(2001, 2006), (2007, 2010)]), "h1": feld("h1", [(2001, 2010)]),
    "hx": feld("hx", [(2002, 2004), (2005, 2010)]), "hg": feld("hg", [(2001, 2005), (2006, 2010)]),
    "p": feld("p", [(2001, 2010)]), "pf": feld("pf", [(2000, 2010)]), "ps": feld("ps", [(2002, 2010)])}}


def schreibe_phase(w, name, nr, zeilen, art):
    """zeilen: (Kennung, Jahr, Topic); art: Topic -> (staerkste Konfiguration, Margin)."""
    d = w / f"aus_{name}" / "prior" / f"output_phase{nr}"
    d.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(zeilen, columns=["UID", "Year", "topic"])
    t.insert(0, "Title", "GEHEIM")
    t.sample(frac=1, random_state=nr).to_csv(d / "topic_assignments.csv", index=False)
    pd.DataFrame([{"topic": tp, **{k: (0.8 if k == a else 0.5 - 0.01 * j - 0.001 * tp) for j, k in enumerate(K)}, "margin": m}
                  for tp, (a, m) in sorted(art.items())]).to_csv(d / "signal_memberships.csv", index=False)


def schreibe_massstab(w, name, nr, wieder, gleich, kontrolle=False):
    d = w / f"aus_{name}" / "prior" / "v26" / MASS / f"phase{nr}" / "sensitivitaet"
    d.mkdir(parents=True, exist_ok=True)
    n = len(wieder)
    t = pd.DataFrame({"seed": range(101, 101 + n), "n_topics": [5] * n, "n_noise": [3] * n, "ari": np.linspace(0.5, 0.6, n),
                      "share_assigned_both": np.linspace(0.9, 0.95, n), "ari_assigned": np.linspace(0.8, 0.9, n),
                      "n_topics_unmatched": [0] * n, "share_topics_recovered": wieder, "median_jaccard": np.linspace(0.7, 0.8, n),
                      "share_recovered_same_configuration": gleich, "share_m_ws": [0.3] * n, "share_m_trend": [0.2] * n,
                      "share_m_ec": [0.2] * n, "share_m_latent": [0.3] * n, "share_margin_below_0_10": [0.5] * n})
    if kontrolle:                          # eine Zeile der Einstellung des Laufs selbst zaehlt nicht zum Massstab
        t["control"] = "no"
        t = pd.concat([t, t.tail(1).assign(seed=42, control="yes", share_topics_recovered=1.0,
                                           share_recovered_same_configuration=1.0)])
    t.to_csv(d / "sensitivity_topic_recurrence_runs.csv", index=False)


def welt_a(w, fehler=None):
    """Feld h mit zwei Phasen (2001-2005, 2006-2010), frueher (hf: Grenze 2004) und spaeter (hs: Grenze 2006). Rueckgabe:
    Hauptfeld als Liste (Kennung, Jahr, Phase, Topic)."""
    w = Path(w)
    w.mkdir(parents=True)
    (w / "phasen.json").write_text(json.dumps(TABELLE), encoding="utf-8")
    docs, zaehler = [], [0]

    def dazu(phase, topic, je_jahr):
        for jahr, n in je_jahr.items():
            for _ in range(n):
                docs.append((f"W:{zaehler[0]:04d}", jahr, phase, topic))
                zaehler[0] += 1

    dazu(1, 0, {2001: 8, 2002: 8, 2003: 7, 2004: 7})
    dazu(1, 1, {2005: 20})
    dazu(1, 2, {j: 5 for j in range(2001, 2006)})
    dazu(1, -1, {j: 3 for j in range(2001, 2006)})
    dazu(2, 0, {j: 10 for j in range(2007, 2011)})
    dazu(2, 1, {j: 6 for j in range(2006, 2011)})
    dazu(2, 2, {2006: 20})
    dazu(2, 3, {2007: 8, 2008: 8, 2009: 7, 2010: 7})
    dazu(2, 4, {2010: 12})
    dazu(2, -1, {2006: 8, 2007: 5, 2008: 5, 2009: 5, 2010: 5})
    art = {1: {0: ("m_trend", 0.2), 1: ("m_ws", 0.3), 2: ("m_latent", 0.04)},
           2: {0: ("m_ws", 0.2), 1: ("m_trend", 0.05), 2: ("m_ec", 0.3), 3: ("m_latent", 0.15), 4: ("m_ws", 0.12)}}
    for nr in (1, 2):
        schreibe_phase(w, "h", nr, [(u, j, t) for u, j, p, t in docs if p == nr], art[nr])
    # frueher: Phase 1 bis 2004, Phase 2 ab 2005
    f1, f2, z = [], [], {}
    for u, j, p, t in docs:
        z[(p, t)] = z.get((p, t), 0) + 1
        k = z[(p, t)]
        if j <= 2004:
            f1.append((u, j, {0: 20, 2: 21}.get(t, -1)))
        elif p == 1:                                   # Jahr 2005 der frueheren Hauptphase
            f2.append((u, j, {1: 12, 2: 10}.get(t, -1)))
        else:
            neu = {0: 10, 1: 11 if k <= 24 else -1, 2: 12, 3: 13 if k <= 15 else 14, 4: 15, -1: 15 if k <= 8 else -1}[t]
            f2.append((u, j, neu))
    # spaeter: Phase 1 bis 2006, Phase 2 ab 2007
    s1, s2 = [], []
    for u, j, p, t in docs:
        if j >= 2007:
            s2.append((u, j, {0: 30, 1: 31, 3: 33, 4: 34}.get(t, -1)))
        elif p == 1:
            s1.append((u, j, {0: 40, 1: 41}.get(t, -1)))
        else:                                          # Jahr 2006 der spaeteren Hauptphase
            s1.append((u, j, 41 if t == 2 else -1))
    if fehler == "fehlt":                              # eine Publikation ohne Topic fehlt in der frueheren Fassung
        i = next(i for i, x in enumerate(f2) if x[2] == -1 and x[1] == 2008)
        del f2[i]
    if fehler == "zuviel":                             # eine Publikation im Zeitraum des Hauptfelds, die dort nicht steht
        f2.append(("X:0001", 2007, -1))
    if fehler == "jahr":                               # dieselbe Publikation mit anderem Jahr
        i = next(i for i, x in enumerate(s2) if x[1] == 2008)
        s2[i] = (s2[i][0], 2009, s2[i][2])
    schreibe_phase(w, "hf", 1, f1, {20: ("m_trend", 0.2), 21: ("m_latent", 0.1)})
    schreibe_phase(w, "hf", 2, f2, {10: ("m_ws", 0.2), 11: ("m_ec", 0.05), 12: ("m_ec", 0.2), 13: ("m_latent", 0.02),
                                    14: ("m_latent", 0.3), 15: ("m_ws", 0.2)} if fehler != "topics" else {10: ("m_ws", 0.2)})
    schreibe_phase(w, "hs", 1, s1, {40: ("m_trend", 0.2), 41: ("m_ec", 0.2)})
    schreibe_phase(w, "hs", 2, s2, {30: ("m_ws", 0.2), 31: ("m_trend", 0.2), 33: ("m_ws", 0.05), 34: ("m_ws", 0.2)})
    schreibe_massstab(w, "h", 1, [0.7, 0.8, 0.9, 1.0, 0.75], [1.0, 1.0, 0.9, 0.8, 1.0])
    schreibe_massstab(w, "h", 2, [0.55, 0.6, 0.7, 0.65, 0.62], [0.7, 0.8, 0.75, 0.66, 0.9], kontrolle=True)
    pd.DataFrame([("h", 1, 0, 1), ("h", 1, 1, 0), ("h", 1, 2, 0), ("h", 2, 0, 1), ("h", 2, 1, 0), ("h", 2, 2, 0), ("h", 2, 3, 1),
                  ("h", 2, 4, 0), ("anderes", 1, 0, 1)], columns=["feld", "phase", "topic", "belastbar"]).to_csv(w / "belastbar.csv", index=False)
    return docs


def welt_b(w):
    """Feld p mit einer Phase 2001-2010; pf beginnt 2000, ps beginnt 2002 (wie PIC)."""
    w = Path(w)
    w.mkdir(parents=True)
    (w / "phasen.json").write_text(json.dumps(TABELLE), encoding="utf-8")
    haupt, n = [], 0
    for jahr in range(2001, 2011):
        for topic, anzahl in ((0, 6), (1, 3), (-1, 1)):
            for _ in range(anzahl):
                haupt.append((f"W:{n:04d}", jahr, topic))
                n += 1
    extra = [(f"V:{i}", 2000, t) for i, t in enumerate([5, 5, 5, 5, 6, 6, -1])]
    art = {0: ("m_ws", 0.2), 1: ("m_trend", 0.2)}
    schreibe_phase(w, "p", 1, haupt, art)
    schreibe_phase(w, "pf", 1, [(u, j, {0: 5, 1: 6}.get(t, -1)) for u, j, t in haupt] + extra, {5: ("m_ws", 0.2), 6: ("m_trend", 0.2)})
    schreibe_phase(w, "ps", 1, [(u, j, {0: 7, 1: 8}.get(t, -1)) for u, j, t in haupt if j >= 2002], {7: ("m_ws", 0.2), 8: ("m_ec", 0.2)})
    schreibe_massstab(w, "p", 1, [0.5, 1.0, 1.0], [1.0, 0.5, 1.0])


def rufe(w, feld_, verschoben, *mehr, massstab=MASS, lauf=LAUF):
    """Aufruf im selben Prozess. Rueckgabe: (Rueckgabe oder Text des Abbruchs, Konsole)."""
    puffer = io.StringIO()
    argv = ["--lauf", lauf, "--feld", feld_, "--verschoben", verschoben, "--massstab", massstab, "--aus", str(Path(w) / "aus"),
            "--wurzel", str(w), "--tabelle", str(Path(w) / "phasen.json"), *mehr]
    try:
        with contextlib.redirect_stdout(puffer):
            rc = gv.main(argv)
    except SystemExit as e:
        rc = str(e.code)
    return rc, puffer.getvalue()


def lies(w, feld_):
    aus = Path(w) / "aus"
    return (json.loads((aus / f"grenzverschiebung_{feld_}.json").read_text(encoding="utf-8")),
            pd.read_csv(aus / f"grenzverschiebung_{feld_}_phasen.csv"), pd.read_csv(aus / f"grenzverschiebung_{feld_}_topics.csv"))


# ---------------------------------------------------------------- Tests

def test_festwerte():
    import config
    import schicht18
    ok(gv.JACCARD == config.SENSITIVITAET_JACCARD_MIN, "G1 Jaccard-Schwelle wie config.SENSITIVITAET_JACCARD_MIN")
    ok(gv.KONFIG == schicht18.KONFIG, "G1 Reihenfolge der Konfigurationen wie schicht18.KONFIG")
    treiber = (HIER / "phasenschalter" / "felder_lauf.py").read_text(encoding="utf-8")
    m = re.search(r'^LAUF_MUSTER = r"(.+)"$', treiber, re.M)
    ok(m is not None and m.group(1) == gv.LAUF_MUSTER, "G1 Muster der Laufkennung wie im Treiber")
    block = treiber[treiber.index("def protokolliere("):treiber.index("def phasen_dict(")]
    schluessel = re.findall(r'"([a-z_0-9]+)":', block)
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        (w / "x").mkdir()
        (w / "x" / "d.csv").write_text("a\n1\n")
        gv.protokolliere(w, w / "x" / "d.csv", "Zweck", LAUF, "h", 3)
        e = json.loads((w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text().splitlines()[-1])
    ok(list(e) == schluessel and e["datei"] == "x/d.csv" and e["groesse"] == 4 and len(e["sha256"]) == 64 and e["phase"] == 3
       and e["skript"] == "grenzverschiebung.py" and (e["lauf"], e["feld"]) == (LAUF, "h"),
       f"G1 Eintrag im Zugriffsprotokoll mit den Schluesseln des Treibers ({', '.join(schluessel)})")


def test_abgleich(mit_pipeline):
    rng = np.random.default_rng(7)
    if mit_pipeline:
        from sklearn.metrics import adjusted_rand_score
        import step05_sensitivity as s5
        gut_ari, gut_w = True, True
        for _ in range(30):
            a, b = rng.integers(-1, 12, 400), rng.integers(-1, 9, 400)
            b = np.where(rng.random(400) < 0.8, np.where(a >= 9, -1, a), b)
            g, je = gv.abgleich(a, b, np.unique(a[a >= 0]))
            w = s5.wiederfinden(a, b, False)
            gut_ari &= abs(g["ari"] - adjusted_rand_score(a, b)) < 1e-12 and abs(gv.ari(a, b) - adjusted_rand_score(a, b)) < 1e-12
            gut_w &= all(abs(g[x] - w[x]) < 1e-12 for x in ("ari_assigned", "share_assigned_both", "share_topics_recovered", "median_jaccard"))
        ok(gut_ari, "G2 ari gleicht sklearn.metrics.adjusted_rand_score (30 erfundene Zuordnungen)")
        ok(gut_w, "G2 abgleich gleicht step05_sensitivity.wiederfinden, wenn alle Topics gemeinsame Publikationen haben")
        ok(gv.ari(np.zeros(5, int), np.zeros(5, int)) == adjusted_rand_score(np.zeros(5, int), np.zeros(5, int)) == 1.0,
           "G2 ari bei einer einzigen Klasse wie sklearn")
    else:
        print("ausgelassen (--ohne-pipeline): G2 Vergleich von ari und abgleich mit sklearn und step05_sensitivity")
    gut = True
    for _ in range(40):                                # Topics ohne gemeinsame Publikation: Nachrechnung mit Mengen
        a, b = rng.integers(-1, 8, 200), rng.integers(-1, 6, 200)
        b = np.where(rng.random(200) < 0.7, a, b)
        alle = sorted(set(a[a >= 0].tolist()) | {50, 51})
        g, je = gv.abgleich(a, b, alle)
        beste, partner = [], []
        for t in alle:
            A = set(np.where(a == t)[0])
            j = {int(u): len(A & set(np.where(b == u)[0])) / len(A | set(np.where(b == u)[0])) for u in set(b[b >= 0].tolist())}
            m = max(j.values()) if j else 0.0
            beste.append(m)
            partner.append(min(u for u, x in j.items() if x == m) if m > 0 else -1)
        gut &= (np.allclose(je["best_jaccard"], beste) and je["matched_topic"].tolist() == partner and je["topic"].tolist() == alle
                and je["n_common"].tolist() == [int((a == t).sum()) for t in alle]
                and abs(g["share_topics_recovered"] - np.mean(np.array(beste) >= gv.JACCARD)) < 1e-12
                and abs(g["median_jaccard"] - np.median(beste)) < 1e-12)
    ok(gut, "G2 abgleich mit Topics ohne gemeinsame Publikation gleicht der Nachrechnung mit Mengen (Nenner: alle Topics)")
    g, je = gv.abgleich(np.array([0, 0, 1, -1]), np.array([-1, -1, -1, -1]), [0, 1])
    ok(g["share_topics_recovered"] == 0 and g["ari_assigned"] is None and je["matched_topic"].tolist() == [-1, -1]
       and g["share_assigned_both"] == 0, "G2 verschobene Fassung ganz ohne Topic: nichts entsteht wieder, kein ARI ueber zugeordnete")
    try:
        gv.abgleich(np.array([0, 3]), np.array([0, 0]), [0])
        ok(False, "G2 Topic der Zuordnung fehlt in den Zugehoerigkeiten: Abbruch")
    except SystemExit as e:
        ok("fehlen" in str(e.code), "G2 Topic der Zuordnung fehlt in den Zugehoerigkeiten: Abbruch")
    ok(gv.spearman([1, 2], [2, 1]) is None and gv.spearman([1, 2, 3], [5, 5, 5]) is None and abs(gv.spearman([1, 2, 3], [9, 8, 7]) + 1) < 1e-12,
       "G2 Rangkorrelation: ohne Wert bei weniger als drei Paaren oder ohne Streuung")


def test_welt_a(t, mit_pipeline):
    w = Path(t) / "a"
    docs = welt_a(w)
    rc, text = rufe(w, "h", "hf,hs", "--belastbar", str(w / "belastbar.csv"))
    ok(rc == 0, f"G3 Lauf auf dem erfundenen Feld: Rueckgabe 0 ({rc})")
    e, ph, tp = lies(w, "h")
    ok(e["shift_years"] == {"hf": -1, "hs": 1} and e["documents_as_expected"] is True and e["verdicts"] == {}
       and e["jaccard_min"] == 0.75 and e["verdict_from_topics"] == 50 and e["benchmark_run"] == MASS,
       "G3 Verschiebung minus eins und plus eins erkannt, Dokumente wie erwartet, kein Urteil bei wenigen Topics")
    ok(all(e["documents"][n] == {"n_main": 250, "n_shifted": 250, "n_in_both": 250, "n_only_main_outside_shifted_years": 0,
                                 "n_only_shifted_outside_main_years": 0, "n_missing_in_shifted": 0, "n_missing_in_main": 0,
                                 "n_year_differs": 0, "as_expected": True} for n in ("hf", "hs")), "G3 Dokumente: 250 in allen Fassungen")
    r = {(n, p["phase"]): p["directions"][n] for p in e["phases"] for n in ("hf", "hs")}
    z = r[("hf", 2)]
    ok((z["years_main"], z["years_shifted"], z["years_common"]) == ([2006, 2010], [2005, 2010], [2006, 2010])
       and (z["n_publications_main"], z["n_publications_shifted"], z["n_common"], z["share_common"]) == (160, 188, 160, 1.0)
       and (z["n_topics_main"], z["n_topics_shifted"]) == (5, 6), "G3 frueher, Phase 2: Fenster, 160 gemeinsame von 160, Topics 5 und 6")
    ok(nah(z["share_assigned_both"], 126 / 132) and nah(z["share_topics_recovered"], 0.6) and nah(z["median_jaccard"], 0.8)
       and (z["n_topics_recovered"], z["n_recovered_same_configuration"]) == (3, 2) and nah(z["share_recovered_same_configuration"], 2 / 3)
       and (z["n_topics_without_common"], z["n_topics_half_lost"]) == (0, 0),
       "G3 frueher, Phase 2: 3 von 5 Topics wieder entstanden, 2 davon mit gleicher Konfiguration")
    ok(z["clear"] == {"n": 4, "recovered": 2, "same_configuration": 2} and z["close"] == {"n": 1, "recovered": 1, "same_configuration": 0}
       and z["by_configuration"]["m_ws"] == {"n": 2, "recovered": 1, "same_configuration": 1}
       and z["by_configuration"]["m_trend"] == {"n": 1, "recovered": 1, "same_configuration": 0},
       "G3 frueher, Phase 2: klare und knappe Topics, Weak Signals")
    ok(z["shares_main"] == {"m_ws": 0.4, "m_trend": 0.2, "m_ec": 0.2, "m_latent": 0.2}
       and z["shares_shifted"] == {"m_ws": round(2 / 6, 6), "m_trend": 0.0, "m_ec": round(2 / 6, 6), "m_latent": round(2 / 6, 6)}
       and nah(z["share_margin_below_0_10_main"], 0.2) and nah(z["share_margin_below_0_10_shifted"], 2 / 6)
       and nah(z["share_noise_main"], 28 / 160) and nah(z["share_noise_shifted"], (6 + 20 + 3) / 188),
       "G3 frueher, Phase 2: Anteile der Konfigurationen, knappe Topics, Anteil ohne Topic")
    t2 = tp[(tp["shifted_field"] == "hf") & (tp["phase"] == 2)].set_index("topic")
    ok(np.allclose(t2["best_jaccard"], [1, 0.8, 1, 0.5, 0.6]) and t2["matched_topic"].tolist() == [10, 11, 12, 13, 15]
       and t2["recovered"].tolist() == [True, True, True, False, False] and t2["same_configuration"].tolist() == [True, False, True, False, False]
       and t2["n_publications"].tolist() == [40, 30, 20, 30, 12] and t2["n_common"].tolist() == [40, 30, 20, 30, 12]
       and t2["matched_configuration"].tolist() == ["m_ws", "m_ec", "m_ec", "m_latent", "m_ws"]
       and t2["configuration"].tolist() == ["m_ws", "m_trend", "m_ec", "m_latent", "m_ws"]
       and np.allclose(t2["matched_margin"], [0.2, 0.05, 0.2, 0.02, 0.2]),
       "G3 frueher, Phase 2, je Topic: Ueberlappung 1, 0,8, 1, 0,5 und 0,6; Topic aus dem Vorjahr stoert die Ueberlappung nicht")
    z = r[("hf", 1)]
    ok((z["n_common"], z["n_publications_main"], z["n_publications_shifted"]) == (62, 90, 62) and nah(z["share_common"], 62 / 90)
       and z["ari"] == 1.0 and z["ari_assigned"] == 1.0 and z["share_assigned_both"] == 1.0 and nah(z["share_topics_recovered"], 2 / 3)
       and z["median_jaccard"] == 1.0 and z["share_recovered_same_configuration"] == 1.0
       and (z["n_topics_without_common"], z["n_topics_half_lost"]) == (1, 1) and z["clear"] == {"n": 2, "recovered": 1, "same_configuration": 1}
       and z["by_configuration"]["m_ws"] == {"n": 1, "recovered": 0, "same_configuration": 0} and z["membership_rho"]["m_ws"] is None,
       "G3 frueher, Phase 1: Topic nur im Grenzjahr hat keine gemeinsame Publikation, zaehlt im Nenner und entsteht nicht wieder")
    t1 = tp[(tp["shifted_field"] == "hf") & (tp["phase"] == 1)].set_index("topic")
    ok(t1["matched_topic"].tolist() == [20, -1, 21] and t1["n_common"].tolist() == [30, 0, 20] and pd.isna(t1.loc[1, "matched_configuration"])
       and t1["n_publications"].tolist() == [30, 20, 25], "G3 frueher, Phase 1, je Topic: ohne gemeinsame Publikation kein Gegenstueck")
    z = r[("hs", 2)]
    ok((z["n_common"], z["n_publications_shifted"]) == (126, 126) and nah(z["share_common"], 126 / 160) and z["ari"] == 1.0
       and z["share_assigned_both"] == 1.0 and nah(z["share_topics_recovered"], 0.8) and nah(z["share_recovered_same_configuration"], 0.75)
       and (z["n_topics_without_common"], z["n_topics_half_lost"]) == (1, 1) and z["clear"] == {"n": 4, "recovered": 3, "same_configuration": 2}
       and z["close"] == {"n": 1, "recovered": 1, "same_configuration": 1}
       and z["by_configuration"]["m_ws"] == {"n": 2, "recovered": 2, "same_configuration": 2},
       "G3 spaeter, Phase 2: 4 von 5 wieder entstanden, 3 davon mit gleicher Konfiguration")
    hs2 = tp[(tp["shifted_field"] == "hs") & (tp["phase"] == 2) & tp["recovered"]]
    mh = pd.read_csv(w / "aus_h/prior/output_phase2/signal_memberships.csv").set_index("topic")
    mw = pd.read_csv(w / "aus_hs/prior/output_phase2/signal_memberships.csv").set_index("topic")
    soll = {k: mh.loc[hs2["topic"], k].rank().reset_index(drop=True).corr(mw.loc[hs2["matched_topic"], k].rank().reset_index(drop=True)) for k in K}
    ok(all(nah(z["membership_rho"][k], soll[k]) for k in K), "G3 spaeter, Phase 2: Rangkorrelation der Zugehoerigkeiten ueber die vier wieder entstandenen Topics")
    z = r[("hs", 1)]
    ok((z["n_common"], z["n_publications_shifted"], z["share_common"]) == (90, 124, 1.0) and nah(z["share_assigned_both"], 50 / 75)
       and nah(z["share_topics_recovered"], 2 / 3) and z["share_recovered_same_configuration"] == 0.5 and z["n_topics_without_common"] == 0
       and z["by_configuration"]["m_ws"] == {"n": 1, "recovered": 1, "same_configuration": 0},
       "G3 spaeter, Phase 1: ein Topic geht ganz ins Rauschen, eines wechselt die Konfiguration")
    if mit_pipeline:
        from sklearn.metrics import adjusted_rand_score
        a = pd.Series({u: t for u, j, p, t in docs if p == 2})
        b = pd.read_csv(w / "aus_hf/prior/output_phase2/topic_assignments.csv").set_index("UID")["topic"].reindex(a.index)
        z = r[("hf", 2)]
        ok(nah(z["ari"], adjusted_rand_score(a, b)) and nah(z["ari_assigned"], adjusted_rand_score(a[(a >= 0) & (b >= 0)], b[(a >= 0) & (b >= 0)])),
           "G3 frueher, Phase 2: ARI wie sklearn ueber die gemeinsamen Publikationen")
    else:
        print("ausgelassen (--ohne-pipeline): G3 ARI gegen sklearn")
    # Massstab: Kontrolle zaehlt nicht mit
    m = r[("hf", 2)]["benchmark"]
    ok(m["n_runs"] == 5 and m["share_topics_recovered"] == {"min": 0.55, "median": 0.62, "max": 0.7}
       and m["share_recovered_same_configuration"] == {"min": 0.66, "median": 0.75, "max": 0.9} and m["run"] == MASS and len(m["file_sha256"]) == 16,
       "G3 Massstab: fuenf Startwerte, die Zeile der Einstellung des Laufs selbst zaehlt nicht mit")
    # beide Richtungen zusammen und belastbare Topics
    zus = {p["phase"]: p["all_directions"] for p in e["phases"]}
    ok(zus[2]["all"] == {"n": 5, "recovered": 2, "same_configuration": 1} and zus[2]["clear"] == {"n": 4, "recovered": 1, "same_configuration": 1}
       and zus[2]["close"] == {"n": 1, "recovered": 1, "same_configuration": 0} and zus[2]["share_topics_recovered"] == 0.4
       and zus[2]["share_recovered_same_configuration"] == 0.5 and zus[1]["all"] == {"n": 3, "recovered": 1, "same_configuration": 1}
       and zus[2]["directions"] == ["hf", "hs"], "G3 beide Richtungen zusammen: in Phase 2 entstehen 2 von 5 Topics in beiden wieder, 1 mit gleicher Konfiguration")
    ok(zus[2]["robust"] == {"all_directions": {"n": 2, "recovered": 1, "same_configuration": 1},
                            "weak_signals_all_directions": {"n": 1, "recovered": 1, "same_configuration": 1},
                            "hf": {"n": 2, "recovered": 1, "same_configuration": 1}, "hs": {"n": 2, "recovered": 2, "same_configuration": 1}}
       and zus[1]["robust"]["all_directions"] == {"n": 1, "recovered": 1, "same_configuration": 1},
       "G3 belastbare Topics: nur die des Feldes, je Richtung und zusammen")
    # Tabelle je Phase
    zeile = ph[(ph["shifted_field"] == "hs") & (ph["phase"] == 2)].iloc[0]
    ok(len(ph) == 4 and len(tp) == 16 and zeile["years_common"] == "2007-2010" and zeile["n_common"] == 126 and zeile["shift_years"] == 1
       and nah(zeile["share_topics_recovered"], 0.8) and zeile["weak_signal_recovered"] == 2 and nah(zeile["benchmark_share_topics_recovered_min"], 0.55)
       and nah(zeile["benchmark_ari_max"], 0.6) and zeile["benchmark_n_runs"] == 5 and not zeile["rule_applies"] and pd.isna(zeile["verdict"])
       and zeile["n_runs_below_share_topics_recovered"] == 5 and zeile["n_runs_below_share_recovered_same_configuration"] == 2,
       "G3 Tabelle je Phase: vier Zeilen mit Kennzahlen und Massstab; Tabelle je Topic: 16 Zeilen")
    ok("kein Urteil (weniger als 50 Topics im Hauptfeld)" in text and "Urteile nach der Leseregel" not in text and "wie erwartet" in text
       and "belastbare Topics: 1 von 2" in text, "G3 Konsole: kein Urteil bei wenigen Topics, belastbare Topics genannt")
    # G8: Zugriffsprotokoll und Inhalte
    prot = [json.loads(x) for x in (w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text().splitlines()]
    ok(len(prot) == 6 and [(x["feld"], x["phase"]) for x in prot] == [("h", 1), ("h", 2), ("hf", 1), ("hf", 2), ("hs", 1), ("hs", 2)]
       and all(x["lauf"] == LAUF and x["skript"] == "grenzverschiebung.py" and x["datei"].endswith("topic_assignments.csv") for x in prot),
       "G8 Zugriffsprotokoll: ein Eintrag je gelesener Zuordnung mit Laufkennung, Feld und Phase")
    alles = text + "".join(p.read_text(encoding="utf-8") for p in (w / "aus").iterdir()) + (w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text()
    ok("GEHEIM" not in alles and "W:0" not in alles, "G8 keine Titel und keine Kennungen in Konsole, Ausgaben und Zugriffsprotokoll")
    # G9: eigener Prozess
    r9 = subprocess.run([sys.executable, "-I", "-B", str(HIER / "grenzverschiebung.py"), "--lauf", LAUF, "--feld", "h", "--verschoben", "hf,hs",
                         "--massstab", MASS, "--aus", str(w / "aus9"), "--wurzel", str(w), "--tabelle", str(w / "phasen.json")],
                        capture_output=True, text=True)
    e9 = json.loads((w / "aus9" / "grenzverschiebung_h.json").read_text()) if r9.returncode == 0 else {"phases": [{}, {}]}
    ok(r9.returncode == 0 and [p.get("directions") for p in e9["phases"]] == [p["directions"] for p in e["phases"]],
       f"G9 Aufruf als eigener Prozess mit -I -B: gleiche Zahlen ({r9.returncode}; {r9.stderr[-200:]})")
    ok("robust" not in json.loads((w / "aus9" / "grenzverschiebung_h.json").read_text())["phases"][1]["all_directions"],
       "G9 ohne --belastbar keine Zaehlung der belastbaren Topics")


def test_regel(t):
    w = Path(t) / "regel"
    welt_a(w)
    schreibe_massstab(w, "h", 2, [0.6, 0.62, 0.7, 0.65, 0.61], [0.7, 0.8, 0.75, 0.66, 0.9])    # kleinster Wert genau getroffen
    alt = gv.URTEIL_AB
    try:
        gv.URTEIL_AB = 3
        rc, text = rufe(w, "h", "hf,hs")
        e, ph, _ = lies(w, "h")
    finally:
        gv.URTEIL_AB = alt
    r = {(n, p["phase"]): p["directions"][n]["rule"] for p in e["phases"] for n in ("hf", "hs")}
    ok(rc == 0 and e["verdicts"] == {"1": {"hf": gv.STAERKER, "hs": gv.STAERKER}, "2": {"hf": gv.NICHT_STAERKER, "hs": gv.NICHT_STAERKER}},
       "G4 Urteile: Phase 1 staerker als ein anderer Startwert, Phase 2 nicht")
    a = r[("hf", 2)]
    ok(a["applies"] and a["share_topics_recovered"] == {"value": 0.6, "min": 0.6, "median": 0.62, "at_least_min": True, "distance_to_min": 0.0,
                                                         "distance_to_median": -0.02, "n_runs_below": 0}
       and a["share_recovered_same_configuration"]["at_least_min"] and a["share_recovered_same_configuration"]["n_runs_below"] == 1
       and nah(a["share_recovered_same_configuration"]["distance_to_min"], 2 / 3 - 0.66),
       "G4 frueher, Phase 2: genau der kleinste Wert zaehlt als nicht darunter; Abstaende und Zahl der Startwerte darunter")
    b = r[("hf", 1)]
    ok(b["verdict"] == gv.STAERKER and b["share_topics_recovered"]["at_least_min"] is False and nah(b["share_topics_recovered"]["distance_to_min"], 2 / 3 - 0.7)
       and b["share_topics_recovered"]["n_runs_below"] == 0 and b["share_recovered_same_configuration"]["at_least_min"] is True,
       "G4 frueher, Phase 1: eine Groesse unter dem kleinsten Wert genuegt fuer das Urteil staerker")
    c = r[("hs", 1)]
    ok(c["share_recovered_same_configuration"]["at_least_min"] is False and nah(c["share_recovered_same_configuration"]["distance_to_median"], 0.5 - 1.0),
       "G4 spaeter, Phase 1: gleiche Konfiguration unter dem kleinsten Wert")
    ok("Urteile nach der Leseregel: 4, davon staerker als ein anderer Startwert: 2" in text and "STAERKER als ein anderer Startwert" in text
       and set(ph["verdict"]) == {gv.STAERKER, gv.NICHT_STAERKER} and ph["rule_applies"].all(), "G4 Konsole und Tabelle nennen die Urteile")
    # nichts wieder entstanden: staerker, gleiche Konfiguration ohne Wert
    w2 = Path(t) / "regel2"
    welt_a(w2)
    d = w2 / "aus_hs/prior/output_phase2"
    z = pd.read_csv(d / "topic_assignments.csv")
    z["topic"] = np.where(z["topic"] >= 0, 30, -1)
    z.to_csv(d / "topic_assignments.csv", index=False)
    pd.read_csv(d / "signal_memberships.csv").head(1).to_csv(d / "signal_memberships.csv", index=False)
    try:
        gv.URTEIL_AB = 3
        rc, _ = rufe(w2, "h", "hs")
        e2, _, _ = lies(w2, "h")
    finally:
        gv.URTEIL_AB = alt
    x = e2["phases"][1]["directions"]["hs"]
    ok(rc == 0 and x["n_topics_recovered"] == 0 and x["share_recovered_same_configuration"] is None and x["rule"]["verdict"] == gv.STAERKER
       and x["rule"]["share_recovered_same_configuration"]["at_least_min"] is None and "all_directions" in e2["phases"][1],
       "G4 kein Topic entsteht wieder: gleiche Konfiguration ohne Wert, Urteil staerker; eine Richtung allein geht auch")


def test_welt_b(t):
    w = Path(t) / "b"
    welt_b(w)
    rc, text = rufe(w, "p", "pf,ps")
    e, ph, tp = lies(w, "p")
    ok(rc == 0 and e["shift_years"] == {"pf": -1, "ps": 1}, f"G5 Feld mit einer Phase: Beginn ein Jahr frueher und spaeter erkannt ({rc})")
    ok(e["documents"]["pf"] == {"n_main": 100, "n_shifted": 107, "n_in_both": 100, "n_only_main_outside_shifted_years": 0,
                                "n_only_shifted_outside_main_years": 7, "n_missing_in_shifted": 0, "n_missing_in_main": 0, "n_year_differs": 0,
                                "as_expected": True}
       and e["documents"]["ps"]["n_only_main_outside_shifted_years"] == 10 and e["documents"]["ps"]["as_expected"],
       "G5 Publikationen aus dem zusaetzlichen oder weggefallenen Jahr zaehlen nicht als Abweichung")
    a, b = e["phases"][0]["directions"]["pf"], e["phases"][0]["directions"]["ps"]
    ok((a["n_common"], a["share_common"], a["share_topics_recovered"], a["share_recovered_same_configuration"]) == (100, 1.0, 1.0, 1.0)
       and (b["n_common"], b["share_common"], b["share_topics_recovered"], b["share_recovered_same_configuration"]) == (90, 0.9, 1.0, 0.5)
       and a["years_common"] == [2001, 2010] and b["years_common"] == [2002, 2010] and a["ari"] == 1.0,
       "G5 Vergleich ueber die gemeinsamen Jahre: 100 und 90 Publikationen")
    ok(e["phases"][0]["all_directions"]["all"] == {"n": 2, "recovered": 2, "same_configuration": 1} and len(tp) == 4 and len(ph) == 2,
       "G5 beide Richtungen zusammen")
    prot = (w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text().splitlines()
    ok(len(prot) == 3, "G8 Zugriffsprotokoll: drei Eintraege fuer drei gelesene Zuordnungen")


def test_nur_pruefen(t):
    w = Path(t) / "np"
    welt_a(w)
    rc, text = rufe(w, "h", "hf,hs", "--belastbar", str(w / "belastbar.csv"), "--nur-pruefen")
    prot = [json.loads(x) for x in (w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text().splitlines()]
    ok(rc == 0 and not (w / "aus").exists() and [(x["feld"], x["phase"]) for x in prot] == [("h", 1), ("h", 2)]
       and "Phase 2 (2006 bis 2010): 160 Publikationen, 5 Topics, Massstab mit 5 Startwerten, belastbare Topics 2; kein Urteil" in text
       and "hf (1 Jahr frueher), hs (1 Jahr spaeter). Nur geprueft, nichts geschrieben." in text,
       "G10 nur pruefen: liest nur das Hauptfeld, nennt Publikationen, Topics und Massstab, schreibt nichts")
    for name in ("hf", "hs"):                          # verschobene Fassungen muessen dafuer noch nicht gerechnet sein
        for nr in (1, 2):
            (w / f"aus_{name}/prior/output_phase{nr}/topic_assignments.csv").unlink()
    rc, _ = rufe(w, "h", "hf,hs", "--nur-pruefen")
    ok(rc == 0, "G10 nur pruefen: geht ohne die Ergebnisse der verschobenen Fassungen")
    rc, _ = rufe(w, "h", "hx", "--nur-pruefen")
    ok(isinstance(rc, str) and "nicht einheitlich" in rc, "G10 nur pruefen: Abbruch bei uneinheitlicher Verschiebung")
    d = w / "aus_h/prior/output_phase2/topic_assignments.csv"
    z = pd.read_csv(d)
    z = pd.concat([z, pd.DataFrame({"Title": ["GEHEIM"] * 3, "UID": ["Z:1", "Z:2", "Z:3"], "Year": [np.nan] * 3, "topic": [-1] * 3})])
    z.to_csv(d, index=False)
    rc, _ = rufe(w, "h", "hf,hs", "--nur-pruefen")
    ok(isinstance(rc, str) and "h, Phase 2: 3 Publikationen ohne Jahr" in rc, "G10 nur pruefen: Publikationen ohne Jahr im Hauptfeld fallen vor den Laeufen auf")
    (w / "aus_h/prior/v26" / MASS / "phase1/sensitivitaet/sensitivity_topic_recurrence_runs.csv").unlink()
    z[z["Year"].notna()].to_csv(d, index=False)
    rc, _ = rufe(w, "h", "hf,hs", "--nur-pruefen")
    ok(isinstance(rc, str) and "Massstab fehlt" in rc, "G10 nur pruefen: fehlender Massstab faellt vor den Laeufen auf")


def test_dokumente(t):
    for art, feld_, schluessel in (("fehlt", "hf", "n_missing_in_shifted"), ("zuviel", "hf", "n_missing_in_main"), ("jahr", "hs", "n_year_differs")):
        w = Path(t) / f"dok_{art}"
        welt_a(w, fehler=art)
        rc, text = rufe(w, "h", "hf,hs")
        e, _, _ = lies(w, "h")
        d = e["documents"][feld_]
        ok(rc == 1 and d[schluessel] == 1 and d["as_expected"] is False and e["documents_as_expected"] is False and "ACHTUNG" in text
           and "NICHT wie erwartet" in text and len(e["phases"]) == 2,
           f"G6 Dokumente weichen ab ({art}): Rueckgabe 1, Zahl genannt, Ausgaben trotzdem geschrieben")
    anderes = "hs" if feld_ == "hf" else "hf"
    ok(e["documents"][anderes]["as_expected"] is True, "G6 die andere Fassung bleibt wie erwartet")


def test_abbrueche(t):
    w = Path(t) / "ab"
    welt_a(w)
    for name in ("h1", "hx", "hg"):
        for nr in range(1, len(TABELLE["felder"][name]["phasen"]) + 1):
            schreibe_phase(w, name, nr, [("W:0", TABELLE["felder"][name]["phasen"][nr - 1]["jahre"][0], 0)], {0: ("m_ws", 0.2)})
    for verschoben, teil, text in (("h1", "Phasen", "andere Zahl der Phasen"), ("hx", "nicht einheitlich", "uneinheitliche Verschiebung"),
                                   ("hg", "keine", "keine Verschiebung"),
                                   ("h", "ohne das Hauptfeld", "Hauptfeld unter den verschobenen"), ("hf,hf", "jede einmal", "Fassung doppelt genannt"),
                                   ("gibtsnicht", "gibt es nicht", "unbekanntes Feld")):
        rc, _ = rufe(w, "h", verschoben)
        ok(isinstance(rc, str) and teil in rc and not (w / "aus").exists(), f"G7 Abbruch: {text}")
    rc, _ = rufe(w, "h", "hf", massstab="C-20990102")
    ok(isinstance(rc, str) and "Massstab fehlt" in rc, "G7 Abbruch: Massstab fehlt")
    rc, _ = rufe(w, "h", "hf", lauf="heute")
    ok(isinstance(rc, str) and "Laufkennungen" in rc, "G7 Abbruch: falsche Laufkennung")
    b = pd.read_csv(w / "belastbar.csv")
    b[b["feld"] != "h"].to_csv(w / "b_leer.csv", index=False)
    b.assign(topic=b["topic"] + 1).to_csv(w / "b_anders.csv", index=False)
    b.drop(columns="belastbar").to_csv(w / "b_spalte.csv", index=False)
    for datei, teil in (("b_leer.csv", "keine Zeilen"), ("b_anders.csv", "andere Topics"), ("b_spalte.csv", "Spalten fehlen")):
        rc, _ = rufe(w, "h", "hf", "--belastbar", str(w / datei))
        ok(isinstance(rc, str) and teil in rc, f"G7 Abbruch: Tabelle der belastbaren Topics ({teil})")
    (w / "aus_hf/prior/output_phase2/signal_memberships.csv").unlink()
    rc, _ = rufe(w, "h", "hf")
    ok(isinstance(rc, str) and "signal_memberships.csv fehlt" in rc, "G7 Abbruch: Zugehoerigkeiten fehlen")
    w2 = Path(t) / "ab2"
    welt_a(w2, fehler="topics")
    rc, _ = rufe(w2, "h", "hf")
    ok(isinstance(rc, str) and "verschiedene Topics" in rc, "G7 Abbruch: Zuordnung und Zugehoerigkeiten nennen verschiedene Topics")
    d = w2 / "aus_hs/prior/output_phase1/topic_assignments.csv"
    z = pd.read_csv(d)
    z.loc[0, "Year"] = 2009
    z.to_csv(d, index=False)
    rc, _ = rufe(w2, "h", "hs")
    ok(isinstance(rc, str) and "ausserhalb des Fensters" in rc, "G7 Abbruch: Jahr ausserhalb des Fensters der Phase")
    z = pd.read_csv(d)
    z.loc[0, "Year"] = 2001
    z.loc[1, "UID"] = z.loc[0, "UID"]
    z.to_csv(d, index=False)
    rc, _ = rufe(w2, "h", "hs")
    ok(isinstance(rc, str) and "doppelt" in rc, "G7 Abbruch: Kennung doppelt")


def main():
    mit_pipeline = "--ohne-pipeline" not in sys.argv[1:]
    if mit_pipeline:
        test_festwerte()
    else:
        print("ausgelassen (--ohne-pipeline): G1 Festwerte gegen config und schicht18")
    test_abgleich(mit_pipeline)
    with tempfile.TemporaryDirectory() as t:
        test_welt_a(t, mit_pipeline)
        test_regel(t)
        test_welt_b(t)
        test_nur_pruefen(t)
        test_dokumente(t)
        test_abbrueche(t)
    fehler = [x for b_, x in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
