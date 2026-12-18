#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_phasenwahl.py: Pruefungen des Moduls phasenwahl.py an erfundenem Material.

Aufruf: python3 -I -B test_phasenwahl.py [Ordner mit phasenwahl.py]
Alle Reihen und Dateien entstehen im Test selbst; es wird kein Korpus gelesen.
"""
import csv
import io
import itertools
import json
import os
import sys
import tempfile

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
# das Modul liegt neben diesem Test (Pipeline: phasenschalter/) oder eine Ebene darueber (Modul/pruefung/)
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else
                (HIER if os.path.exists(os.path.join(HIER, "phasenwahl.py")) else os.path.dirname(HIER)))
import phasenwahl as pw  # noqa: E402

ZAHL = {"pruefungen": 0, "fehler": 0}


def pruefe(bedingung, text):
    ZAHL["pruefungen"] += 1
    if not bedingung:
        ZAHL["fehler"] += 1
        print("FEHLER:", text)


def erfinde(n, start, steig, bruch, s, rng):
    mu = np.empty(n)
    mu[0] = start
    for i in range(1, n):
        mu[i] = mu[i - 1] + steig[sum(1 for x in bruch if i > x)]
    return rng.poisson(np.exp(mu + rng.normal(0.0, s, n))).astype(float)


def t1_suche():
    """Die Baumsuche liefert dieselben Quadratsummen und Lagen wie vollstaendiges Durchzaehlen."""
    rng = np.random.default_rng(1)
    for fall in range(10):
        n = int(rng.integers(14, 22))
        t = np.arange(1990, 1990 + n, dtype=float)
        y = np.round(np.exp(1.5 + 0.2 * np.arange(n) + rng.normal(0, 0.3, n))) + 1
        m_rand, m_zw = int(rng.integers(1, 4)), int(rng.integers(0, 4))
        L = pw.entkorrelierer(pw.varianz(y, [None, 0.0, 0.01][fall % 3]), [0.0, 0.4][fall % 2])
        su = pw.Suche(t, L, m_rand, m_zw)
        B = 5
        Y = np.column_stack([L @ np.log(y)] + [L @ rng.normal(0, 1, n) for _ in range(B - 1)])
        K = min(4, su.k_tech)
        ss, lagen, alle = su.beste(Y, K, mit_lagen=True)
        tot = (Y ** 2).sum(0)
        for k in range(K + 1):
            best, arg = np.full(B, np.inf), [None] * B
            for cfg in itertools.combinations(range(m_rand, n - m_rand), k):
                if any(cfg[i + 1] - cfg[i] < m_zw + 1 for i in range(k - 1)):
                    continue
                Xw = L @ np.column_stack([np.ones(n), t - t.mean()] + [np.maximum(t - t[i], 0) for i in cfg])
                beta, *_ = np.linalg.lstsq(Xw, Y, rcond=None)
                r = ((Y - Xw @ beta) ** 2).sum(0)
                for b in range(B):
                    if r[b] < best[b] - 1e-12:
                        best[b], arg[b] = r[b], cfg
            d = float(np.max(np.abs((tot - ss[k]) - best) / np.maximum(best, 1e-12)))
            pruefe(d < 1e-7, "Suche Fall %d k=%d: Quadratsumme weicht ab (%.2e)" % (fall, k, d))
            pruefe(tuple(lagen[k]) == tuple(arg[0]), "Suche Fall %d k=%d: Lage weicht ab" % (fall, k))
            if k == K and K >= 1:
                pruefe(all(tuple(int(i) for i in alle[b]) == tuple(arg[b]) for b in range(B)),
                       "Suche Fall %d: Lagen je Spalte weichen ab" % fall)
    for n, mr, mz, soll in ((20, 2, 2, 6), (9, 2, 2, 2), (6, 2, 2, 1), (30, 3, 1, 12)):
        pruefe(pw.Suche(np.arange(n, dtype=float), np.eye(n), mr, mz).k_tech == soll, "k_tech fuer n=%d" % n)


def t2_reihe():
    """Regeln fuer den Beginn der Reihe."""
    jahre = list(range(1980, 2000))
    werte = [0, 2, 0, 0, 1, 3, 0, 5, 8, 12, 20, 40, 60, 80, 90, 95, 99, 120, 150, 160]
    abstr = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 36, 50, 70, 85, 90, 97, 118, 149, 158]
    t, y, i = pw.reihe_bilden(jahre, werte, beginn="erste")
    pruefe(i["beginn"] == 1981 and y[0] == 2, "Beginn erste")
    t, y, i = pw.reihe_bilden(jahre, werte, beginn="nach_erster")
    pruefe(i["beginn"] == 1982 and i["jahre_ohne_publikation_in_der_reihe"] == 3, "Beginn nach_erster")
    t, y, i = pw.reihe_bilden(jahre, werte, beginn="nach_null")
    pruefe(i["beginn"] == 1987, "Beginn nach_null")
    t, y, i = pw.reihe_bilden(jahre, werte, beginn=10)
    pruefe(i["beginn"] == 1989, "Beginn mit Mindestzahl")
    t, y, i = pw.reihe_bilden(jahre, werte, beginn="auto", mit_abstract=abstr)
    pruefe(i["beginn"] == 1991 and i["beginn_regel"] == "abstract", "Beginn nach Abstracts")
    pruefe(i["publikationen_vor_beginn"] == sum(werte[:11]), "Publikationen vor dem Beginn")
    t, y, i = pw.reihe_bilden(jahre, werte, beginn="auto")
    pruefe(i["beginn_regel"] == "nach_erster", "auto ohne Abstracts")
    t, y, i = pw.reihe_bilden(jahre[11:], werte[11:], beginn="auto", mit_abstract=abstr[11:])
    pruefe(i["beginn_regel"] == "nach_erster" and i["beginn"] == 1992, "Abstracts von Anfang an: Jahr nach der ersten Publikation")
    t, y, i = pw.reihe_bilden(jahre, werte, beginn="nach_null", ende=1995)
    pruefe(int(t[-1]) == 1995, "Ende begrenzt die Reihe")
    ph = pw.phasen_bilden(jahre, werte, [1990, 1995], abstr)
    pruefe([(p["von"], p["bis"]) for p in ph] == [(1980, 1990), (1991, 1995), (1996, 1999)], "Phasen: Bruchjahr in der frueheren Phase")
    pruefe(sum(p["publikationen"] for p in ph) == sum(werte) and sum(p["mit_abstract"] for p in ph) == sum(abstr), "Phasen: Summen")


def t3_zaehlmodell():
    """Das Zaehlmodell ist am Ende angepasst: Die Schaetzgleichungen sind erfuellt."""
    rng = np.random.default_rng(3)
    n = 40
    t = np.arange(n, dtype=float)
    y = erfinde(n, 0.5, [0.3, 0.08], [18], 0.05, rng)
    for k in (0, 1, 2):
        na = pw.zaehl_anpassung(t, y, 0.002, k)
        X = np.column_stack([np.ones(n), t - t.mean()] + [np.maximum(t - t[i], 0.0) for i in na["pos"]])
        score = X.T @ ((y - na["mu"]) / (1.0 + 0.002 * na["mu"]))
        pruefe(float(np.max(np.abs(score))) < 1e-5 * float(np.abs(y).sum()), "Schaetzgleichungen k=%d" % k)
    na = pw.zaehl_anpassung(t, y, "moment", 1)
    fg = n - 4
    pruefe(na["s2"] == 0.0 or abs(na["pearson"] - fg) < 1e-3 * fg, "Momentenschaetzer: Pearson-Summe gleich Freiheitsgrade")
    pruefe(abs(na["pos"][0] - 18) <= 2, "Zaehlmodell findet den Bruch nahe Position 18")
    pruefe(abs(pw._beta_gestutzt(2.5) - 0.97756) < 1e-4, "Ausgleichsfaktor des gestutzten Schaetzers")
    est = [pw.s2_aus_differenzen(np.log(yy + 0.5), yy + 0.5) for yy in (erfinde(60, 3.0, [0.1], [], 0.05, rng) for _ in range(40))]
    pruefe(0.0012 < float(np.median(est)) < 0.0045, "s2 aus Differenzen in der Naehe von 0,0025 (Median %.5f)" % float(np.median(est)))


def t4_test_und_kern():
    """Teststufe und Kern: gleiche Saat gleiches Ergebnis, bekannte Bruchpunkte werden gefunden."""
    rng = np.random.default_rng(5)
    n = 44
    t = np.arange(1983, 1983 + n, dtype=float)
    y = erfinde(n, 3.0, [0.25, 0.05, 0.15], [18, 32], 0.04, rng)
    for ziehung in ("vorzeichen", "permutation", "modell"):
        na = pw.zaehl_anpassung(t, y, "moment", 0)
        a = pw.teststufe(t, na["z"], na["v"], 0, B=199, rng=np.random.default_rng(9), ziehung=ziehung, s2=na["s2"])
        b = pw.teststufe(t, na["z"], na["v"], 0, B=199, rng=np.random.default_rng(9), ziehung=ziehung, s2=na["s2"])
        pruefe(0.0 < a["p"] <= 1.0 and a["p"] == b["p"], "Teststufe %s: p-Wert zulaessig und wiederholbar" % ziehung)
        pruefe(a["p"] <= 0.05, "Teststufe %s: klarer Bruch wird erkannt" % ziehung)
    k1 = pw.kern(t, y, B=499, saat=7)
    k2 = pw.kern(t, y, B=499, saat=7)
    pruefe(k1["pos"] == k2["pos"], "Kern wiederholbar")
    pruefe(k1["k"] == 2 and all(abs(p - b) <= 2 for p, b in zip(k1["pos"], (18, 32))), "Kern findet zwei Bruchpunkte nahe 18 und 32: %s" % (k1["pos"],))
    pruefe(pw.kern(t, y, B=499, saat=7, fehler="ar1")["k"] <= k1["k"], "Variante mit autokorrelierten Fehlern waehlt nicht mehr Bruchpunkte")
    # Reihen ohne Bruch: Der Test darf in rund 5 Prozent der Faelle anschlagen. Bei 60 Reihen sind mehr als
    # 8 Fehlalarme mit weniger als einem halben Prozent Wahrscheinlichkeit zu erwarten.
    r0 = np.random.default_rng(12)
    alarme = sum(pw.kern(t, erfinde(n, 3.0, [0.13], [], 0.04, r0), B=199, saat=100 + i)["k"] > 0 for i in range(60))
    pruefe(alarme <= 8, "Reihen ohne Bruch: %d Fehlalarme in 60 Reihen" % alarme)
    kl = pw.kern(t, np.maximum(y, 1.0), B=499, saat=7, modell="log", ziehung="permutation", gewichte="differenzen")
    pruefe(kl["k"] >= 2, "Modell log laeuft und findet die Bruchpunkte")
    st = pw.teststufe(np.arange(7, dtype=float), np.log(np.arange(7) + 5.0), np.ones(7), 1, B=19, rng=np.random.default_rng(1))
    pruefe(st is None, "Technische Obergrenze: keine weitere Stufe moeglich")


def t5_auswertung(ordner):
    """Vollstaendige Auswertung mit Ausgaben; letztes Jahr unvollstaendig."""
    rng = np.random.default_rng(42)
    n = 50
    jahre = list(range(1977, 1977 + n))
    y = erfinde(n, -1.0, [0.33, 0.09, 0.15], [24, 40], 0.04, rng)
    y[-1] = int(y[-1] * 0.8)
    abstr = [0 if j < 1991 else int(v * 0.95) for j, v in zip(jahre, y)]
    erg = pw.analyse(jahre, [int(v) for v in y], feld="erfunden", mit_abstract=abstr, B=499, B_vor=299, B_res=299, B_stab=199,
                     letztes_jahr="pruefen", vergleich={"name": "wahre Bruchjahre", "jahre": [2001, 2017]})
    erg["feld_name"] = "Erfundenes Feld"
    e = erg["ergebnis"]
    pruefe(erg["reihe"]["beginn"] == 1991 and erg["reihe"]["beginn_regel"] == "abstract", "Auswertung: Beginn 1991")
    pruefe(not erg["letztes_jahr"]["in_anpassung"], "Auswertung: letztes Jahr als unvollstaendig erkannt")
    pruefe(e["k"] == 2 and abs(e["bruchjahre"][0] - 2001) <= 2 and abs(e["bruchjahre"][1] - 2017) <= 2, "Auswertung: Bruchjahre %s" % e["bruchjahre"])
    pruefe(all(lo <= b <= hi for b, (lo, hi) in zip(e["bruchjahre"], e["bruch_intervalle"])), "Auswertung: Intervalle enthalten das Bruchjahr")
    pruefe(len(erg["phasen"]) == e["k"] + 1 and erg["phasen"][0]["bis"] == e["bruchjahre"][0], "Auswertung: Phasen")
    pruefe(sum(p["publikationen"] for p in erg["phasen"]) == int(y.sum()), "Auswertung: Phasen decken alle Publikationen")
    pruefe(len(erg["pruefungen"]["stabilitaet"]) >= 8, "Auswertung: Stabilitaet gerechnet")
    basis = os.path.join(ordner, "phasenwahl_erfunden")
    pw._schreibe_json(erg, basis + ".json")
    zurueck = json.load(io.open(basis + ".json", encoding="utf-8"))
    pruefe(zurueck["ergebnis"]["bruchjahre"] == e["bruchjahre"], "Auswertung: JSON lesbar")
    pw.schreibe_phasen_csv(erg, basis + "_phasen.csv")
    zeilen = list(csv.reader(io.open(basis + "_phasen.csv", encoding="utf-8-sig"), delimiter=";"))
    pruefe(len(zeilen) == e["k"] + 2, "Auswertung: CSV mit einer Zeile je Phase")
    text = pw.kurzbericht(zurueck)
    pruefe("\u2014" not in text and "\u2013" not in text, "Kurzbericht ohne Gedankenstriche")
    pruefe("Bruchpunkt" in text and "Stabilit\u00e4t" in text, "Kurzbericht vollstaendig")
    try:
        bilder = pw.zeichne(zurueck, basis, sprache="de") + pw.zeichne(zurueck, basis + "_en", sprache="en")
        pruefe(all(os.path.getsize(b) > 20000 for b in bilder if b.endswith(".png")), "Abbildungen geschrieben")
    except ImportError:
        print("Hinweis: matplotlib fehlt, Abbildung nicht geprueft")


def t5b_letztes_jahr(ordner):
    """Standard: Das letzte Jahr geht immer in die Anpassung ein; die Pruefung wird nur berichtet."""
    rng = np.random.default_rng(42)
    n = 50
    jahre = list(range(1977, 1977 + n))
    y = erfinde(n, -1.0, [0.33, 0.09, 0.15], [24, 40], 0.04, rng)
    y[-1] = int(y[-1] * 0.8)
    werte = [int(v) for v in y]
    abstr = [0 if j < 1991 else int(v * 0.95) for j, v in zip(jahre, y)]
    kw = dict(feld="erfunden", mit_abstract=abstr, B=499, B_vor=299, B_res=299, B_stab=199, stabil=False)
    drin = pw.analyse(jahre, werte, **kw)
    lj = drin["letztes_jahr"]
    pruefe(drin["einstellungen"]["letztes_jahr"] == "drin" and lj["modus"] == "drin", "Standard ist 'drin'")
    pruefe(lj["in_anpassung"] and drin["reihe"]["ende"] == jahre[-1], "drin: letztes Jahr in der Anpassung")
    pruefe(lj.get("unter_der_fortschreibung") is True and lj["p_tief"] <= 0.05 and lj["anteil_am_erwarteten"] < 1.0,
           "drin: Pruefung berichtet, Wert liegt unter der Fortschreibung")
    pruefe(isinstance(lj.get("bruchjahre_ohne_letztes_jahr"), list), "drin: Bruchjahre ohne das letzte Jahr berichtet")
    pruef = pw.analyse(jahre, werte, letztes_jahr="pruefen", **kw)
    raus = pw.analyse(jahre, werte, letztes_jahr="raus", **kw)
    pruefe(not pruef["letztes_jahr"]["in_anpassung"] and pruef["reihe"]["ende"] == jahre[-2], "pruefen: das Jahr faellt aus der Anpassung")
    pruefe(abs(pruef["letztes_jahr"]["p_tief"] - lj["p_tief"]) < 1e-12 and pruef["letztes_jahr"]["erwartet"] == lj["erwartet"],
           "drin und pruefen: dieselbe Pruefung")
    pruefe(pruef["ergebnis"]["bruchjahre"] == lj["bruchjahre_ohne_letztes_jahr"], "drin: berichtete Bruchjahre ohne das Jahr wie im Lauf ohne das Jahr")
    pruefe(not raus["letztes_jahr"]["in_anpassung"] and "p_tief" not in raus["letztes_jahr"], "raus: ohne Pruefung, Jahr nicht in der Anpassung")
    pruefe(raus["ergebnis"]["bruchjahre"] == pruef["ergebnis"]["bruchjahre"], "raus und pruefen: gleiche Bruchjahre")
    pruefe(sum(ph["publikationen"] for ph in drin["phasen"]) == sum(werte) and drin["phasen"][-1]["bis"] == jahre[-1],
           "drin: Phasen decken alle Jahre")
    text = pw.kurzbericht(json.loads(json.dumps(pw._json_tauglich(drin))))
    pruefe("Festlegung" in text and "unter der Fortschreibung" in text, "Kurzbericht nennt Festlegung und Pruefung")
    pruefe("\u2014" not in text and "\u2013" not in text, "Kurzbericht (drin) ohne Gedankenstriche")
    try:
        d2 = json.loads(json.dumps(pw._json_tauglich(drin)))
        d2["feld_name"] = "Erfundenes Feld"
        bilder = pw.zeichne(d2, os.path.join(ordner, "phasenwahl_drin"), sprache="de", formate=("png",))
        pruefe(all(os.path.getsize(b) > 20000 for b in bilder), "Abbildung (drin) geschrieben")
    except ImportError:
        print("Hinweis: matplotlib fehlt, Abbildung nicht geprueft")
    # ein unauffaelliges letztes Jahr: keine Meldung, Jahr bleibt drin
    y2 = erfinde(n, -1.0, [0.33, 0.09, 0.15], [24, 40], 0.04, np.random.default_rng(42))
    ok = pw.analyse(jahre, [int(v) for v in y2], **kw)
    pruefe(ok["letztes_jahr"]["in_anpassung"] and ok["letztes_jahr"].get("unter_der_fortschreibung") is False,
           "drin: unauffaelliges Jahr ohne Meldung")
    try:
        pw.analyse(jahre, werte, letztes_jahr="vielleicht", **kw)
        pruefe(False, "unbekannte Einstellung wird abgewiesen")
    except ValueError:
        pruefe(True, "unbekannte Einstellung wird abgewiesen")


def t6_korpus(ordner):
    """Zaehlen aus einer CSV und Vermerk im Zugriffsprotokoll."""
    pfad = os.path.join(ordner, "korpus.csv")
    with io.open(pfad, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Title", "Year", "Abstract", "Document Type"])
        for j, a in ((1990, ""), (1991, "x"), (1991, "y"), (1993, ""), (1993, "z"), ("", "ohne Jahr")):
            w.writerow(["t", j, a, "article"])
    prot = os.path.join(ordner, "protokoll.jsonl")
    ein = pw.protokolliere(prot, pfad, "Test", "T-0", "erfunden", relativ_zu=ordner)
    jw = pw.zaehle_korpus(pfad)
    pruefe(jw["jahre"] == [1990, 1991, 1992, 1993] and jw["publikationen"] == [1, 2, 0, 2], "Zaehlen: Jahreswerte")
    pruefe(jw["mit_abstract"] == [0, 2, 0, 1] and jw["ohne_jahr"] == 1 and jw["datensaetze"] == 6, "Zaehlen: Abstracts und fehlendes Jahr")
    z = json.loads(io.open(prot, encoding="utf-8").read().strip())
    pruefe(z["datei"] == "korpus.csv" and len(z["sha256"]) == 64 and z["sha256"] == ein["sha256"] and z["lauf"] == "T-0", "Zugriffsprotokoll: Eintrag")
    pruefe(sorted(z) == sorted(["zeit_utc", "datei", "groesse", "sha256", "zweck", "skript", "phase", "lauf", "feld", "modus", "art", "teil"]),
           "Zugriffsprotokoll: Schluessel wie in der Pipeline")
    rc = pw.main(["zaehle", "--korpus", pfad, "--feld", "erfunden", "--aus", os.path.join(ordner, "jw.json")])
    pruefe(rc == 0 and os.path.exists(os.path.join(ordner, "jw.json")), "Kommandozeile zaehle")


def t7_quelltext():
    """Der Quelltext enthaelt keine Gedankenstriche."""
    for name in ("phasenwahl.py", "test_phasenwahl.py", os.path.join("pruefung", "test_phasenwahl.py"), os.path.join("pruefung", "simulation.py"),
                 os.path.join("pruefung", "eigenpruefung.py")):
        p = os.path.join(os.path.dirname(pw.__file__), name)
        if os.path.exists(p):
            s = io.open(p, encoding="utf-8").read()
            pruefe(s.count(chr(0x2014)) == 0 and s.count(chr(0x2013)) == 0, "Gedankenstriche in %s" % name)


def main():
    with tempfile.TemporaryDirectory() as ordner:
        for name, f in (("Suche", t1_suche), ("Reihe", t2_reihe), ("Zaehlmodell", t3_zaehlmodell), ("Test und Kern", t4_test_und_kern),
                        ("Auswertung", lambda: t5_auswertung(ordner)), ("Letztes Jahr", lambda: t5b_letztes_jahr(ordner)),
                        ("Korpus", lambda: t6_korpus(ordner)), ("Quelltext", t7_quelltext)):
            vorher = dict(ZAHL)
            f()
            print("%-14s %3d Pruefungen, %d Fehler" % (name, ZAHL["pruefungen"] - vorher["pruefungen"], ZAHL["fehler"] - vorher["fehler"]), flush=True)
    print("gesamt: %d Pruefungen, %d Fehler" % (ZAHL["pruefungen"], ZAHL["fehler"]))
    return 1 if ZAHL["fehler"] else 0


if __name__ == "__main__":
    sys.exit(main())
