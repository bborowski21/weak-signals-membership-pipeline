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


def t8_eichung(ordner):
    """Eichung der Intervalle der Wachstumsraten (ab 1.2) an einem erfundenen Ergebnis."""
    import hashlib
    rng = np.random.default_rng(7)
    # E1 Reihen aus dem Modell: Mittel und Varianz mu + s2 mu^2
    x = pw.ziehe_reihe(np.full(60000, 30.0), 0.05, rng)
    pruefe(abs(x.mean() - 30.0) < 0.2 and abs(x.var() - 75.0) < 3.0, "Eichung: negative Binomialverteilung mit Mittel 30 und Varianz 75 (%.2f, %.2f)" % (x.mean(), x.var()))
    x0 = pw.ziehe_reihe(np.full(60000, 30.0), 0.0, rng)
    pruefe(abs(x0.mean() - 30.0) < 0.15 and abs(x0.var() - 30.0) < 1.0, "Eichung: Poisson bei s2 = 0")
    pruefe((x >= 0).all() and (x == np.round(x)).all() and pw.ziehe_reihe([5.0, 7.0], None, rng).shape == (2,), "Eichung: ganze, nicht negative Werte")
    # E2 erfundenes Ergebnis mit einem Bruchpunkt
    n = 36
    jahre = list(range(1991, 1991 + n))
    y = erfinde(n, 3.0, [0.20, 0.06], [14], 0.03, np.random.default_rng(11))
    erg = pw.analyse(jahre, [int(v) for v in y], feld="eich", B=499, B_vor=199, B_res=399, B_stab=99, stabil=False)
    erg = json.loads(json.dumps(pw._json_tauglich(erg)))        # wie aus der Datei gelesen
    e = erg["ergebnis"]
    pruefe(e["k"] == 1 and abs(e["bruchjahre"][0] - 2005) <= 2, "Eichung: erfundenes Ergebnis mit einem Bruchpunkt (%s)" % e["bruchjahre"])
    ei = pw.eichung(erg, reihen=150, B=199)
    nv = ["95", "97.5", "99", "99.5"]
    pruefe(ei["niveaus_prozent"] == [95.0, 97.5, 99.0, 99.5] and ei["reihen"] == 150 and 135 <= ei["reihen_angepasst"] <= 150
           and ei["B"] == 199 and ei["modul_version"] == pw.VERSION and len(ei["abschnitte"]) == 2, "Eichung: Angaben vollstaendig")
    pruefe(all(0.0 <= z["ueberdeckung"][a] <= z["ueberdeckung"][b] <= 1.0 for z in ei["abschnitte"] for a, b in zip(nv, nv[1:])),
           "Eichung: Ueberdeckung waechst mit dem Niveau")
    pruefe(all(z["intervall_prozent"][b][0] <= z["intervall_prozent"][a][0] <= z["intervall_prozent"][a][1] <= z["intervall_prozent"][b][1]
               for z in ei["abschnitte"] for a, b in zip(nv, nv[1:])), "Eichung: Intervalle der echten Reihe ineinander")
    pruefe(all(max(abs(z["intervall_prozent"]["95"][i] - ab["wachstum_intervall_prozent"][i]) for i in (0, 1)) < 1e-9
               for z, ab in zip(ei["abschnitte"], e["abschnitte"])), "Eichung: Niveau 95 gibt das Intervall des Ergebnisses wieder")
    pruefe(all(z["intervall_prozent"]["95"][0] <= 100 * (np.exp(z["steigung"]) - 1) <= z["intervall_prozent"]["95"][1] for z in ei["abschnitte"]),
           "Eichung: Rate der echten Reihe im eigenen Intervall")
    pruefe(abs(ei["ueberdeckung_min_bei_95"] - min(z["ueberdeckung"]["95"] for z in ei["abschnitte"])) < 1e-12
           and abs(ei["ueberdeckung_max_bei_95"] - max(z["ueberdeckung"]["95"] for z in ei["abschnitte"])) < 1e-12
           and len(ei["ueberdeckung_bruchjahre_bei_95"]) == 1 and 0.5 < ei["ueberdeckung_bruchjahre_bei_95"][0] <= 1.0
           and 0.0 < ei["anteil_gleiche_bruchjahre"] <= 1.0, "Eichung: Zusammenfassung passt zu den Abschnitten")
    soll = [a for a in nv if all(z["ueberdeckung"][a] >= 0.95 for z in ei["abschnitte"])]
    pruefe(ei["niveau_geeicht_prozent"] == (float(soll[0]) if soll else None) and ei["art"] == ("geeicht" if soll else "naeherung"),
           "Eichung: kleinstes Niveau, das 95 Prozent fuer jede Rate erreicht (%s)" % ei["niveau_geeicht_prozent"])
    pruefe(abs(ei["standardfehler_bei_ziel"] - (0.95 * 0.05 / ei["reihen_angepasst"]) ** 0.5) < 1e-12, "Eichung: Standardfehler")
    ei2 = pw.eichung(erg, reihen=150, B=199)
    pruefe({k: v for k, v in ei.items() if k != "sekunden"} == {k: v for k, v in ei2.items() if k != "sekunden"}, "Eichung: gleicher Startwert, gleiches Ergebnis")
    ei3 = pw.eichung(erg, reihen=150, B=199, saat=5)
    pruefe([z["ueberdeckung"] for z in ei3["abschnitte"]] != [z["ueberdeckung"] for z in ei["abschnitte"]]
           and [z["intervall_prozent"] for z in ei3["abschnitte"]] == [z["intervall_prozent"] for z in ei["abschnitte"]],
           "Eichung: anderer Startwert, andere Reihen, dieselben Intervalle der echten Reihe")
    # Wahl des Niveaus: jede Rate muss das Ziel erreichen
    ue = {0.95: [0.96, 0.90, 0.93], 0.975: [0.97, 0.94, 0.95], 0.99: [0.99, 0.95, 0.96], 0.995: [0.995, 0.97, 0.98]}
    pruefe(pw.waehle_niveau(ue, 0.95) == 0.99 and pw.waehle_niveau(ue, 0.97) == 0.995 and pw.waehle_niveau(ue, 0.98) is None
           and pw.waehle_niveau({0.99: [0.96], 0.95: [0.95]}, 0.95) == 0.95 and pw.waehle_niveau({0.95: [0.949999]}, 0.95) is None,
           "Eichung: gewaehlt wird das kleinste Niveau, bei dem jede Rate das Ziel erreicht; genau das Ziel reicht")
    pruefe(all(z["intervall_prozent"]["99.5"][0] < z["intervall_prozent"]["95"][0] and z["intervall_prozent"]["95"][1] < z["intervall_prozent"]["99.5"][1]
               for z in ei["abschnitte"]), "Eichung: das Intervall zum Niveau 99,5 ist breiter als das zum Niveau 95")
    # jede Reihe bekommt eigene Ziehungen; die echte Reihe die des Ergebnisses
    echt_res, staende = pw.resampling, []

    def merke(*a, **k):
        staende.append(str(k["rng"].bit_generator.state["state"]))
        return echt_res(*a, **k)
    pw.resampling = merke
    try:
        pw.eichung(erg, reihen=120, B=49)
    finally:
        pw.resampling = echt_res
    pruefe(len(staende) >= 109 and len(set(staende)) == len(staende), "Eichung: jede Reihe hat eigene Ziehungen (%d Aufrufe, %d verschiedene Zustaende)" % (len(staende), len(set(staende))))
    # Reihen, die sich nicht anpassen lassen, zaehlen nicht mit; zu viele davon brechen ab
    echt_fit = pw.zaehl_anpassung

    def stoere(jede):
        zaehler = {"n": 0}

        def fit(*a, **k):
            zaehler["n"] += 1
            if zaehler["n"] > 1 and (zaehler["n"] - 2) % jede == 0:      # der erste Aufruf gilt der echten Reihe
                raise ValueError("erfundene Stoerung")
            return echt_fit(*a, **k)
        return fit
    pw.zaehl_anpassung = stoere(10)
    try:
        teil = pw.eichung(erg, reihen=120, B=99)
    finally:
        pw.zaehl_anpassung = echt_fit
    werte = [z["ueberdeckung"][a] * 108 for z in teil["abschnitte"] for a in nv]
    pruefe(teil["reihen"] == 120 and teil["reihen_angepasst"] == 108 and all(abs(w - round(w)) < 1e-9 for w in werte)
           and abs(teil["standardfehler_bei_ziel"] - (0.95 * 0.05 / 108) ** 0.5) < 1e-12 and any(abs(w * 0.9 - round(w * 0.9)) > 1e-6 for w in werte),
           "Eichung: Anteile ueber die angepassten Reihen (108 von 120)")
    pw.zaehl_anpassung = stoere(5)
    try:
        pw.eichung(erg, reihen=120, B=99)
        pruefe(False, "Eichung: zu wenige anpassbare Reihen werden abgelehnt")
    except ValueError as ex:
        pruefe("zu wenige Reihen" in str(ex), "Eichung: zu wenige anpassbare Reihen werden abgelehnt")
    finally:
        pw.zaehl_anpassung = echt_fit
    tief = pw.eichung(erg, reihen=120, B=99, ziel=0.01)
    hoch = pw.eichung(erg, reihen=120, B=99, niveaus=(0.95,), ziel=0.999999)
    pruefe(tief["niveau_geeicht_prozent"] == 95.0 and tief["art"] == "geeicht" and hoch["niveau_geeicht_prozent"] is None
           and hoch["art"] == "naeherung", "Eichung: Ziel entscheidet ueber geeicht oder Naeherung")
    for name, aend in (("Intervall verfaelscht", lambda d: d["ergebnis"]["abschnitte"][0]["wachstum_intervall_prozent"].__setitem__(0, d["ergebnis"]["abschnitte"][0]["wachstum_intervall_prozent"][0] + 0.01)),
                       ("Bruchjahr verfaelscht", lambda d: d["ergebnis"]["bruchjahre"].__setitem__(0, d["ergebnis"]["bruchjahre"][0] + 6)),
                       ("anderes Modell", lambda d: d["einstellungen"].__setitem__("modell", "log")),
                       ("anderer Startwert der Ziehungen", lambda d: d["einstellungen"].__setitem__("saat", 99))):
        d = json.loads(json.dumps(erg))
        aend(d)
        try:
            pw.eichung(d, reihen=120, B=99)
            pruefe(False, "Eichung: %s wird abgelehnt" % name)
        except ValueError:
            pruefe(True, "")
    for arg in ({"niveaus": (0.99,)}, {"niveaus": (0.95, 1.0)}, {"ziel": 1.0}, {"ziel": 0.0}):
        try:
            pw.eichung(erg, reihen=120, B=99, **arg)
            pruefe(False, "Eichung: unzulaessige Angabe %s wird abgelehnt" % arg)
        except ValueError:
            pruefe(True, "")
    # E3 Tabelle, Kopf, CSV und Bericht mit und ohne Eichung
    ohne = json.loads(json.dumps(erg))
    pruefe(pw.raten_art(ohne) == "naeherung" and pw.kopfzeile(ohne, "de")[2] == "Wachstum je Jahr (Intervall, N\u00e4herung)"
           and pw.kopfzeile(ohne, "en")[2] == "Growth per year (interval, approximate)" and len(pw.kopfzeile(ohne)) == 6,
           "Eichung: ohne Eichung heisst das Intervall Naeherung")
    pruefe("zu eng" in pw.fuss_raten(ohne, "de") and "Überdeckung" not in pw.fuss_raten(ohne, "de") and "too narrow" in pw.fuss_raten(ohne, "en"),
           "Eichung: Fusszeile ohne Eichung")
    mit = json.loads(json.dumps(erg))
    mit["eichung"] = json.loads(json.dumps(ei))
    mit["eichung"]["niveau_geeicht_prozent"], mit["eichung"]["art"] = 99.0, "geeicht"
    for ab, z in zip(mit["ergebnis"]["abschnitte"], ei["abschnitte"]):
        ab["wachstum_intervall_geeicht_prozent"] = list(z["intervall_prozent"]["99"])
    z0 = pw.phasen_zeilen(mit, "de")[0]["wachstum"]
    lo, hi = ei["abschnitte"][0]["intervall_prozent"]["99"]
    pruefe(pw.raten_art(mit) == "geeicht" and pw._zahl(lo, 1) in z0 and pw._zahl(hi, 1) in z0
           and pw.raten_intervall(mit, mit["ergebnis"]["abschnitte"][0]) == [lo, hi]
           and pw.raten_intervall(ohne, ohne["ergebnis"]["abschnitte"][0]) == ohne["ergebnis"]["abschnitte"][0]["wachstum_intervall_prozent"],
           "Eichung: Tabelle nennt das geeichte Intervall")
    pruefe(pw.kopfzeile(mit, "de")[2] == "Wachstum je Jahr (95-%-Intervall, geeicht)" and pw.kopfzeile(mit, "en")[2] == "Growth per year (95% interval, calibrated)"
           and "99,0 %" in pw.fuss_raten(mit, "de") and "geeicht an" in pw.fuss_raten(mit, "de"), "Eichung: Kopf und Fusszeile mit Eichung")
    schwach = json.loads(json.dumps(mit))
    schwach["eichung"]["niveau_geeicht_prozent"], schwach["eichung"]["art"] = None, "naeherung"
    pruefe(pw.raten_art(schwach) == "naeherung" and "gemessene Überdeckung" in pw.fuss_raten(schwach, "de")
           and pw.raten_intervall(schwach, schwach["ergebnis"]["abschnitte"][0]) == schwach["ergebnis"]["abschnitte"][0]["wachstum_intervall_prozent"],
           "Eichung: ohne erreichtes Ziel bleibt es bei der Naeherung, mit gemessener Ueberdeckung")
    for d, wort in ((mit, "geeicht"), (ohne, "N\u00e4herung")):
        pfad = os.path.join(ordner, "eich_%s.csv" % wort[:3])
        pw.schreibe_phasen_csv(d, pfad)
        zl = list(csv.reader(io.open(pfad, encoding="utf-8-sig"), delimiter=";"))
        pruefe(len(zl[0]) == 15 and zl[0][-1] == "intervall_der_rate" and all(z[-1] == wort for z in zl[1:]), "Eichung: CSV nennt die Art des Intervalls (%s)" % wort)
    text = pw.kurzbericht(mit)
    pruefe("## Intervalle der Wachstumsraten" in text and "Niveau 97,5 %" in text and "Geeicht: Mit dem Niveau 99,0 %" in text
           and ("Eichung mit phasenwahl.py %s an " % pw.VERSION) in text
           and "\u2014" not in text and "\u2013" not in text, "Eichung: Kurzbericht mit Eichung")
    text0 = pw.kurzbericht(ohne)
    pruefe("## Intervalle der Wachstumsraten" not in text0 and "Näherung aus Resampling" in text0, "Eichung: Kurzbericht ohne Eichung")
    pruefe("Kein geprüftes Niveau erreicht" in pw.kurzbericht(schwach), "Eichung: Kurzbericht, wenn kein Niveau reicht")
    # E4 letztes Jahr nahe an der Grenze
    nah, fern = json.loads(json.dumps(ohne)), json.loads(json.dumps(ohne))
    nah["letztes_jahr"]["p_tief"], fern["letztes_jahr"]["p_tief"] = 0.046, 0.5
    pruefe("nahe an der Grenze von 0,05" in pw.kurzbericht(nah) and "nahe an der Grenze" not in pw.kurzbericht(fern), "Eichung: Naehe des letzten Jahres zur Grenze genannt")
    # E5 Kommandozeile: das Ergebnis bleibt, die Ausgabe kommt in einen anderen Ordner
    a, b = os.path.join(ordner, "eich_a"), os.path.join(ordner, "eich_b")
    os.makedirs(a)
    pw._schreibe_json(erg, os.path.join(a, "phasenwahl_eich.json"))
    h = hashlib.sha256(io.open(os.path.join(a, "phasenwahl_eich.json"), "rb").read()).hexdigest()
    try:
        pw.main(["eiche", "--ergebnis", os.path.join(a, "phasenwahl_eich.json"), "--ordner", a, "--reihen", "120", "--ziehungen", "99", "--still"])
        pruefe(False, "Eichung: derselbe Ordner wird abgelehnt")
    except SystemExit:
        pruefe(True, "")
    rc = pw.main(["eiche", "--ergebnis", os.path.join(a, "phasenwahl_eich.json"), "--ordner", b, "--reihen", "120", "--ziehungen", "99",
                  "--still", "--ohne-abbildung"])
    neu = json.load(io.open(os.path.join(b, "phasenwahl_eich.json"), encoding="utf-8"))
    pruefe(rc == 0 and neu["eichung"]["ergebnis_sha256"] == h and neu["eichung"]["reihen"] == 120
           and hashlib.sha256(io.open(os.path.join(a, "phasenwahl_eich.json"), "rb").read()).hexdigest() == h
           and sorted(os.listdir(b)) == ["phasenwahl_eich.json", "phasenwahl_eich_bericht.md", "phasenwahl_eich_phasen.csv"]
           and sorted(os.listdir(a)) == ["phasenwahl_eich.json"], "Eichung: Kommandozeile schreibt in den neuen Ordner, das Ergebnis bleibt")
    alt_ohne = {k: v for k, v in erg.items()}
    neu_ohne = {k: v for k, v in neu.items() if k != "eichung"}
    for ab in neu_ohne["ergebnis"]["abschnitte"]:
        ab.pop("wachstum_intervall_geeicht_prozent", None)
    pruefe(neu_ohne == alt_ohne, "Eichung: alles Uebrige im Ergebnis bleibt gleich")
    try:
        bilder = pw.zeichne(mit, os.path.join(ordner, "eich_bild"), sprache="de") + pw.zeichne(ohne, os.path.join(ordner, "eich_bild_ohne"), sprache="en")
        pruefe(all(os.path.getsize(x) > 20000 for x in bilder if x.endswith(".png")), "Eichung: Abbildungen mit und ohne Eichung")
    except ImportError:
        print("Hinweis: matplotlib fehlt, Abbildung nicht geprueft")


def t9_von_hand():
    """Berichtete Groessen gegen Werte von Hand (Pruefbericht vom 21.12.2026, Nr. 36)."""
    # Steigungen: gerade Stuecke ohne Streuung
    t = np.arange(24, dtype=float)
    z = 2.0 + 0.20 * t - 0.15 * np.maximum(t - 9, 0) + 0.10 * np.maximum(t - 16, 0)
    a = pw.anpassung(t, z, np.eye(24), (9, 16))
    pruefe(np.allclose(a["steigungen"], [0.20, 0.05, 0.15]) and a["rss"] < 1e-18, "von Hand: drei Steigungen 0,20, 0,05 und 0,15")
    # Raten, Verdopplung, Intervall in Prozent und Grenzen der Abschnitte: grosse Zaehlwerte, fast ohne Streuung
    jahre = list(range(1991, 2027))
    i = np.arange(36, dtype=float)
    werte = [int(round(w)) for w in 2e5 * np.exp(0.20 * i - 0.15 * np.maximum(i - 14, 0))]
    erg = pw.analyse(jahre, werte, feld="hand", B=199, B_vor=99, B_res=199, B_stab=49, stabil=False)
    e, ab = erg["ergebnis"], erg["ergebnis"]["abschnitte"]
    pruefe(e["bruchjahre"] == [2005] and [(x["von"], x["bis"]) for x in ab] == [(1992, 2005), (2005, 2026)]
           and [(x["von"], x["bis"]) for x in erg["phasen"]] == [(1991, 2005), (2006, 2026)],
           "von Hand: Bruchjahr 2005; die Anpassung beginnt ein Jahr nach der ersten Publikation, die Phasen mit ihr")
    pruefe(np.allclose([x["wachstum_prozent"] for x in ab], [22.140, 5.127], atol=0.01)
           and np.allclose([x["verdopplung_jahre"] for x in ab], [3.4657, 13.863], rtol=0.002), "von Hand: Wachstum 22,1 und 5,1 Prozent, Verdopplung in 3,5 und 13,9 Jahren")
    pruefe(all(lo <= x["wachstum_prozent"] <= hi and hi - lo < 1.0 for x in ab for lo, hi in [x["wachstum_intervall_prozent"]]), "von Hand: Intervalle der Raten in Prozent")
    pruefe(pw.analyse(jahre, werte[::-1], feld="hand", B=99, B_vor=49, B_res=99, B_stab=49, stabil=False)["ergebnis"]["abschnitte"][0]["verdopplung_jahre"] is None,
           "von Hand: keine Verdopplung bei sinkenden Zahlen")
    # Kriterien
    rss, n = [100.0, 60.0, 55.0], 40
    aus, wahl = pw.kriterien(rss, n)
    soll = [[n * np.log(r / n) + s for s in (2 * q, 2 * q + 2 * q * (q + 1) / (n - q - 1), q * np.log(n), (3 * k + 3) * np.log(n))]
            for k, (r, q) in enumerate(zip(rss, (3, 5, 7)))]
    pruefe(np.allclose([[x["aic"], x["aicc"], x["bic"], x["bic3"]] for x in aus], soll) and wahl == {"aic": 1, "aicc": 1, "bic": 1, "bic3": 1},
           "von Hand: AIC, AICc, BIC und BIC3 mit ihren Strafen (%s)" % wahl)
    # Arbeitswert und Varianz des Zaehlmodells
    zz, vv, mu = pw._arbeitswerte(np.array([10.0]), np.log(np.array([8.0])), 0.01)
    pruefe(np.allclose([zz[0], vv[0], mu[0]], [np.log(8.0) + 0.25, 0.135, 8.0]), "von Hand: Arbeitswert ln 8 + 0,25 und Varianz 1/8 + 0,01")
    # Beginn der Reihe: das erste Jahr, ab dem die Haelfte der Publikationen einen Abstract hat
    _, _, r = pw.reihe_bilden(list(range(1985, 1995)), [100] * 10, beginn="auto", mit_abstract=[0, 5, 10, 30, 45, 49, 60, 90, 95, 98])
    pruefe(r["beginn"] == 1991, "von Hand: Beginn beim ersten Jahr mit 60 Prozent Abstracts (%s)" % r["beginn"])
    # Teststufe: Vorausschau auf zwei Bruchpunkte, kleinster p-Wert an denselben Ziehungen geeicht
    rng, hoeher, richtig = np.random.default_rng(21), 0, True
    t2 = np.arange(1990, 2026, dtype=float)
    for fall in range(20):
        na = pw.zaehl_anpassung(t2, erfinde(36, 4.0, [0.1], [], 0.05, rng), "moment", 0)
        st = pw.teststufe(t2, na["z"], na["v"], 0, B=99, rng=np.random.default_rng(fall), ziehung="vorzeichen", s2=na["s2"])
        kl = min(st["p_je_alternative"].values())
        richtig = richtig and st["alternativen"] == [1, 2] and st["p"] >= kl - 1e-12
        hoeher += st["p"] > kl + 1e-12
    pruefe(richtig and hoeher >= 10, "von Hand: zwei Alternativen je Stufe, geeichter p-Wert nie unter dem kleinsten (%d von 20 darueber)" % hoeher)
    # Schwelle: verworfen wird bis 0,05 einschliesslich
    echt = pw.teststufe
    try:
        for folge, k in (((0.07,), 0), ((0.05, 0.051), 1), ((0.001, 0.05, 0.5), 2)):
            rest = list(folge)
            pw.teststufe = lambda *x, **y: {"p": rest.pop(0), "alternativen": [1], "lagen": [(), (5,), (5, 20)]}
            gew = pw.zahl_waehlen(t2, erfinde(36, 4.0, [0.1], [], 0.05, np.random.default_rng(3)), "moment", B=9)
            pruefe(gew["k"] == k and not rest, "von Hand: p = %s ergibt %d Bruchpunkte" % (", ".join(map(str, folge)), k))
    finally:
        pw.teststufe = echt
    # Resampling: Intervall aus dem 5. und 195. von 199 Werten, Hebel, p-Wert der Autokorrelation
    t3, v = np.arange(40, dtype=float), np.full(40, 0.01)
    lin = 1.0 + 0.1 * t3
    zuf = lin + 0.1 * np.random.default_rng(8).normal(size=40)
    ziehe = lambda z_: pw.resampling(t3, z_, v, (), B=199, rng=np.random.default_rng(4), mit_ziehungen=True)
    rs = ziehe(zuf)
    st = np.sort(rs["steigung_ziehungen"][:, 0])
    pruefe(rs["steigung_intervalle"][0] == [st[4], st[194]], "von Hand: 95-Prozent-Intervall aus dem 5. und 195. von 199 Werten")
    hebel, mitte = pw.hebel, pw.anpassung(t3, zuf, pw.entkorrelierer(v), ())["steigungen"][0]
    try:
        pw.hebel = lambda Xw: np.zeros(len(Xw))
        ohne = ziehe(zuf)["steigung_ziehungen"][:, 0] - mitte
        pw.hebel = lambda Xw: np.full(len(Xw), 0.75)
        doppelt = ziehe(zuf)["steigung_ziehungen"][:, 0] - mitte
    finally:
        pw.hebel = hebel
    pruefe(np.allclose(doppelt, 2 * ohne) and not np.allclose(ohne, 0), "von Hand: Hebel 0,75 verdoppelt die Abweichungen im Resampling")
    pruefe(np.allclose(pw.hebel(np.column_stack([np.ones(5), np.arange(5.0) - 2])), [.6, .3, .2, .3, .6]), "von Hand: Hebelwerte einer Geraden durch fuenf Punkte")
    welle, zickzack = lin + 0.1 * np.sin(t3 / 3), lin + 0.1 * (-1.0) ** t3
    pw_, pz = ziehe(welle)["autokorrelation"], ziehe(zickzack)["autokorrelation"]
    pruefe(pw_["phi"] > 0.7 and pw_["p_positiv"] <= 0.01 and pz["phi"] < -0.8 and pz["p_positiv"] >= 0.99,
           "von Hand: Welle positiv, Zickzack negativ autokorreliert (p %.3f und %.3f)" % (pw_["p_positiv"], pz["p_positiv"]))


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
                        ("Korpus", lambda: t6_korpus(ordner)), ("Eichung", lambda: t8_eichung(ordner)), ("Von Hand", t9_von_hand),
                        ("Quelltext", t7_quelltext)):
            vorher = dict(ZAHL)
            f()
            print("%-14s %3d Pruefungen, %d Fehler" % (name, ZAHL["pruefungen"] - vorher["pruefungen"], ZAHL["fehler"] - vorher["fehler"]), flush=True)
    print("gesamt: %d Pruefungen, %d Fehler" % (ZAHL["pruefungen"], ZAHL["fehler"]))
    return 1 if ZAHL["fehler"] else 0


if __name__ == "__main__":
    sys.exit(main())
