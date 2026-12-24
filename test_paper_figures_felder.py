#!/usr/bin/env python3
"""Test zu paper_figures_felder.py (Abbildungen ueber Felder, Fenster und Clusterungen): synthetisch, liest keine Daten des Projekts.

  F1  schwarm: ohne Zufall, kein Punkt ueberdeckt einen anderen, die Versaetze bleiben in der Breite.
  F2  lade_uebergaenge: Anteile, Erwartung, Band und Zahl der Clusterungen mit p hoechstens 0,05 gleichen einer unabhaengigen
      Nachrechnung; ein Urteil gibt es nur fuer das Paar mit zwei grossen Fenstern.
  F3  FigT1: gezeichnete Zahlen wie nachgerechnet, Beschriftungen aus den Daten, Dateien geschrieben.
  F4  FigW1 und FigW2: Fenster aus der Phasentabelle, Raten und geeichte Intervalle aus den Ergebnissen der Phasenwahl,
      negatives Wachstum mit echtem Minuszeichen; ein Ergebnis ohne Eichung wird abgelehnt.
  F5  pruefe_layout: ein Text ueber dem Rand und zwei Texte uebereinander fallen auf; eine saubere Abbildung nicht.
  F6  Aufruf als eigener Prozess: werte.json und manifest.csv; ohne Eingaben bricht der Aufruf ab.
  F7  FigC1: Spannen und Anteile aus der Zusammenfassung der Clusterungen in Prozent, Fenster mit Jahren und Topics, Zahl der
      Faelle ausserhalb der Spanne; eine Spanne in falscher Reihenfolge und eine widerspruechliche Angabe werden abgelehnt.
  F8  FigM: Fenster aus zwei Feldern der Phasentabelle (Ordner, Jahre, Kurzname), Fig2, Fig3 und Fig6 in einem eigenen Ordner mit
      eigenem Manifest, gezeichnete Zahlen wie nachgerechnet; fehlende Eingaben und mehr als drei Fenster werden abgelehnt.

Aufruf (im Pipelineordner, braucht numpy, pandas, matplotlib, Pillow):  python3 -I -B test_paper_figures_felder.py
"""
import csv
import json
import statistics
import subprocess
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


def erfundene_tabelle(pfad: Path, rng) -> list:
    """Tabelle je Clusterung wie aus uebergaenge_clusterungen.py: drei Paare, je ein Hauptlauf und 20 Clusterungen."""
    spalten = ["field", "pair", "clustering", "n_topics_phase1", "n_topics_phase2", "n_pairs", "expected_pairs_random_similarity", "pairs_simulated_p2_5",
               "pairs_simulated_p97_5", "median_hybrid", "n_same", "expected_same", "same_p2_5", "same_p97_5", "p_same", "changed_share",
               "changed_share_expected", "n_ws_pairs", "ws_to_ws", "ws_to_emergent", "ws_to_trend", "ws_to_complement", "share_ws_stay", "share_ws_to_emergent"]
    zeilen = []
    for paar, (n1, n2) in (("1-2", (18, 40)), ("2-3", (40, 120)), ("3-4", (120, 260))):
        for cl in ["run"] + [str(s) for s in range(101, 121)]:
            n = int(0.7 * n1 + rng.integers(-3, 4))
            erw = 0.25 * n
            gleich = int(min(n, max(0, round(erw + rng.normal(4 if paar == "3-4" else 1, 2)))))
            ws = [int(x) for x in rng.integers(1, 9, size=4)]
            p = float(np.clip(0.5 - 0.12 * (gleich - erw), 0.0001, 1.0))
            zeilen.append(dict(zip(spalten, ["demo", paar, cl, n1 + (0 if cl == "run" else int(rng.integers(-3, 3))), n2, n, round(0.9 * n, 4), n - 6.0, n + 6.0, 0.5,
                                             gleich, round(erw, 4), max(0.0, round(erw - 5)), round(erw + 5), p, round(1 - gleich / n, 4), 0.75,
                                             sum(ws), ws[0], ws[1], ws[2], ws[3], round(ws[0] / sum(ws), 4), round(ws[1] / sum(ws), 4)])))
    with open(pfad, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=spalten)
        w.writeheader()
        w.writerows(zeilen)
    return zeilen


def erfundene_phasenwahl(ordner: Path, feld: str, bruch: list, raten: list, erstes_jahr: int = 1980, mit_eichung: bool = True) -> dict:
    jahre = list(range(erstes_jahr, 2027))
    grenzen = [1991] + bruch + [2026]
    wert, pubs = 20.0, []
    for j in jahre:
        if j < 1991:
            pubs.append(float(max(0, (j - erstes_jahr) // 3)))
            continue
        k = max(i for i in range(len(raten)) if j >= grenzen[i]) if j > 1991 else 0
        wert = wert * (1 + raten[min(k, len(raten) - 1)] / 100.0) if j > 1991 else wert
        pubs.append(round(wert))
    drin = [j for j in jahre if j >= 1991]
    abschnitte = []
    for i, r in enumerate(raten):
        ab = {"nr": i + 1, "von": grenzen[i], "bis": grenzen[i + 1], "wachstum_prozent": r, "wachstum_intervall_prozent": [r - 1.0, r + 1.0]}
        if mit_eichung:
            ab["wachstum_intervall_geeicht_prozent"] = [r - 1.5, r + 2.0]
        abschnitte.append(ab)
    d = {"feld": feld, "daten": {"jahre": jahre, "publikationen": pubs, "mit_abstract": pubs}, "reihe": {"beginn": 1991, "ende": 2026},
         "ergebnis": {"bruchjahre": bruch, "bruch_intervalle": [[b - 1, b + 1] for b in bruch], "abschnitte": abschnitte,
                      "anpassung": {"jahre": drin, "mittel": [pubs[jahre.index(j)] * 1.02 for j in drin]}},
         "eichung": {"niveau_geeicht_prozent": 99.0}}
    (ordner / feld).mkdir(parents=True, exist_ok=True)
    (ordner / feld / f"phasenwahl_{feld}.json").write_text(json.dumps(d), encoding="utf-8")
    return d


def erfundene_wiederkehr(pfad: Path, rng) -> list:
    """Zusammenfassung je Fenster wie aus wiederkehr_auswertung.py: Spannen als kleinster Wert, Median, groesster Wert."""
    def spanne(mitte, breite):
        lo, hi = round(mitte - breite, 4), round(mitte + breite, 4)
        return [lo, round(mitte + 0.2 * breite, 4), hi]
    aus = []
    for feld, nr, topics in (("demo", 1, 18), ("demo", 2, 40), ("demo", 3, 120), ("demo", 4, 260), ("zwei", 1, 90)):
        anteile = {}
        for i, name in enumerate(("Weak Signal", "Emergent", "Trend", "Complement")):
            sp = spanne(0.2 + 0.03 * i, 0.04 + 0.1 / topics ** 0.5)
            lauf = round(float(rng.uniform(sp[0], sp[2])), 4)
            anteile[name] = {"hauptlauf": lauf, "clusterungen": sp, "im_bereich": True}
        aus.append({"feld": feld, "phase": nr, "topics": topics, "clusterungen": 20, "wieder_entstanden": spanne(0.6 + 0.02 * nr, 0.07),
                    "davon_gleiche_konfiguration": spanne(0.8, 0.06), "anteile": anteile})
    aus[3]["anteile"]["Emergent"].update(hauptlauf=round(aus[3]["anteile"]["Emergent"]["clusterungen"][2] + 0.03, 4), im_bereich=False)
    pfad.write_text(json.dumps(aus), encoding="utf-8")
    return aus


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import paper_figures_felder as pf
    import rp_style as rp

    rng = np.random.default_rng(11)
    # ---- F1
    werte = np.array([5.0, 5.0, 5.0, 5.1, 9.0, 5.05, 20.0, 5.0])
    v1, v2 = pf.schwarm(werte, nah=0.5, schritt=0.04, breite=0.3), pf.schwarm(werte, nah=0.5, schritt=0.04, breite=0.3)
    nahe = [(i, j) for i in range(len(werte)) for j in range(i + 1, len(werte)) if abs(werte[i] - werte[j]) < 0.5]
    ok(np.array_equal(v1, v2) and np.abs(v1).max() <= 0.3 + 1e-12, "F1 schwarm: zweimal dasselbe Ergebnis, Versaetze in der Breite")
    ok(len(nahe) == 15 and all(abs(v1[i] - v1[j]) >= 0.04 * 0.999 for i, j in nahe), "F1 schwarm: Punkte mit nahen Werten liegen nebeneinander, nicht uebereinander")
    ok(v1[4] == 0.0 and v1[6] == 0.0 and sorted(np.round(v1[[0, 1, 2, 3, 5, 7]], 6)) == sorted([0.0, 0.04, -0.04, 0.08, -0.08, 0.12]),
       "F1 schwarm: einzelne Punkte bleiben in der Mitte, sechs nahe Punkte ruecken abwechselnd nach rechts und links")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        zeilen = erfundene_tabelle(tmp / "uebergaenge.csv", rng)
        tabelle = tmp / "phasen.json"
        tabelle.write_text(json.dumps({"felder": {
            "demo": {"kurz": "QC", "wurzel": "lauf_demo", "variante": "prior",
                     "phasen": [{"nr": 1, "jahre": [1991, 2002], "publikationen": 100, "ausgabe": "output_phase1"},
                                {"nr": 2, "jahre": [2003, 2007], "publikationen": 200, "ausgabe": "output_phase2"},
                                {"nr": 3, "jahre": [2008, 2017], "publikationen": 300, "ausgabe": "output_phase3"},
                                {"nr": 4, "jahre": [2018, 2026], "publikationen": 400, "ausgabe": "output_phase4"}]},
            "zwei": {"wurzel": "lauf_zwei", "variante": "prior", "phasen": [{"nr": 1, "jahre": [2001, 2026], "publikationen": 500, "ausgabe": "output_phase1"}]}}}),
            encoding="utf-8")
        # ---- F2
        ueb = pf.lade_uebergaenge(tmp / "uebergaenge.csv")
        gut = True
        for paar in ("1-2", "2-3", "3-4"):
            cl = [z for z in zeilen if z["pair"] == paar and z["clustering"] != "run"]
            lauf = next(z for z in zeilen if z["pair"] == paar and z["clustering"] == "run")
            anteil = [100.0 * z["n_same"] / z["n_pairs"] for z in cl]
            gut &= np.allclose(ueb[paar]["gleich"], anteil) and abs(ueb[paar]["gleich_lauf"] - 100.0 * lauf["n_same"] / lauf["n_pairs"]) < 1e-9
            gut &= abs(ueb[paar]["erwartet"] - statistics.median(100.0 * z["expected_same"] / z["n_pairs"] for z in cl)) < 1e-9
            gut &= abs(ueb[paar]["band"][0] - statistics.median(100.0 * z["same_p2_5"] / z["n_pairs"] for z in cl)) < 1e-9
            gut &= abs(ueb[paar]["band"][1] - statistics.median(100.0 * z["same_p97_5"] / z["n_pairs"] for z in cl)) < 1e-9
            gut &= ueb[paar]["p_hoechstens_005"] == sum(z["p_same"] <= 0.05 for z in cl) and ueb[paar]["n_clusterungen"] == 20
            gut &= np.allclose(ueb[paar]["ws"]["ws_to_emergent"], [100.0 * z["ws_to_emergent"] / z["n_ws_pairs"] for z in cl])
        ok(gut, "F2 Anteile, Erwartung, Band und Zahl der Clusterungen mit p hoechstens 0,05 wie nachgerechnet (drei Paare)")
        ok([ueb[p]["urteil"] for p in ("1-2", "2-3", "3-4")] == [False, False, True], "F2 Urteil nur fuer das Paar mit zwei Fenstern ab 50 Topics")

        # ---- F3: Abbildung zeichnen, Texte vor dem Schliessen einsammeln
        texte, echt = {}, rp.save

        def fang(fig, name, *a, **k):
            texte[name] = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
            return echt(fig, name, *a, **k)
        rp.save = fang
        try:
            w = pf.figT1_transitions(ueb, tmp / "abb", tabelle)
            t1 = texte["FigT1_transitions_across_clusterings"]
            ok(all(abs(w["A"][p]["median"] - statistics.median(ueb[p]["gleich"])) < 1e-9 and w["A"][p]["p_hoechstens_005"] == ueb[p]["p_hoechstens_005"] for p in ueb)
               and w["B"]["paar"] == "3-4" and abs(w["B"]["ws_to_trend"]["median"] - float(np.median(ueb["3-4"]["ws"]["ws_to_trend"]))) < 1e-9,
               "F3 FigT1 gibt die gezeichneten Zahlen zurueck (Median je Paar, Verbleib fuer das Paar mit Urteil)")
            ok(all(f"$p$ \u2264 0.05 in\n{ueb[p]['p_hoechstens_005']} of 20" in t1 for p in ueb) and "1991 to 2002 \u2192\n2003 to 2007\n18 and 40 topics" in t1
               and "Configuration of the partner topic in 2018 to 2026" in t1 and f"{np.median(ueb['3-4']['ws']['ws_to_ws']):.0f}%" in t1
               and all(x in t1 for x in ("Weak Signal", "Emergent", "Trend", "Complement")),
               "F3 FigT1: Beschriftungen aus den Daten (Zahl der Clusterungen, Fenster mit Jahren und Topics, Median, Konfigurationen)")
            ok(all((tmp / "abb" / f"FigT1_transitions_across_clusterings{e}").is_file() for e in (".pdf", ".png", ".tif", "_greyscale.png")),
               "F3 FigT1: PDF, PNG, TIFF und Graustufenprobe geschrieben")
            klein = {p: dict(u, urteil=False) for p, u in ueb.items()}
            wk_ = pf.figT1_transitions(klein, tmp / "abb_klein", tabelle)
            ok(wk_["B"] is None and set(wk_["A"]) == set(ueb) and "Median of the clusterings (B)" not in texte["FigT1_transitions_across_clusterings"]
               and "Random pairing: expectation and 95% range" in texte["FigT1_transitions_across_clusterings"]
               and (tmp / "abb_klein" / "FigT1_transitions_across_clusterings.pdf").is_file(),
               "F3 FigT1 ohne ein Paar mit zwei grossen Fenstern: nur (A), mittlere Breite")
            # ---- F4
            da = erfundene_phasenwahl(tmp / "pw", "demo", [2002, 2007, 2017], [40.0, 15.0, 6.0, 13.0])
            db = erfundene_phasenwahl(tmp / "pw", "zwei", [2000], [-5.3, 15.0], erstes_jahr=1975)
            pw = pf.lade_phasenwahl(tmp / "pw", ["demo", "zwei"])
            w1 = pf.figW1_corpora_windows(pw, pf.lade_fenster(["demo", "zwei"], tabelle), tmp / "abb")
            w2 = pf.figW2_phase_selection(pw, tmp / "abb")
            a1, a2 = texte["FigW1_corpora_and_windows"], texte["FigW2_phase_selection"]
            ok(w1["demo"]["fenster"] == [(1991, 2002), (2003, 2007), (2008, 2017), (2018, 2026)] and w1["zwei"]["fenster"] == [(2001, 2026)]
               and w1["demo"]["jahre"][0] == 1991 and w1["demo"]["publikationen"] == [x for j, x in zip(da["daten"]["jahre"], da["daten"]["publikationen"]) if j >= 1991],
               "F4 FigW1: Fenster aus der Phasentabelle, Jahreswerte ab dem Beginn der Anpassung")
            ok("2003 to 2007\n+15% p.a." in a1 and "1991 to 2002\n+40% p.a." in a1 and "2001 to 2026\n+15% p.a." in a1 and "1991 to 2000\ndescribed only" in a1,
               "F4 FigW1: jedes Fenster mit Jahren und Wachstum; die Jahre vor dem ersten Fenster als nur beschrieben")
            ok(w2["zwei"]["raten"] == [-5.3, 15.0] and w2["zwei"]["intervalle"] == [(-6.8, -3.3), (13.5, 17.0)] and w2["demo"]["bruch_intervalle"] == [(2001, 2003), (2006, 2008), (2016, 2018)]
               and w2["zwei"]["jahre_vor_beginn"] == sum(1 for j, x in zip(db["daten"]["jahre"], db["daten"]["publikationen"]) if j < 1991 and x > 0),
               "F4 FigW2: Raten, geeichte Intervalle, Intervalle der Bruchjahre und die Jahre vor der Anpassung aus den Ergebnissen")
            ok("\u22125.3%" in a2 and "-5.3%" not in a2 and "+15.0%" in a2 and all(str(j) in a2 for j in (2002, 2007, 2017, 2000)) and a2.count("fitted from 1991") == 2,
               "F4 FigW2: negatives Wachstum mit echtem Minuszeichen, Bruchjahre und Beginn der Anpassung beschriftet")
            erfundene_phasenwahl(tmp / "pw_alt", "demo", [2002], [40.0, 10.0], mit_eichung=False)
            try:
                pf.lade_phasenwahl(tmp / "pw_alt", ["demo"])
                ok(False, "F4 ein Ergebnis ohne Eichung wird abgelehnt")
            except AssertionError as e:
                ok("ohne Eichung" in str(e), "F4 ein Ergebnis ohne Eichung wird abgelehnt")
            # ---- F7
            roh = erfundene_wiederkehr(tmp / "wiederkehr.json", rng)
            wk = pf.lade_wiederkehr(tmp / "wiederkehr.json", tabelle)
            wc = pf.figC1_stability(wk, tmp / "abb")
            c1 = texte["FigC1_stability_across_clusterings"]
            gut = wc["clusterungen"] == 20 and wc["ausserhalb"] == 1 and [k for k in wc if "-" in k] == ["demo-1", "demo-2", "demo-3", "demo-4", "zwei-1"]
            for e in roh:
                w = wc[f"{e['feld']}-{e['phase']}"]
                gut &= np.allclose(w["wieder"], [100 * x for x in e["wieder_entstanden"]]) and np.allclose(w["gleich"], [100 * x for x in e["davon_gleiche_konfiguration"]])
                gut &= w["topics"] == e["topics"] and all(abs(w["anteile"][n]["lauf"] - 100 * a["hauptlauf"]) < 1e-9 and np.allclose(w["anteile"][n]["spanne"], [100 * x for x in a["clusterungen"]])
                                                          and w["anteile"][n]["im_bereich"] == a["im_bereich"] for n, a in e["anteile"].items())
            ok(gut, "F7 FigC1 gibt Spannen und Anteile in Prozent zurueck, dazu die Zahl der Clusterungen und der Faelle ausserhalb der Spanne")
            ok("demo, 1991 to 2002\n18 topics" in c1 and "zwei, 2001 to 2026\n90 topics" in c1 and all(x in c1 for x in ("Weak Signal", "Emergent", "Trend", "Complement"))
               and f"{100 * roh[1]['wieder_entstanden'][1]:.0f}" in c1 and "Marks: median. Bars: range\nof the 20 clusterings." in c1
               and all((tmp / "abb" / f"FigC1_stability_across_clusterings{e}").is_file() for e in (".pdf", ".png", ".tif", "_greyscale.png")),
               "F7 FigC1: Fenster mit Jahren und Topics, Konfigurationen, Median und Lesart beschriftet; Dateien geschrieben")
            falsch = json.loads(json.dumps(roh))
            falsch[0]["wieder_entstanden"] = falsch[0]["wieder_entstanden"][::-1]
            (tmp / "w_falsch.json").write_text(json.dumps(falsch), encoding="utf-8")
            try:
                pf.lade_wiederkehr(tmp / "w_falsch.json", tabelle)
                ok(False, "F7 eine Spanne in falscher Reihenfolge wird abgelehnt")
            except AssertionError as e:
                ok("kleinster Wert, Median, groesster Wert" in str(e), "F7 eine Spanne in falscher Reihenfolge wird abgelehnt")
            falsch = json.loads(json.dumps(roh))
            falsch[3]["anteile"]["Emergent"]["im_bereich"] = True
            (tmp / "w_falsch.json").write_text(json.dumps(falsch), encoding="utf-8")
            try:
                pf.lade_wiederkehr(tmp / "w_falsch.json", tabelle)
                ok(False, "F7 eine Angabe im_bereich gegen die Werte wird abgelehnt")
            except AssertionError as e:
                ok("im_bereich passt nicht" in str(e), "F7 eine Angabe im_bereich gegen die Werte wird abgelehnt")
            # ---- F8
            from test_paper_figures_rp_fenster import erfundenes_fenster
            roh_m = {("demo", 3): erfundenes_fenster(tmp / "daten" / "lauf_demo" / "prior" / "output_phase3", 50, 3, rng),
                     ("demo", 4): erfundenes_fenster(tmp / "daten" / "lauf_demo" / "prior" / "output_phase4", 70, 4, rng),
                     ("zwei", 1): erfundenes_fenster(tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1", 40, 3, rng, fehlt=("EO5",))}
            gruppe = pf.lade_gruppe("demo:3, demo:4,zwei:1", tabelle, tmp / "daten")
            ok([(g["feld"], g["nr"], g["kurz"], g["jahre"]) for g in gruppe] == [("demo", 3, "QC", (2008, 2017)), ("demo", 4, "QC", (2018, 2026)), ("zwei", 1, "zwei", (2001, 2026))]
               and gruppe[2]["ordner"] == tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1" and pf.gruppenname(gruppe) == "gruppe_qc3_qc4_zwei1",
               "F8 lade_gruppe: Ordner, Jahre und Kurzname je Fenster aus der Phasentabelle (ohne Kurznamen der Name des Felds)")
            vorher_manifest = list(rp._MANIFEST)
            wm = pf.figM_manuskript_ueber_felder(gruppe, tmp / "abb")
            ziel = tmp / "abb" / "gruppe_qc3_qc4_zwei1"
            gut = wm["gruppe"] == ["demo:3", "demo:4", "zwei:1"] and wm["ordner"] == ziel.name
            for (feld, nr), r in roh_m.items():
                w, mem = wm["fenster"][f"{feld}-{nr}"], pd.read_csv(tmp / "daten" / f"lauf_{feld}" / "prior" / f"output_phase{nr}" / "signal_memberships.csv")
                art = mem[["m_ws", "m_trend", "m_ec", "m_latent"]].idxmax(axis=1)
                gut &= w["topics"] == len(mem) and abs(w["median_margin"] - float(mem["margin"].median())) < 1e-12 and w["unter_005"] == int((mem["margin"] < 0.05).sum())
                gut &= w["unter_010"] == int((mem["margin"] < 0.10).sum()) and sum(w["konfigurationen"].values()) == len(mem) and w["konfigurationen"]["Weak Signal"] == int((art == "m_ws").sum())
                gut &= w["faktoren"] == r["pat"].shape[1] and sorted(w["ladungen"]) == sorted(r["zeilen"])
            ok(gut and wm["fenster"]["demo-3"]["name"] == "QC, 2008 to 2017" and wm["fenster"]["zwei-1"]["name"] == "zwei, 2001 to 2026",
               "F8 FigM gibt je Fenster Topics, Margin, Konfigurationen, Faktoren und Ladungen zurueck, wie aus den Dateien nachgerechnet")
            m_text = (ziel / "manifest.csv").read_text(encoding="utf-8")
            ok(all((ziel / f"{n}{e}").is_file() for n in ("Fig2_margin_distribution", "Fig3_class_profiles", "Fig6_efa_pattern_loadings") for e in (".pdf", ".png", ".tif", "_greyscale.png"))
               and m_text.count("\n") == 4 and m_text.count("Fenster: QC, 2008 to 2017, QC, 2018 to 2026, zwei, 2001 to 2026") == 3 and "FigT1" not in m_text
               and rp._MANIFEST == vorher_manifest,
               "F8 FigM: drei Abbildungen im Ordner der Gruppe, eigenes Manifest mit den Fenstern, das Manifest der uebrigen Abbildungen bleibt")
            ok("n/a" in texte["Fig6_efa_pattern_loadings"] and "zwei, 2001 to 2026\nthree factors" in texte["Fig6_efa_pattern_loadings"]
               and "QC, 2008 to 2017" in texte["Fig2_margin_distribution"], "F8 FigM: Namen der Fenster nach Feld und Jahren, fehlender Indikator mit Vermerk")
            (tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1" / "dimension_scores.csv").rename(tmp / "daten" / "weg.csv")
            try:
                pf.figM_manuskript_ueber_felder(gruppe, tmp / "abb_x")
                ok(False, "F8 eine fehlende Eingabe wird gemeldet")
            except FileNotFoundError as e:
                ok("dimension_scores.csv fehlt" in str(e) and "zwei, 2001 to 2026" in str(e), "F8 eine fehlende Eingabe wird gemeldet")
            (tmp / "daten" / "weg.csv").rename(tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1" / "dimension_scores.csv")
            # ein Fenster ohne Faktoren: Fig6 entfaellt, das steht in der Rueckgabe, eine fruehere Fassung bleibt nicht liegen
            erfundenes_fenster(tmp / "daten" / "lauf_demo" / "prior" / "output_phase1", 18, 3, rng, faktoren=False)
            eins = pf.lade_gruppe("demo:1", tabelle, tmp / "daten")
            (tmp / "abb_o" / "gruppe_qc1").mkdir(parents=True)
            (tmp / "abb_o" / "gruppe_qc1" / "Fig6_efa_pattern_loadings.pdf").write_text("alt", encoding="utf-8")
            wo = pf.figM_manuskript_ueber_felder(eins, tmp / "abb_o")
            ok(wo["abbildungen"] == ["Fig2", "Fig3"] and wo["entfallen"] == ["Fig6"] and wo["fenster"]["demo-1"]["faktoren"] is None
               and wo["fenster"]["demo-1"]["ladungen"] is None and wo["fenster"]["demo-1"]["topics"] == 18
               and not (tmp / "abb_o" / "gruppe_qc1" / "Fig6_efa_pattern_loadings.pdf").exists()
               and (tmp / "abb_o" / "gruppe_qc1" / "Fig3_class_profiles.pdf").is_file()
               and wm["abbildungen"] == ["Fig2", "Fig3", "Fig6"] and wm["entfallen"] == [],
               "F8 FigM ohne Faktoren: Fig6 steht unter entfallen statt unter abbildungen, eine fruehere Fassung im Ordner ist weg")
            for falsch, grund in (("demo:1,demo:2,demo:3,demo:4", "ein bis drei Fenster"), ("demo:9", "keine Phase 9"), ("fehlt:1", "erwartet <Feld")):
                try:
                    pf.lade_gruppe(falsch, tabelle, tmp / "daten")
                    ok(False, f"F8 Gruppe {falsch} wird abgelehnt")
                except AssertionError as e:
                    ok(grund in str(e), f"F8 Gruppe {falsch} wird abgelehnt")
        finally:
            rp.save = echt

        # ---- F5
        fig, ax = rp.figure("single", height_mm=50)
        ax.set_ylabel("Wert")
        try:
            pf.pruefe_layout(fig, "sauber")
            ok(True, "F5 eine saubere Abbildung besteht die Pruefung")
        except AssertionError as e:
            ok(False, f"F5 eine saubere Abbildung besteht die Pruefung ({e})")
        ax.text(1.2, 0.5, "ragt ueber den rechten Rand hinaus", transform=ax.transAxes)
        try:
            pf.pruefe_layout(fig, "rand")
            ok(False, "F5 ein Text ueber dem Rand faellt auf")
        except AssertionError as e:
            ok("ragt ueber den Rand" in str(e), "F5 ein Text ueber dem Rand faellt auf")
        plt.close(fig)
        fig, ax = rp.figure("single", height_mm=50)
        ax.text(0.5, 0.5, "erster Text", transform=ax.transAxes)
        ax.text(0.52, 0.5, "zweiter Text", transform=ax.transAxes)
        try:
            pf.pruefe_layout(fig, "doppelt")
            ok(False, "F5 zwei Texte uebereinander fallen auf")
        except AssertionError as e:
            ok("ueberdecken einander" in str(e), "F5 zwei Texte uebereinander fallen auf")
        plt.close(fig)

        # ---- F6
        # mit -I wie im Startskript: der Aufruf darf nicht davon abhaengen, dass der Ordner des Skripts im Suchpfad steht
        aufruf = [sys.executable, "-I", "-B", str(HIER / "paper_figures_felder.py"), "--uebergaenge", str(tmp / "uebergaenge.csv"), "--phasenwahl", str(tmp / "pw"),
                  "--wiederkehr", str(tmp / "wiederkehr.json"), "--gruppe", "demo:3,demo:4,zwei:1", "--daten", str(tmp / "daten"),
                  "--felder", "demo,zwei", "--phasentabelle", str(tabelle), "--out", str(tmp / "abb2")]
        r = subprocess.run(aufruf, capture_output=True, text=True, cwd=str(tmp))
        werte_datei = tmp / "abb2" / "werte.json"
        ok(r.returncode == 0 and werte_datei.is_file() and sorted(json.loads(werte_datei.read_text())) == ["FigC1", "FigM", "FigT1", "FigW1", "FigW2"]
           and (tmp / "abb2" / "manifest.csv").read_text().count("\n") == 5 and (tmp / "abb2" / "gruppe_qc3_qc4_zwei1" / "Fig3_class_profiles.pdf").is_file(),
           "F6 Aufruf als eigener Prozess: vier Abbildungen und die Gruppe ueber Felder, werte.json und manifest.csv" + ("" if r.returncode == 0 else " | " + r.stderr[-300:]))
        r2 = subprocess.run([sys.executable, "-B", str(HIER / "paper_figures_felder.py"), "--only", "FigT1", "--out", str(tmp / "abb3")], capture_output=True, text=True, cwd=str(HIER))
        ok(r2.returncode != 0 and "braucht --uebergaenge" in r2.stderr, "F6 ohne die Tabelle der Uebergaenge bricht der Aufruf ab")
        r3 = subprocess.run(aufruf[:-1] + [str(tmp / "abb4"), "--only", "FigW1"], capture_output=True, text=True, cwd=str(HIER))
        r4 = subprocess.run(aufruf[:-1] + [str(tmp / "abb5"), "--only", "FigC1", "--wiederkehr", ""], capture_output=True, text=True, cwd=str(HIER))
        ok(r4.returncode != 0 and "braucht --wiederkehr" in r4.stderr, "F6 ohne die Zusammenfassung der Clusterungen bricht der Aufruf ab")
        r5 = subprocess.run(aufruf[:-1] + [str(tmp / "abb6"), "--only", "FigM", "--gruppe", ""], capture_output=True, text=True, cwd=str(HIER))
        ok(r5.returncode != 0 and "braucht --gruppe" in r5.stderr, "F6 ohne Gruppe bricht der Aufruf fuer FigM ab")
        ok(r3.returncode == 0 and sorted(json.loads((tmp / "abb4" / "werte.json").read_text())) == ["FigW1"] and not (tmp / "abb4" / "FigT1_transitions_across_clusterings.pdf").exists(),
           "F6 --only zeichnet nur die gewaehlte Abbildung")
        # eine Abbildung scheitert (Zusammenfassung der Clusterungen unlesbar): die uebrigen werden gezeichnet, der Aufruf endet mit 1
        (tmp / "kaputt.json").write_text("{", encoding="utf-8")
        r6 = subprocess.run(aufruf[:-1] + [str(tmp / "abb7"), "--wiederkehr", str(tmp / "kaputt.json")], capture_output=True, text=True, cwd=str(tmp))
        w6 = json.loads((tmp / "abb7" / "werte.json").read_text()) if (tmp / "abb7" / "werte.json").is_file() else {}
        ok(r6.returncode == 1 and sorted(w6) == ["FigM", "FigT1", "FigW1", "FigW2"] and "GESCHEITERT FigC1: JSONDecodeError" in r6.stdout
           and r6.stdout.rstrip().endswith("NICHT GEZEICHNET: FigC1") and (tmp / "abb7" / "FigW2_phase_selection.pdf").is_file()
           and not (tmp / "abb7" / "FigC1_stability_across_clusterings.pdf").exists() and "FigC1" not in (tmp / "abb7" / "manifest.csv").read_text(),
           "F6 eine gescheiterte Abbildung haelt die uebrigen nicht auf, steht in der Meldung und der Aufruf endet mit 1" + ("" if r6.returncode == 1 else " | " + r6.stderr[-300:]))

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
