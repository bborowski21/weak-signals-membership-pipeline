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
  F9  FigA8: belastbare Weak Signals aus der Tabelle je Topic, mit dem Ordner der Grenzverschiebung nur die, die in beiden
      Richtungen wieder entstehen und ihre Konfiguration behalten; gezeichnete Werte wie in den Ergebnisdateien; ein Topic, das
      im Hauptlauf kein Weak Signal ist, und fehlende Spalten werden abgelehnt.
  F10 FigG1: verschobene Grenzen je Fenster aus den Tabellen je Feld, Anteile in Prozent, Spannen der Clusterungen, Zaehlung der
      Werte unter der Spanne; eine fehlende Richtung und eine Spanne in falscher Reihenfolge werden abgelehnt.
  F11 FigB1: Baender der Zugehoerigkeiten fuer die belastbaren Topics aller Konfigurationen aus monte_carlo_baender.csv, je Fenster
      nach Konfiguration und Margin geordnet, gezeichnete Werte wie in den Dateien; eine Konfiguration, die dem Hauptlauf
      widerspricht, und fehlende Spalten werden abgelehnt.
  F12 FigN1 und FigN2: Strukturmasse und Anteile der Konfigurationen je Fenster gegen zwei Nullmodelle aus den Tabellen im
      Ergebnisordner des Felds; Lage zur Spanne, Zaehlung der Anteile ausserhalb; fehlendes Nullmodell, falsche Spanne und
      fehlende Spalten werden abgelehnt.
  F8  FigM: Fenster aus zwei Feldern der Phasentabelle (Ordner, Jahre, Kurzname), Fig2, Fig3 und Fig6 in einem eigenen Ordner mit
      eigenem Manifest, gezeichnete Zahlen wie nachgerechnet; fehlende Eingaben und mehr als drei Fenster werden abgelehnt.
  F13 Farbbalken von FigA8 ohne Spitzen, die Enden der Skala als "kleiner oder gleich -2" und "groesser oder gleich 2"; in keinem
      PDF der gezeichneten Abbildungen steht ein Rasterbild.
  F14 Farben der Felder: In jeder Abbildung mit Reihen ohne Konfiguration traegt jedes Feld seine Farbe und keine Achse die Farbe
      eines Felds, das sie nicht zeigt; der Hauptlauf und die verschobenen Grenzen bleiben schwarz; ein Feld ohne eigene Farbe wird
      grau gezeichnet.
  F16 FigA8: Die Spalten folgen der Reihenfolge der Dimensionen in den Tabellen des Papers (PE, DI, DS, EO, IP), und jeder Wert steht
      unter seinem Kuerzel.
  F17 Fig2N (Margin und Rauschen in einem Bild): je Fenster Verteilung der Margin und Kippwahrscheinlichkeit, Mittel je Zone wie aus den
      Dateien nachgerechnet, beide Zeilen mit derselben x-Achse, an der unteren Achse die Formel der Margin wie im Paper (3.4); ein
      einzelnes Fenster und eine Zone ohne Topic; passt die Tabelle des Rauschens nicht zu den Zugehoerigkeiten, wird nicht gezeichnet.
  F18 FigT1 mit der Erwartung bei zufaelliger Paarung in (B): Erwartung und Spanne je Konfiguration gleichen einer unabhaengigen
      Nachrechnung mit Binomialkoeffizienten, beide Teile haben dieselbe Skala; Matrizen, die der Tabelle widersprechen, werden abgelehnt.
  F19 FigA8 mit Namen: jeder Name steht in der Zeile seines Topics, lange Namen bekommen ein breiteres Blatt; fehlende, doppelte und
      unzulaessige Namen werden abgelehnt.
  F15 Worte: In keiner gezeichneten Abbildung steht ein Ausdruck, den das Paper nicht verwendet (UMAP, re-emerge, Weak Signals als
      Name der Konfiguration, flip, corpus, main run, das Zeichen fuer die Margin); Prozentzeichen ohne Abstand.

Aufruf (im Pipelineordner, braucht numpy, pandas, matplotlib, Pillow):  python3 -I -B test_paper_figures_felder.py
"""
import csv
import contextlib
import io
import json
import re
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
# Ausdruecke, die das Paper nicht verwendet: je Abbildung wuerden sie einen Begriff einfuehren, den der Leser nirgends erklaert findet
FREMD = re.compile(r"UMAP|(?<![a-z])re-emerg|Weak Signals|flip|corpus|T0 |Baseline margin|\b(?:main|control) run\b|\bComplement\b|\$\\Delta(?! m)|\d %", re.I)
alle_texte = {}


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


def erfundene_matrizen(pfad: Path, zeilen: list, rng) -> dict:
    """uebergaenge_clusterungen_<feld>.json zur erfundenen Tabelle: je Clusterung eine Matrix, deren Zeile der Weak Signals, Summe und Spur
    zur Tabelle passen."""
    K = ("WS", "Emergent", "Trend", "Complement")
    paare = {}
    for z in zeilen:
        reihe = [z["ws_to_ws"], z["ws_to_emergent"], z["ws_to_trend"], z["ws_to_complement"]]
        rest_diag, rest = z["n_same"] - reihe[0], z["n_pairs"] - z["n_ws_pairs"]
        m = np.zeros((4, 4), int)
        m[0] = reihe
        diag = rng.multinomial(max(0, min(rest_diag, rest)), [1 / 3] * 3)
        for i in range(3):
            m[i + 1, i + 1] = diag[i]
        neben = [(i, j) for i in range(1, 4) for j in range(4) if i != j]
        for (i, j), n in zip(neben, rng.multinomial(max(0, rest - int(diag.sum())), [1 / 9] * 9)):
            m[i, j] = n
        paare.setdefault(z["pair"], {"run": None, "clusterings": []})
        eintrag = {"matrix": {a: {b: int(m[i, j]) for j, b in enumerate(K)} for i, a in enumerate(K)}}
        if z["clustering"] == "run":
            paare[z["pair"]]["run"] = eintrag
        else:
            paare[z["pair"]]["clusterings"].append({"seed": int(z["clustering"]), **eintrag})
    d = {"field": "demo", "pairs": [{"from": int(p_[0]), "to": int(p_[2]), **v} for p_, v in sorted(paare.items())]}
    pfad.write_text(json.dumps(d), encoding="utf-8")
    return d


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
        texte, spitzen, echt = {}, {}, rp.save
        achsentexte, rauten, kopftexte, waagrecht = {}, {}, {}, {}
        # F14: die erfundenen Felder bekommen fuer diesen Test die Farben von QC und PIC, unter ihrem Namen und unter dem Kurznamen
        farben, eigene_farben = {}, dict(rp.FIELD_COLOR)
        rp.FIELD_COLOR.update({"demo": rp.FIELD_COLOR["QC"], "zwei": rp.FIELD_COLOR["PIC"]})
        hexe = lambda werte_: {matplotlib.colors.to_hex(c_) for c_ in np.atleast_2d(matplotlib.colors.to_rgba_array(werte_)) if c_[3] > 0}  # noqa: E731

        def farben_je_achse(fig):
            """Je Achse die Farben aller Linien, Marken, Punkte und Flaechen, dazu die aller Legenden (letzter Eintrag)."""
            def aus(teile):
                m = set()
                for t in teile:
                    if isinstance(t, matplotlib.lines.Line2D):
                        m |= {matplotlib.colors.to_hex(t.get_color())} if t.get_linestyle() not in ("None", "none", "") else set()
                        if t.get_marker() not in (None, "None", "none", ""):
                            m |= {matplotlib.colors.to_hex(c_) for c_ in (t.get_markerfacecolor(), t.get_markeredgecolor()) if isinstance(c_, tuple) or str(c_).lower() != "none"}
                    elif isinstance(t, matplotlib.patches.Patch):
                        m |= hexe(t.get_facecolor())
                    else:
                        m |= hexe(t.get_facecolor()) | hexe(t.get_edgecolor())
                return m
            je = [aus(list(ax.lines) + list(ax.patches) + list(ax.collections)) for ax in fig.axes]
            arten = (matplotlib.lines.Line2D, matplotlib.patches.Rectangle)
            legenden = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
            return je + [aus([t for l_ in legenden for t in l_.findobj(lambda o: isinstance(o, arten))])]

        orte = {}

        def fang(fig, name, *a, **k):
            farben[name] = farben_je_achse(fig)
            orte[name] = [(round(float(t.get_position()[0]), 3), round(float(t.get_position()[1]), 3), t.get_text()) for t in fig.axes[0].texts]
            texte[name] = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
            alle_texte.setdefault(name, set()).update(texte[name])
            achsentexte[name] = [[(round(float(x_), 3), t_.get_text()) for x_, t_ in zip(ax.get_xticks(), ax.get_xticklabels())] for ax in fig.axes]
            kopftexte[name] = [[t_ for t_ in ax.texts] for ax in fig.axes]
            waagrecht[name] = [sorted((round(float(l_.get_ydata()[0])), round(float(min(l_.get_xdata())), 4), round(float(max(l_.get_xdata())), 4)) for l_ in ax.lines
                                      if len(l_.get_xdata()) == 2 and l_.get_ydata()[0] == l_.get_ydata()[1] and l_.get_transform() == ax.transData) for ax in fig.axes]
            rauten[name] = [[tuple(round(float(v_), 6) for v_ in (l_.get_xdata()[0], l_.get_ydata()[0])) for l_ in ax.lines if l_.get_marker() == "D" and len(l_.get_xdata()) == 1] for ax in fig.axes]
            spitzen[name] = [ax._colorbar.extend for ax in fig.axes if getattr(ax, "_colorbar", None) is not None]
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
               and all(x in t1 for x in ("Weak Signal", "Emergent", "Trend", "Settled")),
               "F3 FigT1: Beschriftungen aus den Daten (Zahl der Clusterungen, Fenster mit Jahren und Topics, Median, Konfigurationen)")
            ok(rp.CLASS_EN == {"Weak Signal": "Weak Signal", "Emergent": "Emergent", "Trend": "Trend", "Complement": "Settled"} and list(rp.CLASS_EN) == list(rp.CLASS_ORDER)
               and achsentexte["FigT1_transitions_across_clusterings"][1] == [(0.0, "Weak Signal"), (1.0, "Emergent"), (2.0, "Trend"), (3.0, "Settled")],
               "F3 Settled ist der Name zum Schluessel Complement der Ergebnisdateien; in FigT1 steht jeder Name unter den Werten seiner Konfiguration")
            ok(all((tmp / "abb" / f"FigT1_transitions_across_clusterings{e}").is_file() for e in (".pdf", ".png", ".tif", "_greyscale.png")),
               "F3 FigT1: PDF, PNG, TIFF und Graustufenprobe geschrieben")
            klein = {p: dict(u, urteil=False) for p, u in ueb.items()}
            rp.LAYOUT = "melden"
            rp.LAYOUT_BEFUNDE.clear()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    wk_ = pf.figT1_transitions(klein, tmp / "abb_klein", tabelle)
                befunde_klein = rp.LAYOUT_BEFUNDE.get("FigT1_transitions_across_clusterings")
            finally:
                rp.LAYOUT = "aus"
            ok(wk_["B"] is None and set(wk_["A"]) == set(ueb) and "Median of the clusterings (B)" not in texte["FigT1_transitions_across_clusterings"]
               and "Random pairing: expectation and 95% range" in texte["FigT1_transitions_across_clusterings"]
               and (tmp / "abb_klein" / "FigT1_transitions_across_clusterings.pdf").is_file(),
               "F3 FigT1 ohne ein Paar mit zwei grossen Fenstern: nur (A), mittlere Breite")
            ok(befunde_klein == [], "F3 FigT1 ohne (B): die Legende passt in die mittlere Breite, kein Befund im Layout" + (f": {befunde_klein}" if befunde_klein else ""))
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
            ok("demo, 1991 to 2002\n18 topics" in c1 and "zwei, 2001 to 2026\n90 topics" in c1 and all(x in c1 for x in ("Weak Signal", "Emergent", "Trend", "Settled"))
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

            def ergaenze(ordner, nr):
                """Was Fig4 und Fig5 zusaetzlich lesen: Referenzkohaerenz je Topic und Kippwahrscheinlichkeit je Topic."""
                mem_ = pd.read_csv(ordner / "signal_memberships.csv")
                pd.DataFrame({"topic": mem_["topic"], "ratio_vs_global": np.exp(rng.normal(2.0, 0.7, size=len(mem_))).clip(1.2, 80)}).to_csv(ordner / f"reference_overlap_p{nr}.csv", index=False)
                pd.DataFrame({"topic": mem_["topic"], "baseline_margin": mem_["margin"], "flip_prob_s0.1": (0.5 * np.exp(-mem_["margin"] / 0.05)).round(4)}).to_csv(ordner / "perturbation_topics.csv", index=False)
            for (feld_, nr_) in roh_m:
                ergaenze(tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}", nr_)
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
            ok(all((ziel / f"{n}{e}").is_file() for n in ("Fig2_margin_distribution", "Fig3_class_profiles", "Fig4_ws_reference_coherence", "Fig5_perturbation_flip_vs_margin",
                                                           "Fig6_efa_pattern_loadings") for e in (".pdf", ".png", ".tif", "_greyscale.png"))
               and m_text.count("\n") == 7 and m_text.count("Fenster: QC, 2008 to 2017, QC, 2018 to 2026, zwei, 2001 to 2026") == 6 and "FigT1" not in m_text
               and rp._MANIFEST == vorher_manifest,
               "F8 FigM: sechs Abbildungen des Haupttexts im Ordner der Gruppe, eigenes Manifest mit den Fenstern, das Manifest der uebrigen Abbildungen bleibt")
            ok(texte["Fig4_ws_reference_coherence"].count("baseline of 1") == 1 and sum(t.startswith("median ") for t in texte["Fig4_ws_reference_coherence"]) == 3
               and sum("at least once,\nup to a margin of 0." in t for t in texte["Fig5_perturbation_flip_vs_margin"]) == 3 and "zwei, 2001 to 2026" in texte["Fig5_perturbation_flip_vs_margin"],
               "F8 FigM: Fig4 mit einer Zeile je Fenster, Fig5 mit einem Panel je Fenster und dem Namen als Kopf")
            (tmp / "daten" / "lauf_demo" / "prior" / "output_phase3" / "reference_overlap_p3.csv").rename(tmp / "daten" / "weg3.csv")
            try:
                pf.figM_manuskript_ueber_felder(gruppe, tmp / "abb_y")
                ok(False, "F8 eine fehlende Eingabe einer einzelnen Abbildung wird gemeldet")
            except FileNotFoundError as e:
                ok("reference_overlap_p3.csv fehlt" in str(e) and "QC, 2008 to 2017" in str(e), "F8 eine fehlende Eingabe einer einzelnen Abbildung wird gemeldet")
            ohne4 = pf.figM_manuskript_ueber_felder(gruppe, tmp / "abb_y", nur=("Fig2", "Fig3"))
            ok(ohne4["abbildungen"] == ["Fig2", "Fig3"], "F8 ohne die Abbildung, der die Eingabe fehlt, wird gezeichnet")
            (tmp / "daten" / "weg3.csv").rename(tmp / "daten" / "lauf_demo" / "prior" / "output_phase3" / "reference_overlap_p3.csv")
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
            ergaenze(tmp / "daten" / "lauf_demo" / "prior" / "output_phase1", 1)
            eins = pf.lade_gruppe("demo:1", tabelle, tmp / "daten")
            (tmp / "abb_o" / "gruppe_qc1").mkdir(parents=True)
            (tmp / "abb_o" / "gruppe_qc1" / "Fig6_efa_pattern_loadings.pdf").write_text("alt", encoding="utf-8")
            wo = pf.figM_manuskript_ueber_felder(eins, tmp / "abb_o")
            ok(wo["abbildungen"] == ["Fig2", "Fig2N", "Fig3", "Fig4", "Fig5"] and wo["entfallen"] == ["Fig6"] and wo["fenster"]["demo-1"]["faktoren"] is None
               and wo["fenster"]["demo-1"]["ladungen"] is None and wo["fenster"]["demo-1"]["topics"] == 18
               and not (tmp / "abb_o" / "gruppe_qc1" / "Fig6_efa_pattern_loadings.pdf").exists()
               and (tmp / "abb_o" / "gruppe_qc1" / "Fig3_class_profiles.pdf").is_file()
               and wm["abbildungen"] == ["Fig2", "Fig2N", "Fig3", "Fig4", "Fig5", "Fig6"] and wm["entfallen"] == [],
               "F8 FigM ohne Faktoren: Fig6 steht unter entfallen statt unter abbildungen, eine fruehere Fassung im Ordner ist weg")
            # der ganze Satz fuer ein einzelnes Fenster (ein Feld mit nur einem Fenster) und fuer drei Fenster
            from test_paper_figures_rp_layout import erfundenes_fenster as volles_fenster
            volles_fenster(tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1", (12, 9, 8, 11), 1, rng, faktoren=3)
            volles_fenster(tmp / "daten" / "lauf_demo" / "prior" / "output_phase3", (20, 14, 12, 18), 3, rng, faktoren=3)
            volles_fenster(tmp / "daten" / "lauf_demo" / "prior" / "output_phase4", (30, 22, 20, 28), 4, rng, faktoren=4)
            rp.LAYOUT, rp.save = "melden", echt
            rp.LAYOUT_BEFUNDE.clear()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    we = pf.figM_manuskript_ueber_felder(pf.lade_gruppe("zwei:1", tabelle, tmp / "daten"), tmp / "abb_e", nur=pf.HAUPTTEXT + pf.ANHANG)
                    wd = pf.figM_manuskript_ueber_felder(gruppe, tmp / "abb_d", nur=pf.HAUPTTEXT + pf.ANHANG)
                befunde = {k: len(v) for k, v in rp.LAYOUT_BEFUNDE.items() if v}
            finally:
                rp.LAYOUT, rp.save = "aus", fang
            dateien_e = sorted(p_.name for p_ in (tmp / "abb_e" / "gruppe_zwei1").glob("*.pdf"))
            ok(we["abbildungen"] == list(pf.HAUPTTEXT + pf.ANHANG) and we["entfallen"] == [] and len(dateien_e) == 15
               and "FigA5a_indicator_correlations_phase1.pdf" in dateien_e,
               f"F8 FigM mit einem Fenster und dem ganzen Satz: 15 Abbildungen, nichts entfaellt ({len(dateien_e)})")
            dateien_d = sorted(p_.name for p_ in (tmp / "abb_d" / "gruppe_qc3_qc4_zwei1").glob("*.pdf"))
            ok(wd["entfallen"] == ["FigA9"] and len(dateien_d) == 16 and {"FigA5a_indicator_correlations_phase3.pdf", "FigA5b_indicator_correlations_phase4.pdf",
                                                                          "FigA5c_indicator_correlations_phase1.pdf"} <= set(dateien_d),
               f"F8 FigM mit drei Fenstern und dem ganzen Satz: 16 Abbildungen, FigA9 entfaellt ({len(dateien_d)})")
            ok(not befunde, "F8 der ganze Satz fuer ein und fuer drei Fenster ohne Befund im Layout" + (f": {befunde}" if befunde else ""))

            # ---- F17: Margin und Rauschen in einem Bild
            gruppe = pf.lade_gruppe("demo:3,demo:4,zwei:1", tabelle, tmp / "daten")
            achsen17, namen17 = {}, {}
            fang_ = rp.save

            def fang17(fig, name, *a, **k):
                if name == "Fig2_margin_and_noise":
                    achsen17[len(achsen17)] = [(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes]
                    namen17[len(namen17)] = [ax.get_xlabel() for ax in fig.axes]
                return fang_(fig, name, *a, **k)
            rp.save = fang17
            rp.LAYOUT = "melden"
            rp.LAYOUT_BEFUNDE.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                w17 = pf.figM_manuskript_ueber_felder(gruppe, tmp / "abb17", nur=("Fig2N",))
            t17 = texte["Fig2_margin_and_noise"]
            def zonen(feld_, nr_):
                o_ = tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}"
                m_ = pd.read_csv(o_ / "signal_memberships.csv").set_index("topic")["margin"]
                y_ = pd.read_csv(o_ / "perturbation_topics.csv").set_index("topic")["flip_prob_s0.1"]
                je_ = [[y_[t_] for t_ in m_.index if u_ <= m_[t_] < o2_] for u_, o2_ in ((0, .05), (.05, .1), (.1, 9))]
                return m_, [100.0 * sum(x_) / len(x_) if x_ else None for x_ in je_]
            gut = w17["abbildungen"] == ["Fig2N"] and list(w17["margin_und_rauschen"]) == ["QC, 2008 to 2017", "QC, 2018 to 2026", "zwei, 2001 to 2026"]
            for (feld_, nr_), w_ in zip((("demo", 3), ("demo", 4), ("zwei", 1)), w17["margin_und_rauschen"].values()):
                m_, mittel_ = zonen(feld_, nr_)
                gut &= w_["topics"] == len(m_) and abs(w_["median"] - statistics.median(m_)) < 1e-12 and w_["unter_005"] == sum(x_ < .05 for x_ in m_) and w_["unter_010"] == sum(x_ < .1 for x_ in m_)
                gut &= all((a_ is None and b_ is None) or abs(a_ - b_) < 1e-9 for a_, b_ in zip(w_["rauschen"], mittel_))
                gut &= any(t_.startswith("mean share of replicates\nbelow 0.05: ") and (mittel_[0] is None or f"below 0.05: {mittel_[0]:.1f}%" in t_ or mittel_[0] < 0.1) for t_ in t17)
            ok(gut and (tmp / "abb17" / "gruppe_qc3_qc4_zwei1" / "Fig2_margin_and_noise.pdf").is_file(),
               "F17 Fig2N: Topics, Median, hybride Zone und Mittel der Kippwahrscheinlichkeit je Zone wie aus den Dateien nachgerechnet")
            ok(len(achsen17[0]) == 6 and len({x_ for x_, _ in achsen17[0]}) == 1 and len({y_ for _, y_ in achsen17[0][3:]}) == 1,
               "F17 Fig2N: alle sechs Achsen haben dieselbe x-Achse, die untere Zeile dieselbe y-Achse")
            formel17 = "Margin $\\Delta m = m^{(1)} - m^{(2)}$"
            ok(not any("null models" in t_ for t_ in t17) and all("zufall" not in w_ for w_ in w17["margin_und_rauschen"].values()),
               "F17 Fig2N ohne die Tabellen der Nullmodelle: keine Zeile zu ihnen, weder im Bild noch in den Zahlen")
            ok(namen17[0] == [""] * 3 + [formel17] * 3, "F17 Fig2N: die untere Zeile traegt die Formel der Margin wie Abschnitt 3.4, die obere keine Beschriftung")
            with contextlib.redirect_stdout(io.StringIO()):
                w17e = pf.figM_manuskript_ueber_felder(pf.lade_gruppe("zwei:1", tabelle, tmp / "daten"), tmp / "abb17e", nur=("Fig2N",))
            befunde17 = {k_: v_ for k_, v_ in rp.LAYOUT_BEFUNDE.items() if v_}
            rp.LAYOUT = "aus"
            man17 = [z_ for z_ in csv.DictReader(open(tmp / "abb17e" / "gruppe_zwei1" / "manifest.csv", encoding="utf-8"))]
            ok(len(achsen17[1]) == 2 and list(w17e["margin_und_rauschen"]) == ["zwei, 2001 to 2026"] and man17[0]["width_class"] == "single" and not befunde17,
               "F17 Fig2N mit einem Fenster: zwei Achsen, einspaltig, kein Befund im Layout" + (f": {befunde17}" if befunde17 else ""))
            pt17 = tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1" / "perturbation_topics.csv"
            roh17 = pt17.read_text(encoding="utf-8")
            ms17 = tmp / "daten" / "lauf_zwei" / "prior" / "output_phase1" / "signal_memberships.csv"
            rohm17 = ms17.read_text(encoding="utf-8")
            d17, dm17 = pd.read_csv(pt17), pd.read_csv(ms17)                       # eine Zone ohne Topic: alle Margins ab 0.10
            dm17["margin"] = dm17["margin"] + 0.10
            d17["baseline_margin"] = d17["baseline_margin"] + 0.10
            dm17.to_csv(ms17, index=False); d17.to_csv(pt17, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                w17l = pf.figM_manuskript_ueber_felder(pf.lade_gruppe("zwei:1", tabelle, tmp / "daten"), tmp / "abb17l", nur=("Fig2N",))
            ok(w17l["margin_und_rauschen"]["zwei, 2001 to 2026"]["rauschen"][:2] == [None, None] and any("below 0.05: no topic\n0.05 to below 0.10: no topic" in t_ for t_ in texte["Fig2_margin_and_noise"]),
               "F17 Fig2N: eine Zone ohne Topic traegt statt eines Mittels den Vermerk no topic")
            ms17.write_text(rohm17, encoding="utf-8")
            for was_, neu17 in (("mit einer anderen Margin", d17.to_csv(index=False)), ("ohne eines der Topics", pd.read_csv(io.StringIO(roh17)).iloc[1:].to_csv(index=False))):
                pt17.write_text(neu17, encoding="utf-8")
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        pf.figM_manuskript_ueber_felder(pf.lade_gruppe("zwei:1", tabelle, tmp / "daten"), tmp / "abb17x", nur=("Fig2N",))
                    ok(False, f"F17 eine Tabelle des Rauschens {was_} wird abgelehnt")
                except AssertionError as e_:
                    ok("passen nicht zu signal_memberships.csv" in str(e_), f"F17 eine Tabelle des Rauschens {was_} wird abgelehnt")
            pt17.write_text(roh17, encoding="utf-8")
            rp.save = fang_

            # ---- F18: FigT1 mit der Erwartung bei zufaelliger Paarung
            from math import comb
            mat = erfundene_matrizen(tmp / "uebergaenge.json", zeilen, rng)
            uz = pf.lade_zufall(ueb, tmp / "uebergaenge.csv", tmp / "uebergaenge.json")
            cl18 = next(z_ for z_ in mat["pairs"] if (z_["from"], z_["to"]) == (3, 4))["clusterings"]
            soll18 = {}
            for k_, spalte in (("ws_to_ws", "WS"), ("ws_to_emergent", "Emergent"), ("ws_to_trend", "Trend"), ("ws_to_complement", "Complement")):
                je_ = []
                for z_ in cl18:
                    m_ = z_["matrix"]
                    N_, n_, C_ = sum(sum(r_.values()) for r_ in m_.values()), sum(m_["WS"].values()), sum(r_[spalte] for r_ in m_.values())
                    p_ = [comb(C_, x_) * comb(N_ - C_, n_ - x_) / comb(N_, n_) if n_ - x_ <= N_ - C_ else 0.0 for x_ in range(min(C_, n_) + 1)]
                    kum = np.cumsum(p_)
                    je_.append((100 * C_ / N_, 100 * int(np.argmax(kum >= 0.025)) / n_, 100 * int(np.argmax(kum >= 0.975)) / n_))
                soll18[k_] = [statistics.median(x_) for x_ in zip(*je_)]
            ok("ws_zufall" not in uz["1-2"] and "ws_zufall" not in ueb["3-4"] and all(np.allclose([uz["3-4"]["ws_zufall"][k_][x_] for x_ in ("erwartet", "unten", "oben")], v_, atol=1e-9)
                                                                                      for k_, v_ in soll18.items()),
               "F18 lade_zufall: Erwartung und Spanne je Konfiguration wie mit Binomialkoeffizienten nachgerechnet, nur fuer das Paar mit Urteil")
            lauf18 = next(z_ for z_ in mat["pairs"] if (z_["from"], z_["to"]) == (3, 4))["run"]["matrix"]
            N18 = sum(sum(r_.values()) for r_ in lauf18.values())
            soll18l = {k_: 100.0 * sum(r_[s_] for r_ in lauf18.values()) / N18 for k_, s_ in (("ws_to_ws", "WS"), ("ws_to_emergent", "Emergent"), ("ws_to_trend", "Trend"), ("ws_to_complement", "Complement"))}
            ok(all(abs(uz["3-4"]["ws_zufall"][k_]["erwartet_lauf"] - v_) < 1e-9 for k_, v_ in soll18l.items()) and len({round(v_, 6) for v_ in soll18l.values()}) > 1,
               "F18 lade_zufall: Erwartung des Hauptlaufs aus seiner eigenen Matrix wie nachgerechnet")
            grenzen18, rauten18 = {}, {}

            def fang18(fig, name, *a, **k):
                grenzen18[name] = [ax.get_ylim() for ax in fig.axes]
                rauten18[name] = [[(round(float(x_), 3), round(float(y_), 6)) for c_ in ax.collections if len(c_.get_offsets()) == 1 and np.allclose(c_.get_facecolor()[0][:3], 1.0)
                                   for x_, y_ in c_.get_offsets()] for ax in fig.axes]
                return fang_(fig, name, *a, **k)
            rp.save = fang18
            rp.LAYOUT = "melden"
            rp.LAYOUT_BEFUNDE.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                w18 = pf.figT1_transitions(uz, tmp / "abb18", tabelle, zufall=True)
                w18o = pf.figT1_transitions(uz, tmp / "abb18", tabelle)
            befunde18 = {k_: v_ for k_, v_ in rp.LAYOUT_BEFUNDE.items() if v_}
            rp.LAYOUT = "aus"
            rp.save = fang_
            t18 = texte["FigT1_transitions_and_expectation"]
            ok(all(f"median {w18['B'][k_]['median']:.0f}%\nexpected {soll18[k_][0]:.0f}%" in t18 for k_ in soll18) and "Random pairing: expectation and 95% range" in t18
               and w18["B"]["ws_to_ws"]["zufall"] == uz["3-4"]["ws_zufall"]["ws_to_ws"] and w18["A"] == w18o["A"] and "zufall" not in w18o["B"]["ws_to_ws"],
               "F18 FigT1 mit Erwartung: Median und Erwartung stehen ueber jeder Konfiguration, die uebrigen Zahlen gleichen der Fassung ohne")
            ok(len(set(grenzen18["FigT1_transitions_and_expectation"])) == 1 and not befunde18
               and all((tmp / "abb18" / f"{n_}.pdf").is_file() for n_ in ("FigT1_transitions_and_expectation", "FigT1_transitions_across_clusterings"))
               and "Random pairing: expectation and 95% range (A)" in texte["FigT1_transitions_across_clusterings"],
               "F18 FigT1 mit Erwartung: beide Teile haben dieselbe Skala, kein Befund im Layout, die Fassung ohne Erwartung bleibt daneben" + (f": {befunde18}" if befunde18 else ""))
            ok([y_ for _, y_ in sorted(rauten18["FigT1_transitions_and_expectation"][1])] == [round(soll18l[k_], 6) for k_ in ("ws_to_ws", "ws_to_emergent", "ws_to_trend", "ws_to_complement")]
               and not rauten18["FigT1_transitions_and_expectation"][0] and not any(rauten18["FigT1_transitions_across_clusterings"]) and "Main analysis, expected (B)" in t18
               and "Main analysis, expected (B)" not in texte["FigT1_transitions_across_clusterings"],
               "F18 FigT1 mit Erwartung: je Konfiguration eine offene Raute auf der Hoehe der Erwartung des Hauptlaufs, mit Eintrag in der Legende; ohne Erwartung keine")
            falsch18 = json.loads(json.dumps(mat))
            falsch18["pairs"][2]["clusterings"][4]["matrix"]["WS"]["Trend"] += 1
            kurz18 = json.loads(json.dumps(mat))
            kurz18["pairs"][2]["clusterings"].pop()
            lauf18f = json.loads(json.dumps(mat))
            lauf18f["pairs"][2]["run"]["matrix"]["WS"]["Trend"] += 1
            for was_, d_, grund in (("mit einer anderen Zeile der Weak Signals", falsch18, "passen nicht zusammen"), ("mit einer anderen Zeile im Hauptlauf", lauf18f, "des Hauptlaufs passen nicht zusammen"), ("mit einer Clusterung weniger", kurz18, "19 Matrizen"),
                                    ("ohne das Paar", {"pairs": mat["pairs"][:2]}, "Paar 3-4 fehlt")):
                (tmp / "falsch18.json").write_text(json.dumps(d_), encoding="utf-8")
                try:
                    pf.lade_zufall(ueb, tmp / "uebergaenge.csv", tmp / "falsch18.json")
                    ok(False, f"F18 Matrizen {was_} werden abgelehnt")
                except AssertionError as e_:
                    ok(grund in str(e_), f"F18 Matrizen {was_} werden abgelehnt")
            try:
                pf.figT1_transitions(ueb, tmp / "abb18x", tabelle, zufall=True)
                ok(False, "F18 FigT1 mit Erwartung ohne Matrizen wird abgelehnt")
            except AssertionError as e_:
                ok("lade_zufall" in str(e_), "F18 FigT1 mit Erwartung ohne Matrizen wird abgelehnt")

            # ---- F9: belastbare Weak Signals
            import config as _cfg
            pr_dims = list(_cfg.DIM_NAMES)
            ws_je = {}
            for feld_, nr_ in (("demo", 3), ("demo", 4), ("zwei", 1)):
                mem_ = pd.read_csv(tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}" / "signal_memberships.csv").set_index("topic")
                ws_je[(feld_, nr_)] = [int(t) for t in mem_.index[mem_[["m_ws", "m_ec", "m_trend", "m_latent"]].values.argmax(axis=1) == 0]]
            kein_ws = [t for t in range(60) if t not in ws_je[("demo", 3)]][0]
            zeilen_b = [("demo", 3, ws_je[("demo", 3)][0], "Weak Signal", 1), ("demo", 3, ws_je[("demo", 3)][1], "Weak Signal", 0),
                        ("demo", 4, ws_je[("demo", 4)][0], "Weak Signal", 1), ("demo", 4, ws_je[("demo", 4)][1], "Weak Signal", 1),
                        ("zwei", 1, ws_je[("zwei", 1)][0], "Weak Signal", 1), ("zwei", 1, 3, "Trend", 1)]
            pd.DataFrame(zeilen_b, columns=["feld", "phase", "topic", "konfiguration", "belastbar"]).to_csv(tmp / "je_topic.csv", index=False)
            (tmp / "grenze").mkdir()
            a3, a4, b4, z1 = ws_je[("demo", 3)][0], ws_je[("demo", 4)][0], ws_je[("demo", 4)][1], ws_je[("zwei", 1)][0]
            pd.DataFrame([(-1, 3, a3, True, True), (1, 3, a3, True, True), (-1, 4, a4, True, True), (1, 4, a4, True, False),
                          (-1, 4, b4, True, True), (1, 4, b4, False, False)], columns=["shift_years", "phase", "topic", "recovered", "same_configuration"]
                         ).to_csv(tmp / "grenze" / "grenzverschiebung_demo_topics.csv", index=False)
            pd.DataFrame([(-1, 1, z1, True, True), (1, 1, z1, True, True)], columns=["shift_years", "phase", "topic", "recovered", "same_configuration"]
                         ).to_csv(tmp / "grenze" / "grenzverschiebung_zwei_topics.csv", index=False)
            ohne = pf.lade_belastbare(tmp / "je_topic.csv")
            mit = pf.lade_belastbare(tmp / "je_topic.csv", tmp / "grenze")
            ok(ohne["belastbar_gesamt"] == 5 and ohne["belastbar"] == 4 and sorted(ohne["topics"]) == sorted([("demo", 3, a3), ("demo", 4, a4), ("demo", 4, b4), ("zwei", 1, z1)])
               and sorted(mit["topics"]) == sorted([("demo", 3, a3), ("zwei", 1, z1)]) and mit["mit_grenze"] and not ohne["mit_grenze"],
               "F9 lade_belastbare: belastbare Weak Signals, mit der Grenzverschiebung nur die in beiden Richtungen mit gleicher Konfiguration")
            w8 = pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb9")
            gut = [(t["feld"], t["phase"]) for t in w8["topics"]] == [("demo", 3), ("demo", 4), ("demo", 4), ("zwei", 1)] and w8["gezeigt"] == 4
            for t in w8["topics"]:
                o_ = tmp / "daten" / f"lauf_{t['feld']}" / "prior" / f"output_phase{t['phase']}"
                mem_ = pd.read_csv(o_ / "signal_memberships.csv").set_index("topic"); dim_ = pd.read_csv(o_ / "dimension_scores.csv").set_index("topic")
                andere = float(mem_.loc[t["topic"], ["m_trend", "m_ec", "m_latent"]].max())
                gut &= abs(t["m_ws"] - float(mem_.loc[t["topic"], "m_ws"])) < 1e-12 and abs(t["margin"] - (float(mem_.loc[t["topic"], "m_ws"]) - andere)) < 1e-12
                gut &= np.allclose(t["profil"], dim_.loc[t["topic"], pr_dims].values) and np.allclose(t["median"], dim_.loc[ws_je[(t["feld"], t["phase"])], pr_dims].median().values)
            m4 = [t["m_ws"] for t in w8["topics"] if (t["feld"], t["phase"]) == ("demo", 4)]
            tx = texte["FigA8_robust_weak_signal_profiles"]
            ok(gut and m4 == sorted(m4, reverse=True) and w8["weak_signals_je_fenster"] == {f"{f_}-{n_}": len(v) for (f_, n_), v in ws_je.items()},
               "F9 FigA8 gibt je Topic Zugehoerigkeit, Margin, Profil und den Median der Weak Signals des Fensters zurueck, wie aus den Dateien nachgerechnet")
            ok("QC, 2008 to 2017" in tx and "zwei, 2001 to 2026" in tx and f"T{a3}" in tx and f"median of {len(ws_je[('demo', 3)])} Weak Signal topics" in tx and "margin" in tx
               and (tmp / "abb9" / "FigA8_robust_weak_signal_profiles.pdf").is_file() and not any("term" in t for t in tx),
               "F9 FigA8: Fenster als Koepfe, Zeilen mit Nummer des Topics und Median, ohne Begriffe")
            # F16: Kopf der Spalten in der Reihenfolge der Tabellen des Papers, unter jedem Kuerzel der Wert dieser Dimension
            code_ = {"PE": "Wahrnehmbarkeit", "DI": "Diffusion", "DS": "Entwicklungsphase", "EO": "Epistemische Offenheit", "IP": "Wirkungspotenzial"}
            felder8 = orte["FigA8_robust_weak_signal_profiles"]
            kopf8 = {x_: t_ for x_, y_, t_ in felder8 if t_ in code_ and y_ < 0}
            zeilen8 = {y_: t_ for x_, y_, t_ in felder8 if re.fullmatch(r"T\d+", t_)}
            zahl_ = lambda t_: float(t_.replace("\u2212", "-").replace("$-$", "-"))  # noqa: E731
            gut8 = [kopf8[x_] for x_ in sorted(kopf8)] == ["PE", "DI", "DS", "IP", "EO"] and len(zeilen8) == 4
            for y_, topic_ in zip(sorted(zeilen8), w8["topics"]):
                dim_ = pd.read_csv(tmp / "daten" / f"lauf_{topic_['feld']}" / "prior" / f"output_phase{topic_['phase']}" / "dimension_scores.csv").set_index("topic")
                gut8 &= zeilen8[y_] == f"T{topic_['topic']}"
                for x_, c_ in kopf8.items():
                    wert_ = next(t_ for a_, b_, t_ in felder8 if a_ == x_ and b_ == y_)
                    gut8 &= abs(zahl_(wert_) - float(dim_.loc[topic_["topic"], code_[c_]])) <= 0.00501
            ok(gut8, "F16 FigA8: Spalten in der Reihenfolge der Tabellen des Papers, unter jedem Kuerzel steht der Wert dieser Dimension")
            ok(spitzen["FigA8_robust_weak_signal_profiles"] == ["neither"] and "$\\leq$ \u22122" in tx and "$\\geq$ 2" in tx and "\u22121" in tx,
               "F13 FigA8: Farbbalken ohne Spitzen, die Enden der Skala als kleiner oder gleich -2 und groesser oder gleich 2")
            # ---- F19: Namen statt Nummern
            namen19 = {("demo", 3, a3): "erster Name", ("demo", 4, a4): "zweiter Name", ("demo", 4, b4): "ein dritter und etwas laengerer Name", ("zwei", 1, z1): "vierter Name"}
            schreibe19 = lambda d_: (tmp / "namen.csv").write_text("feld,phase,topic,name\n" + "".join(f"{f_},{p_},{t_},{n_}\n" for (f_, p_, t_), n_ in d_), encoding="utf-8")  # noqa: E731
            schreibe19(namen19.items())
            rp.LAYOUT = "melden"
            rp.LAYOUT_BEFUNDE.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                w19 = pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb19", namen=pf.lade_namen(tmp / "namen.csv"))
            tx19, felder19 = texte["FigA8_robust_weak_signals_named"], orte["FigA8_robust_weak_signals_named"]
            kopf19 = {x_: t_ for x_, y_, t_ in felder19 if t_ in code_ and y_ < 0}
            zeile19 = {t_: y_ for _, y_, t_ in felder19 if t_ in namen19.values()}
            gut19 = pf.lade_namen(tmp / "namen.csv") == namen19 and len(zeile19) == 4 and [t_["bezeichnung"] for t_ in w19["topics"]] == [namen19[(t_["feld"], t_["phase"], t_["topic"])] for t_ in w19["topics"]]
            for t_ in w19["topics"]:
                dim_ = pd.read_csv(tmp / "daten" / f"lauf_{t_['feld']}" / "prior" / f"output_phase{t_['phase']}" / "dimension_scores.csv").set_index("topic")
                for x_, c_ in kopf19.items():
                    wert_ = next(z_ for a_, b_, z_ in felder19 if a_ == x_ and b_ == zeile19[t_["bezeichnung"]])
                    gut19 &= abs(zahl_(wert_) - float(dim_.loc[t_["topic"], code_[c_]])) <= 0.00501
            ok(gut19 and not any(re.fullmatch(r"T\d+", t_) for t_ in tx19) and "$m^{\\mathrm{ws}}$" in tx19 and (tmp / "abb19" / "FigA8_robust_weak_signals_named.pdf").is_file()
               and "bezeichnung" not in w8["topics"][0] and [{k_: v_ for k_, v_ in t_.items() if k_ != "bezeichnung"} for t_ in w19["topics"]] == w8["topics"],
               "F19 FigA8 mit Namen: jeder Name steht in der Zeile seines Topics, keine Nummer, dieselben Zahlen wie in der Fassung ohne Namen")
            lang19 = dict(namen19)
            lang19[("zwei", 1, z1)] = "ein sehr langer Name fuer ein Topic, der nicht mehr passt"
            schreibe19([(k_, n_.replace(",", "")) for k_, n_ in lang19.items()])
            with contextlib.redirect_stdout(io.StringIO()):
                pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb19l", namen=pf.lade_namen(tmp / "namen.csv"))
            man19 = [z_ for z_ in rp._MANIFEST if z_["file"] == "FigA8_robust_weak_signals_named"]
            befunde19 = {k_: v_ for k_, v_ in rp.LAYOUT_BEFUNDE.items() if v_}
            rp.LAYOUT = "aus"
            ok([z_["width_class"] for z_ in man19[-2:]] == ["mid", "double"] and not befunde19 and "mit Namen" in man19[-1]["note"],
               "F19 FigA8 mit einem langen Namen: breites Blatt, kein Befund im Layout" + (f": {befunde19}" if befunde19 else ""))
            schreibe19(list(namen19.items())[1:])
            try:
                pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb19x", namen=pf.lade_namen(tmp / "namen.csv"))
                ok(False, "F19 ein Topic ohne Namen wird gemeldet")
            except AssertionError as e_:
                ok(f"demo Phase 3 T{a3}" in str(e_), "F19 ein Topic ohne Namen wird gemeldet")
            for was_, liste, grund in (("zwei Namen fuer ein Topic", list(namen19.items()) + [(("demo", 3, a3), "noch einer")], "zwei Namen"),
                                       ("derselbe Name fuer zwei Topics eines Fensters", [(k_, "gleich" if k_[:2] == ("demo", 4) else n_) for k_, n_ in namen19.items()], "derselbe Name"),
                                       ("ein leerer Name", [(k_, "" if k_[0] == "zwei" else n_) for k_, n_ in namen19.items()], "ist leer"),
                                       ("ein Name mit Formelzeichen", [(k_, "a $x$" if k_[0] == "zwei" else n_) for k_, n_ in namen19.items()], "Formelzeichen")):
                schreibe19(liste)
                try:
                    pf.lade_namen(tmp / "namen.csv")
                    ok(False, f"F19 {was_} wird abgelehnt")
                except AssertionError as e_:
                    ok(grund in str(e_), f"F19 {was_} wird abgelehnt")
            try:
                pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb19x", begriffe=True, namen=namen19)
                ok(False, "F19 Begriffe und Namen zugleich werden abgelehnt")
            except AssertionError as e_:
                ok("entweder" in str(e_), "F19 Begriffe und Namen zugleich werden abgelehnt")
            # mit Begriffen (nur lokal): doppelte Breite, Begriffe neben der Nummer, nicht in den zurueckgegebenen Zahlen
            for feld_, nr_ in (("demo", 3), ("demo", 4), ("zwei", 1)):
                o_ = tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}"
                t_ = pd.read_csv(o_ / "signal_memberships.csv")["topic"]
                pd.DataFrame({"topic": np.repeat(t_.values, 3), "keyword": [f"{w_} erfundener begriff {i_}" for i_ in t_.values for w_ in ("erster", "zweiter", "dritter")],
                              "score": 0.5}).to_csv(o_ / "topic_keywords.csv", index=False)
            w8b = pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb9b", begriffe=True)
            txb = texte["FigA8_robust_weak_signal_profiles"]
            man_b = [z for z in rp._MANIFEST if z["file"] == "FigA8_robust_weak_signal_profiles"][-1]
            ok(f"T{a3}: erster erfundener begriff {a3}" in txb and not any("zweiter erfundener" in t and "dritter" in t for t in txb) and man_b["width_class"] == "double"
               and "mit Begriffen" in man_b["note"] and "begriff" not in json.dumps(w8b) and [t["topic"] for t in w8b["topics"]] == [t["topic"] for t in w8["topics"]]
               and (tmp / "abb9b" / "FigA8_robust_weak_signal_profiles.pdf").is_file(),
               "F9 FigA8 mit Begriffen: Begriffe neben der Nummer, doppelte Breite, Vermerk im Manifest; die zurueckgegebenen Zahlen enthalten keine Begriffe")
            for feld_, nr_ in (("demo", 3), ("demo", 4), ("zwei", 1)):
                (tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}" / "topic_keywords.csv").unlink()
            try:
                pf.figA8_robust_weak_signals(ohne, tabelle, tmp / "daten", tmp / "abb9b", begriffe=True)
                ok(False, "F9 FigA8 mit Begriffen ohne topic_keywords.csv scheitert")
            except FileNotFoundError:
                ok(True, "F9 FigA8 mit Begriffen ohne topic_keywords.csv scheitert")
            pd.DataFrame([("demo", 3, kein_ws, "Weak Signal", 1)], columns=["feld", "phase", "topic", "konfiguration", "belastbar"]).to_csv(tmp / "falsch.csv", index=False)
            try:
                pf.figA8_robust_weak_signals(pf.lade_belastbare(tmp / "falsch.csv"), tabelle, tmp / "daten", tmp / "abb9")
                ok(False, "F9 ein Topic, das im Hauptlauf kein Weak Signal ist, wird abgelehnt")
            except AssertionError as e:
                ok("im Hauptlauf kein Weak Signal" in str(e), "F9 ein Topic, das im Hauptlauf kein Weak Signal ist, wird abgelehnt")
            # ---- F10: verschobene Grenzen
            def gv_tabelle(feld_, zeilen_):
                sp_ = ["shift_years", "phase", "n_topics_main", "n_topics_recovered", "share_topics_recovered", "n_recovered_same_configuration", "share_recovered_same_configuration",
                       "benchmark_n_runs"] + [f"benchmark_{g_}_{k_}" for g_ in ("share_topics_recovered", "share_recovered_same_configuration") for k_ in ("min", "median", "max")]
                pd.DataFrame(zeilen_, columns=sp_).to_csv(tmp / "grenze" / f"grenzverschiebung_{feld_}_phasen.csv", index=False)
            gv_tabelle("demo", [(-1, 3, 50, 20, 0.40, 15, 0.75, 20, 0.45, 0.55, 0.60, 0.70, 0.80, 0.90), (1, 3, 50, 25, 0.50, 20, 0.80, 20, 0.45, 0.55, 0.60, 0.70, 0.80, 0.90),
                                (-1, 4, 70, 35, 0.50, 28, 0.80, 20, 0.50, 0.58, 0.65, 0.76, 0.80, 0.82), (1, 4, 70, 42, 0.60, 21, 0.50, 20, 0.50, 0.58, 0.65, 0.76, 0.80, 0.82)])
            gv_tabelle("zwei", [(-1, 1, 40, 30, 0.75, 27, 0.90, 20, 0.67, 0.72, 0.79, 0.78, 0.84, 0.92), (1, 1, 40, 28, 0.70, 21, 0.75, 20, 0.67, 0.72, 0.79, 0.78, 0.84, 0.92)])
            gv = pf.lade_grenzverschiebung(tmp / "grenze", ["demo", "zwei"], tabelle)
            ok([(e["feld"], e["nr"], tuple(e["jahre"]), e["topics"]) for e in gv] == [("demo", 3, (2008, 2017), 50), ("demo", 4, (2018, 2026), 70), ("zwei", 1, (2001, 2026), 40)]
               and gv[0]["wieder"] == {"spanne": [45.0, 55.00000000000001, 60.0], "frueher": 40.0, "spaeter": 50.0, "n_frueher": 20, "n_spaeter": 25}
               and abs(gv[1]["gleich"]["spaeter"] - 50.0) < 1e-9 and gv[2]["clusterungen"] == 20,
               "F10 lade_grenzverschiebung: Fenster mit Jahren, Anteile in Prozent, Spannen und Zaehlwerte je Richtung")
            wg = pf.figG1_boundary_shift(gv, tmp / "abb10")
            tg = texte["FigG1_boundary_shift"]
            ok(wg["unter_der_spanne"] == 3 and wg["fenster"]["demo-3"]["in_der_spanne"] == {"wieder": {"frueher": False, "spaeter": True}, "gleich": {"frueher": True, "spaeter": True}}
               and wg["fenster"]["demo-4"]["in_der_spanne"]["gleich"] == {"frueher": True, "spaeter": False} and wg["fenster"]["zwei-1"]["in_der_spanne"]["gleich"]["spaeter"] is False
               and wg["clusterungen"] == 20 and "QC, 2008 to 2017\n50 topics" in tg and "zwei, 2001 to 2026\n40 topics" in tg and (tmp / "abb10" / "FigG1_boundary_shift.pdf").is_file(),
               "F10 FigG1: Werte je Fenster und Richtung, Lage zur Spanne der Clusterungen, drei Werte unter der Spanne, Kurzname aus der Phasentabelle")
            gv_tabelle("zwei", [(-1, 1, 40, 30, 0.75, 27, 0.90, 20, 0.67, 0.72, 0.79, 0.78, 0.84, 0.92)])
            try:
                pf.lade_grenzverschiebung(tmp / "grenze", ["zwei"], tabelle)
                ok(False, "F10 eine fehlende Richtung wird abgelehnt")
            except AssertionError as e:
                ok("je eine Zeile fuer -1 und +1 Jahr" in str(e), "F10 eine fehlende Richtung wird abgelehnt")
            gv_tabelle("zwei", [(-1, 1, 40, 30, 0.75, 27, 0.90, 20, 0.79, 0.72, 0.67, 0.78, 0.84, 0.92), (1, 1, 40, 28, 0.70, 21, 0.75, 20, 0.79, 0.72, 0.67, 0.78, 0.84, 0.92)])
            try:
                pf.lade_grenzverschiebung(tmp / "grenze", ["zwei"], tabelle)
                ok(False, "F10 eine Spanne in falscher Reihenfolge wird abgelehnt")
            except AssertionError as e:
                ok("Spanne in falscher Reihenfolge" in str(e), "F10 eine Spanne in falscher Reihenfolge wird abgelehnt")
            # ---- F11: Baender der Zugehoerigkeiten
            spalte_k = {"Weak Signal": "m_ws", "Emergent": "m_ec", "Trend": "m_trend", "Complement": "m_latent"}

            def baender(feld_, nr_, ohne=()):
                o_ = tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}"
                mem_ = pd.read_csv(o_ / "signal_memberships.csv")
                b_ = pd.DataFrame({"topic": mem_["topic"]})
                for c in spalte_k.values():
                    breite_ = rng.uniform(0.02, 0.12, size=len(mem_))
                    b_[f"{c}_p5"] = (mem_[c] - breite_).clip(0, 1); b_[f"{c}_median"] = (mem_[c] + rng.normal(0, 0.01, size=len(mem_))).clip(0, 1); b_[f"{c}_p95"] = (mem_[c] + breite_).clip(0, 1)
                    b_[f"{c}_median"] = b_[[f"{c}_p5", f"{c}_median"]].max(axis=1); b_[f"{c}_median"] = b_[[f"{c}_p95", f"{c}_median"]].min(axis=1)
                b_["anteil_gleich_dominant"] = rng.uniform(0.8, 1.0, size=len(mem_)).round(3)
                b_.drop(columns=list(ohne)).to_csv(o_ / "monte_carlo_baender.csv", index=False)
                return mem_.set_index("topic"), b_.set_index("topic")
            roh_b = {(f_, n_): baender(f_, n_) for f_, n_ in (("demo", 3), ("demo", 4), ("zwei", 1))}

            def staerkste(feld_, nr_, topic_):
                m_ = roh_b[(feld_, nr_)][0].loc[topic_]
                return max(spalte_k, key=lambda k_: float(m_[spalte_k[k_]]))
            wahl = [("demo", 3, a3), ("demo", 3, kein_ws), ("demo", 4, a4), ("demo", 4, b4), ("zwei", 1, z1), ("zwei", 1, 3)]
            pd.DataFrame([(f_, n_, t_, staerkste(f_, n_, t_), 1) for f_, n_, t_ in wahl] + [("demo", 3, ws_je[("demo", 3)][1], "Weak Signal", 0)],
                         columns=["feld", "phase", "topic", "konfiguration", "belastbar"]).to_csv(tmp / "je_topic_alle.csv", index=False)
            alle_b = pf.lade_belastbare(tmp / "je_topic_alle.csv", konfiguration=None)
            ok(alle_b["belastbar"] == 6 and alle_b["konfiguration"] is None and alle_b["konfig"][("zwei", 1, 3)] == staerkste("zwei", 1, 3)
               and pf.lade_belastbare(tmp / "je_topic_alle.csv")["belastbar"] == sum(1 for f_, n_, t_ in wahl if staerkste(f_, n_, t_) == "Weak Signal"),
               "F11 lade_belastbare ohne Auswahl einer Konfiguration: alle belastbaren Topics mit ihrer Konfiguration; die Voreinstellung bleibt Weak Signal")
            wb = pf.figB1_membership_bands(alle_b, tabelle, tmp / "daten", tmp / "abb11")
            gut = wb["gezeigt"] == 6 and [(t["feld"], t["phase"]) for t in wb["topics"]] == [("demo", 3)] * 2 + [("demo", 4)] * 2 + [("zwei", 1)] * 2
            aussen, kleinster = 0, 100.0
            for t in wb["topics"]:
                mem_, b_ = roh_b[(t["feld"], t["phase"])]
                w_ = sorted(float(mem_.loc[t["topic"], c]) for c in spalte_k.values())
                gut &= t["konfiguration"] == staerkste(t["feld"], t["phase"], t["topic"]) and abs(t["margin"] - (w_[-1] - w_[-2])) < 1e-12
                gut &= abs(t["gleich"] - 100.0 * float(b_.loc[t["topic"], "anteil_gleich_dominant"])) < 1e-9
                for k_, c in spalte_k.items():
                    gut &= abs(t["lauf"][k_] - float(mem_.loc[t["topic"], c])) < 1e-12 and np.allclose(t["band"][k_], [float(b_.loc[t["topic"], f"{c}_{x_}"]) for x_ in ("p5", "median", "p95")])
                    aussen += not (float(b_.loc[t["topic"], f"{c}_p5"]) - 1e-9 <= float(mem_.loc[t["topic"], c]) <= float(b_.loc[t["topic"], f"{c}_p95"]) + 1e-9)
                kleinster = min(kleinster, 100.0 * float(b_.loc[t["topic"], "anteil_gleich_dominant"]))
            reihen = [[(list(spalte_k).index(t["konfiguration"]), -t["margin"]) for t in wb["topics"] if (t["feld"], t["phase"]) == fp] for fp in (("demo", 3), ("demo", 4), ("zwei", 1))]
            tb = texte["FigB1_membership_bands"]
            ok(gut and wb["hauptlauf_ausserhalb_des_bands"] == aussen and abs(wb["kleinster_anteil_gleich"] - kleinster) < 1e-9 and all(r_ == sorted(r_) for r_ in reihen),
               "F11 FigB1 gibt je Topic Konfiguration, Margin, Hauptlauf, Band und Anteil gleicher Konfiguration zurueck wie in den Dateien, je Fenster nach Konfiguration und Margin")
            ok("QC, 2008 to 2017" in tb and "zwei, 2001 to 2026" in tb and f"T{kein_ws}" in tb and {"Weak Signal", "Emergent", "Trend", "Settled", "Membership"} <= set(tb)
               and (tmp / "abb11" / "FigB1_membership_bands.pdf").is_file(), "F11 FigB1: Fenster als Koepfe, je Konfiguration ein Feld, Zeilen mit der Nummer des Topics")
            falsche = next(k_ for k_ in spalte_k if k_ != staerkste("demo", 3, a3))
            pd.DataFrame([("demo", 3, a3, falsche, 1)], columns=["feld", "phase", "topic", "konfiguration", "belastbar"]).to_csv(tmp / "falsch_b.csv", index=False)
            try:
                pf.figB1_membership_bands(pf.lade_belastbare(tmp / "falsch_b.csv", konfiguration=None), tabelle, tmp / "daten", tmp / "abb11")
                ok(False, "F11 eine Konfiguration, die dem Hauptlauf widerspricht, wird abgelehnt")
            except AssertionError as e:
                ok("in der Tabelle der belastbaren Topics" in str(e), "F11 eine Konfiguration, die dem Hauptlauf widerspricht, wird abgelehnt")
            baender("zwei", 1, ohne=("m_trend_p95", "anteil_gleich_dominant"))
            try:
                pf.figB1_membership_bands(alle_b, tabelle, tmp / "daten", tmp / "abb11")
                ok(False, "F11 fehlende Spalten in monte_carlo_baender.csv werden abgelehnt")
            except AssertionError as e:
                ok("Spalten fehlen: ['m_trend_p95', 'anteil_gleich_dominant']" in str(e), "F11 fehlende Spalten in monte_carlo_baender.csv werden abgelehnt")
            roh_b[("zwei", 1)] = baender("zwei", 1)

            # ---- F12: Nullmodelle
            klassen_k = ["m_ws", "m_trend", "m_ec", "m_latent"]

            def null_tabellen(feld_, fenster_, ohne_modell=None, falsche_spanne=False, ohne_spalte=None):
                """fenster_: Liste (nr, topics, {mass: (beobachtet, {modell: (mittel, lo, hi, p)})}, {klasse: (beobachtet, {modell: (mittel, lo, hi, p, holm, aussen)})})."""
                o_ = tmp / "daten" / f"lauf_{feld_}" / "prior"
                zz, za = [], []
                for nr_, n_, masse_, anteile_ in fenster_:
                    for modell_ in ("independent", "block"):
                        if modell_ == ohne_modell:
                            continue
                        zeile = {"phase": nr_, "model": modell_, "reps": 1000, "n_topics": n_}
                        for mass_, p_ in (("share_clear", "p_share_clear"), ("mean_within_dim_r", "p_within_dim_r"), ("r_ws_ec", "p_r_ws_ec")):
                            beob_, je_ = masse_[mass_]
                            mi_, lo_, hi_, pw_ = je_[modell_]
                            if falsche_spanne and mass_ == "r_ws_ec":
                                lo_, hi_ = hi_, lo_
                            zeile.update({f"real_{mass_}": beob_, f"null_{mass_}_mean": mi_, f"null_{mass_}_p2.5": lo_, f"null_{mass_}_p97.5": hi_, p_: pw_})
                        zz.append(zeile)
                        for kl_ in klassen_k:
                            beob_, je_ = anteile_[kl_]
                            mi_, lo_, hi_, pw_, holm_, aussen_ = je_[modell_]
                            za.append({"phase": nr_, "model": modell_, "klasse": kl_, "real": beob_, "null_mean": mi_, "null_p2_5": lo_, "null_p97_5": hi_, "p_two_sided": pw_,
                                       "outside_95": aussen_, "reps": 1000, "n_topics": n_, "p_holm": holm_})
                z_ = pd.DataFrame(zz)
                if ohne_spalte:
                    z_ = z_.drop(columns=[ohne_spalte])
                z_.to_csv(o_ / "nullmodel_summary_both_phases.csv", index=False)
                pd.DataFrame(za).to_csv(o_ / "klassenanteile_null.csv", index=False)

            def masse_bsp(klar, dim, ws_ec):
                return {"share_clear": (klar, {"independent": (0.50, 0.43, 0.58, 0.97), "block": (0.51, 0.44, 0.57, 0.98)}),
                        "mean_within_dim_r": (dim, {"independent": (0.07, 0.05, 0.09, 0.001), "block": (dim, dim, dim, 0.9)}),
                        "r_ws_ec": (ws_ec, {"independent": (0.14, -0.02, 0.29, 0.001), "block": (0.22, 0.07, 0.36, 0.001)})}

            def anteile_bsp(ws, tr, ec, la, aussen_ws):
                je = lambda mi, lo, hi, p_, holm, aussen: {"independent": (mi, lo, hi, p_, holm, aussen), "block": (mi + 0.01, lo + 0.01, hi + 0.01, p_, holm, aussen)}  # noqa: E731
                return {"m_ws": (ws, je(0.34, 0.29, 0.40, 0.03, 0.2, aussen_ws)), "m_trend": (tr, je(0.26, 0.20, 0.31, 0.4, 1.0, False)),
                        "m_ec": (ec, je(0.16, 0.10, 0.21, 0.5, 1.0, False)), "m_latent": (la, je(0.24, 0.19, 0.29, 0.6, 1.0, False))}
            demo_f = [(1, 18, masse_bsp(0.40, 0.36, 0.58), anteile_bsp(0.39, 0.22, 0.17, 0.22, False)), (2, 40, masse_bsp(0.45, 0.27, 0.48), anteile_bsp(0.30, 0.25, 0.20, 0.25, False)),
                      (3, 50, masse_bsp(0.44, 0.33, 0.62), anteile_bsp(0.26, 0.24, 0.20, 0.30, True)), (4, 70, masse_bsp(0.60, 0.27, 0.10), anteile_bsp(0.24, 0.26, 0.20, 0.30, True))]
            zwei_f = [(1, 40, masse_bsp(0.52, 0.27, 0.23), anteile_bsp(0.35, 0.25, 0.15, 0.25, False))]
            null_tabellen("demo", demo_f); null_tabellen("zwei", zwei_f)
            nm = pf.lade_nullmodell(["demo", "zwei"], tabelle, tmp / "daten")
            ok([(e["feld"], e["nr"], e["kurz"], e["topics"], e["replikate"]) for e in nm] == [("demo", 1, "QC", 18, 1000), ("demo", 2, "QC", 40, 1000), ("demo", 3, "QC", 50, 1000),
                                                                                           ("demo", 4, "QC", 70, 1000), ("zwei", 1, "zwei", 40, 1000)]
               and nm[2]["block"]["r_ws_ec"] == {"beobachtet": 0.62, "mittel": 0.22, "spanne": [0.07, 0.36], "p": 0.001}
               and nm[3]["independent"]["anteile"]["Weak Signal"] == {"beobachtet": 0.24, "mittel": 0.34, "spanne": [0.29, 0.40], "p": 0.03, "p_holm": 0.2, "ausserhalb": True}
               and nm[4]["block"]["anteile"]["Emergent"]["mittel"] == 0.17 and nm[0]["jahre"] == (1991, 2002),
               "F12 lade_nullmodell: je Fenster beide Nullmodelle mit Strukturmassen und Anteilen der Konfigurationen, Namen der Konfigurationen statt der Spalten")
            wn = pf.figN1_null_model(nm, tmp / "abb12")
            tn = texte["FigN1_null_model_structure"]
            ok(wn["replikate"] == 1000 and wn["fenster"]["demo-3"]["independent"]["r_ws_ec"]["ueber_der_spanne"] and not wn["fenster"]["demo-4"]["independent"]["r_ws_ec"]["ueber_der_spanne"]
               and wn["fenster"]["demo-1"]["block"]["share_clear"]["unter_der_spanne"] and wn["fenster"]["demo-4"]["block"]["share_clear"]["ueber_der_spanne"]
               and not wn["fenster"]["zwei-1"]["independent"]["share_clear"]["unter_der_spanne"] and wn["fenster"]["zwei-1"]["independent"]["mean_within_dim_r"]["ueber_der_spanne"]
               and "QC, 1991 to 2002\n18 topics" in tn and "zwei, 2001 to 2026\n40 topics" in tn and "Bars: central 95% of 1,000 replicates, tick: mean" in tn
               and (tmp / "abb12" / "FigN1_null_model_structure.pdf").is_file(),
               "F12 FigN1: Werte je Fenster und Nullmodell, Lage zur Spanne, Zeilen mit Jahren und Topics, Zahl der Replikate in der Legende")
            wn2 = pf.figN2_configuration_shares_null(nm, tmp / "abb12")
            tn2 = texte["FigN2_configuration_shares_null"]
            ok(wn2["ausserhalb"] == {"independent": 2, "block": 2} and wn2["fenster"]["demo-3"]["independent"]["Weak Signal"]["ausserhalb"]
               and np.allclose(wn2["fenster"]["zwei-1"]["block"]["Trend"]["spanne"], [0.21, 0.32]) and {"Weak Signal", "Emergent", "Trend", "Settled"} <= set(tn2)
               and tn2.count("Share of topics (%)") == 4 and (tmp / "abb12" / "FigN2_configuration_shares_null.pdf").is_file(),
               "F12 FigN2: Anteile je Fenster, Konfiguration und Nullmodell, Zaehlung der Anteile ausserhalb der mittleren 95 Prozent")
            koepfe_ = [[t_.get_text() for t_ in ax_t] for ax_t in kopftexte["FigN2_configuration_shares_null"]]
            ok(all([x_ for x_, _ in sorted(rauten["FigN2_configuration_shares_null"][j_], key=lambda v_: v_[1])] == [round(100 * a_[1][sp_][0], 6) for a_ in [(f_[1], f_[3]) for f_ in demo_f + zwei_f]]
                   and name_ in koepfe_[j_] for j_, (sp_, name_) in enumerate((("m_ws", "Weak Signal"), ("m_ec", "Emergent"), ("m_trend", "Trend"), ("m_latent", "Settled")))),
               "F12 FigN2: in jedem Feld stehen die beobachteten Anteile der Konfiguration, die darueber steht, Zeile fuer Zeile")
            ok(all(waagrecht["FigN2_configuration_shares_null"][j_] == sorted((i_, round(100 * f_[3][sp_][1][m_][1], 4), round(100 * f_[3][sp_][1][m_][2], 4)) for i_, f_ in enumerate(demo_f + zwei_f) for m_ in ("independent", "block"))
                   for j_, sp_ in enumerate(("m_ws", "m_ec", "m_trend", "m_latent"))),
               "F12 FigN2: dahinter die mittleren 95 Prozent beider Nullmodelle fuer dieselbe Konfiguration und Zeile")
            for name_, kw_, grund_ in (("ein fehlendes Nullmodell", {"ohne_modell": "block"}, "erwartet je eine Zeile fuer independent und block"),
                                       ("eine Spanne in falscher Reihenfolge", {"falsche_spanne": True}, "Spanne in falscher Reihenfolge (r_ws_ec)"),
                                       ("eine fehlende Spalte", {"ohne_spalte": "null_share_clear_p97.5"}, "Spalten fehlen: ['null_share_clear_p97.5']")):
                null_tabellen("zwei", zwei_f, **kw_)
                try:
                    pf.lade_nullmodell(["zwei"], tabelle, tmp / "daten")
                    ok(False, f"F12 {name_} wird abgelehnt")
                except AssertionError as e:
                    ok(grund_ in str(e), f"F12 {name_} wird abgelehnt")
            null_tabellen("zwei", zwei_f)
            # ---- F17 mit den Tabellen der Nullmodelle: letzte Zeile im oberen Feld
            gruppe20 = pf.lade_gruppe("demo:3,demo:4,zwei:1", tabelle, tmp / "daten")
            je17 = {1: (0.31, 0.33), 2: (0.36, 0.38), 3: (0.47, 0.49), 4: (0.54, 0.52)}
            demo17 = json.loads(json.dumps(demo_f))
            for z_ in demo17:
                for m_, v_ in zip(("independent", "block"), je17[z_[0]]):
                    z_[2]["share_clear"][1][m_][0] = v_
            null_tabellen("demo", demo17)
            with contextlib.redirect_stdout(io.StringIO()):
                w17n = pf.figM_manuskript_ueber_felder(gruppe20, tmp / "abb17n", nur=("Fig2N",))["margin_und_rauschen"]
            t17n = [t_ for t_ in texte["Fig2_margin_and_noise"] if t_.startswith("$n$ = ")]
            ok([t_.split("\n")[-1] for t_ in t17n] == ["(null models: 47 to 49%)", "(null models: 52 to 54%)", "(null models: 50 to 51%)"]
               and all(np.allclose(w_["zufall"], v_) for w_, v_ in zip(w17n.values(), ([47.0, 49.0], [52.0, 54.0], [50.0, 51.0]))),
               "F17 Fig2N mit den Tabellen der Nullmodelle: die letzte Zeile nennt den mittleren Anteil ab 0.10 unter beiden Modellen, je Fenster aus seiner Phase")
            null_tabellen("demo", demo_f)
            gleich17 = json.loads(json.dumps(zwei_f)); gleich17[0][2]["share_clear"][1]["block"][0] = 0.504
            null_tabellen("zwei", gleich17)
            with contextlib.redirect_stdout(io.StringIO()):
                pf.figM_manuskript_ueber_felder(pf.lade_gruppe("zwei:1", tabelle, tmp / "daten"), tmp / "abb17n", nur=("Fig2N",))
            ok(any(t_.endswith("\n(null models: 50%)") for t_ in texte["Fig2_margin_and_noise"]), "F17 Fig2N: runden beide Modelle auf dieselbe Zahl, steht sie einmal")
            null_tabellen("zwei", zwei_f)
            # ---- F20: FigC1 mit anderen Einstellungen und verschobenen Grenzen
            gv_tabelle("zwei", [(-1, 1, 40, 30, 0.75, 27, 0.90, 20, 0.67, 0.72, 0.79, 0.78, 0.84, 0.92), (1, 1, 40, 28, 0.70, 21, 0.75, 20, 0.67, 0.72, 0.79, 0.78, 0.84, 0.92)])
            gv20 = pf.lade_grenzverschiebung(tmp / "grenze", ["demo", "zwei"], tabelle)
            anteil20 = {}

            def einstellungen(feld_, nr_, ohne=None, kontrolle=1.0):
                reihen_ = [(p_, w_, "yes" if w_ == e_ else "no", kontrolle if w_ == e_ else round(float(rng.uniform(0.3, 0.95)), 4))
                           for p_, e_, ws_ in (("hdbscan_min_cluster_size", 25, (15, 20, 25, 30, 40)), ("bertopic_min_topic_size", 0, (30, 40, 50)), ("umap_n_neighbors", 15, (10, 15, 30)), ("hdbscan_min_samples", 8, (5, 8, 12))) for w_ in ws_]
                anteil20[(feld_, nr_)] = {(p_, w_): a_ for p_, w_, _, a_ in reihen_}
                pd.DataFrame([r_ for r_ in reihen_ if (r_[0], r_[1]) != ohne], columns=["param", "value", "control", "share_topics_recovered"]).to_csv(
                    tmp / "daten" / f"lauf_{feld_}" / "prior" / f"output_phase{nr_}" / "sensitivity_parameter_hparam.csv", index=False)
            for fn_ in (("demo", 3), ("demo", 4), ("zwei", 1)):
                einstellungen(*fn_)
            ein20 = pf.lade_einstellungen(gruppe20, gv20)
            gut = [(e_["feld"], e_["nr"], tuple(e_["jahre"]), e_["topics"]) for e_ in ein20] == [("demo", 3, (2008, 2017), 50), ("demo", 4, (2018, 2026), 70), ("zwei", 1, (2001, 2026), 40)]
            soll20 = {}
            for e_, g_ in zip(ein20, (gv20[0], gv20[1], gv20[2])):
                a_ = anteil20[(e_["feld"], e_["nr"])]
                soll20[(e_["feld"], e_["nr"])] = ([[a_[("hdbscan_min_cluster_size", 15)], a_[("hdbscan_min_cluster_size", 20)]], [a_[("hdbscan_min_samples", 5)]], [a_[("umap_n_neighbors", 10)]], [g_["wieder"]["frueher"] / 100]],
                                                  [[a_[("hdbscan_min_cluster_size", 30)], a_[("hdbscan_min_cluster_size", 40)]], [a_[("hdbscan_min_samples", 12)]], [a_[("umap_n_neighbors", 30)]], [g_["wieder"]["spaeter"] / 100]])
                for seite_, soll_ in zip(("links", "rechts"), soll20[(e_["feld"], e_["nr"])]):
                    gut &= all(np.allclose(list(r_[seite_].values()), [100 * x_ for x_ in s_]) for r_, s_ in zip(e_["reihen"], soll_))
                gut &= e_["startwerte"] == g_["wieder"]["spanne"]
            ok(gut, "F20 lade_einstellungen: je Fenster die Anteile unter anderen Einstellungen und bei verschobenen Grenzen in Prozent, dazu die Spanne der Clusterungen")
            wk20 = [dict(e_) for e_ in wk]
            for e_ in wk20:
                for g_ in gv20:
                    if (e_["feld"], e_["nr"]) == (g_["feld"], g_["nr"]):
                        e_["wieder"] = tuple(g_["wieder"]["spanne"])
            bild20 = {}
            fang_ = rp.save

            def fang20(fig, name, *a, **k):
                bild20[name] = [{"xlim": ax.get_xlim(), "marken": [(c_.get_paths()[0].vertices[:, 0].min() < -abs(c_.get_paths()[0].vertices[:, 0].max()) + 1e-9, bool(np.allclose(c_.get_facecolor()[0][:3], 1.0)),
                                                                    [tuple(np.round(o_, 6)) for o_ in c_.get_offsets()]) for c_ in ax.collections],
                                 "baender": [tuple(np.round(p_.get_window_extent().transformed(ax.transData.inverted()).intervalx, 4)) for p_ in ax.patches],
                                 "senkrecht": [round(float(l_.get_xdata()[0]), 6) for l_ in ax.lines if len(set(l_.get_xdata())) == 1],
                                 "zeilen": [t_.get_text() for t_ in ax.get_yticklabels()], "lagen": [round(float(y_), 6) for y_ in ax.get_yticks()]} for ax in fig.axes]
                return fang_(fig, name, *a, **k)
            rp.save = fang20
            rp.LAYOUT = "melden"
            rp.LAYOUT_BEFUNDE.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                w20 = pf.figC1_stability_and_settings(wk20, ein20, tmp / "abb20")
            befunde20 = {k_: v_ for k_, v_ in rp.LAYOUT_BEFUNDE.items() if v_}
            rp.LAYOUT = "aus"
            rp.save = fang_
            b20, t20 = bild20["FigC1_stability_and_settings"], texte["FigC1_stability_and_settings"]
            gut = len(b20) == 4
            for ax_, (fn_, (li_, re_)), g_ in zip(b20[1:], soll20.items(), gv20):
                gezeichnet = {weiss_: sorted((round(o_[0], 4), int(np.floor(o_[1] + 0.5))) for _, w_, os_ in ax_["marken"] if w_ == weiss_ for o_ in os_) for weiss_ in (False, True)}
                gut &= gezeichnet[False] == sorted((round(100 * x_, 4), i_) for i_, z_ in enumerate(li_) for x_ in z_) and gezeichnet[True] == sorted((round(100 * x_, 4), i_) for i_, z_ in enumerate(re_) for x_ in z_)
                gut &= any(np.allclose(p_, (g_["wieder"]["spanne"][0], g_["wieder"]["spanne"][2]), atol=0.01) for p_ in ax_["baender"]) and any(abs(x_ - g_["wieder"]["spanne"][1]) < 1e-6 for x_ in ax_["senkrecht"])
            ok(gut, "F20 FigC1: je grossem Fenster stehen gefuellte Dreiecke bei den kleineren Werten, offene bei den groesseren, dahinter Spanne und Median der Clusterungen")
            ok(b20[1]["zeilen"] == ["Minimum cluster size\n15, 20 | 30, 40", "Minimum samples\n5 | 12", "Neighbours in the reduction\n10 | 30", "Phase boundaries, one year\nearlier | later"]
               and all(b_["lagen"] == [0.0, 1.0, 2.0, 3.0] for b_ in b20[1:]) and b20[2]["zeilen"] == [""] * 4 and all(x_ in t20 for x_ in ("Other random seeds", "QC, 2008 to 2017", "QC, 2018 to 2026", "zwei, 2001 to 2026", "Topics of the main analysis that recur (%)", "(A) Marks: median. Bars: range\nof the 20 clusterings."))
               and not befunde20 and (tmp / "abb20" / "FigC1_stability_and_settings.pdf").is_file() and w20["einstellungen"]["demo-3"]["umap_n_neighbors"] == {"10": 100 * anteil20[("demo", 3)][("umap_n_neighbors", 10)], "30": 100 * anteil20[("demo", 3)][("umap_n_neighbors", 30)]},
               "F20 FigC1: Einstellungen und Fenster beschriftet, gezeichnete Zahlen zurueckgegeben, kein Befund im Layout" + (f": {befunde20}" if befunde20 else ""))
            for was_, tun_, grund in (("eine fehlende Einstellung", lambda: einstellungen("demo", 3, ohne=("umap_n_neighbors", 30)), "erwartet eine Zeile fuer umap_n_neighbors = 30"),
                                      ("eine Kontrollzeile, die nicht den Hauptlauf trifft", lambda: einstellungen("demo", 3, kontrolle=0.98), "ist nicht die Einstellung des Hauptlaufs")):
                tun_()
                try:
                    pf.lade_einstellungen(gruppe20, gv20)
                    ok(False, f"F20 {was_} wird abgelehnt")
                except AssertionError as e:
                    ok(grund in str(e), f"F20 {was_} wird abgelehnt")
            einstellungen("demo", 3)
            for was_, tun_, grund in (("ein Fenster ohne Ergebnisse der verschobenen Grenzen", lambda: pf.lade_einstellungen(gruppe20, gv20[:2]), "keine Ergebnisse der verschobenen Grenzen"),
                                      ("eine andere Spanne der Clusterungen in den zwei Dateien", lambda: pf.figC1_stability_and_settings(wk, ein20, tmp / "abb20x"), "Spanne der Clusterungen in den Dateien verschieden")):
                try:
                    tun_()
                    ok(False, f"F20 {was_} wird abgelehnt")
                except AssertionError as e:
                    ok(grund in str(e), f"F20 {was_} wird abgelehnt")
            plt.close("all")
            pd.DataFrame([("demo", 3, a3, 1)], columns=["feld", "phase", "topic", "belastbar"]).to_csv(tmp / "spalte.csv", index=False)
            try:
                pf.lade_belastbare(tmp / "spalte.csv")
                ok(False, "F9 eine Tabelle ohne die Spalte der Konfiguration wird abgelehnt")
            except AssertionError as e:
                ok("konfiguration" in str(e), "F9 eine Tabelle ohne die Spalte der Konfiguration wird abgelehnt")
            for falsch, grund in (("demo:1,demo:2,demo:3,demo:4", "ein bis drei Fenster"), ("demo:9", "keine Phase 9"), ("fehlt:1", "erwartet <Feld")):
                try:
                    pf.lade_gruppe(falsch, tabelle, tmp / "daten")
                    ok(False, f"F8 Gruppe {falsch} wird abgelehnt")
                except AssertionError as e:
                    ok(grund in str(e), f"F8 Gruppe {falsch} wird abgelehnt")
            # F14: alle Abbildungen mit Reihen ohne Konfiguration, einmal mit den Farben beider Felder, einmal ohne die der erfundenen
            farben.clear()
            fenster_farbe = pf.lade_gruppe("demo:3,demo:4,zwei:1", tabelle, tmp / "daten")
            with contextlib.redirect_stdout(io.StringIO()):
                pf.figT1_transitions(ueb, tmp / "abb_farbe", tabelle)
                pf.figT1_transitions(uz, tmp / "abb_farbe", tabelle, zufall=True)
                pf.figW1_corpora_windows(pw, pf.lade_fenster(["demo", "zwei"], tabelle), tmp / "abb_farbe")
                pf.figW2_phase_selection(pw, tmp / "abb_farbe")
                pf.figC1_stability(wk, tmp / "abb_farbe")
                pf.figC1_stability_and_settings(wk20, ein20, tmp / "abb_farbe")
                pf.figG1_boundary_shift(gv, tmp / "abb_farbe")
                pf.figN1_null_model(nm, tmp / "abb_farbe")
                pf.figN2_configuration_shares_null(nm, tmp / "abb_farbe")
                pf.figM_manuskript_ueber_felder(fenster_farbe, tmp / "abb_farbe", nur=("Fig2", "Fig2N", "Fig3", "Fig5", "FigA3", "FigA10", "FigA11"))
                farben_felder = dict(farben)
                rp.FIELD_COLOR.clear(); rp.FIELD_COLOR.update(eigene_farben)
                farben.clear()
                pf.figW1_corpora_windows(pw, pf.lade_fenster(["demo", "zwei"], tabelle), tmp / "abb_ohne")
                pf.figM_manuskript_ueber_felder(fenster_farbe, tmp / "abb_ohne", nur=("Fig2",))
                farben_ohne = dict(farben)
        finally:
            rp.save = echt
            rp.FIELD_COLOR.clear(); rp.FIELD_COLOR.update(eigene_farben)
        pdfs = sorted(tmp.rglob("*.pdf"))
        mit_bild = [str(p_.relative_to(tmp)) for p_ in pdfs if rp.rasterbilder_im_pdf(p_)]
        # ---- F14: Farben der Felder, je Achse genau die erwarteten Toene (Eintrag -1: die Legenden)
        T, S = rp.feld_farbe, rp.feld_stufen
        beide = lambda *rollen_: {T(k_, r_) for k_ in ("QC", "PIC") for r_ in rollen_}  # noqa: E731
        toene = beide(*rp.ROLLEN) | set(S("QC")) | set(S("PIC"))
        ohne_felder = lambda menge: not menge & toene  # noqa: E731
        t1_, w1_, w2_, c1_, g1_, n1_ = ("FigT1_transitions_across_clusterings", "FigW1_corpora_and_windows", "FigW2_phase_selection", "FigC1_stability_across_clusterings",
                                        "FigG1_boundary_shift", "FigN1_null_model_structure")
        t2_, n2_, c2_ = "FigT1_transitions_and_expectation", "Fig2_margin_and_noise", "FigC1_stability_and_settings"
        a3_, a10_, a11_ = "FigA3_scree_parallel_analysis", "FigA10_topic_quality_boxplots", "FigA11_perturbation_flip_by_margin_class"
        erwartet = {(t1_, 0): {T("QC"), rp.TEXT}, (t1_, -1): {T("QC"), rp.TEXT}, (t2_, 0): {T("QC"), rp.TEXT}, (t2_, -1): {T("QC"), rp.TEXT}, (w1_, 0): {T("QC")}, (w1_, 1): {T("PIC")}, (w2_, 0): {T("QC"), rp.TEXT}, (w2_, 1): {T("PIC"), rp.TEXT},
                    (w2_, 2): {T("QC", "spanne"), rp.TEXT}, (w2_, 3): {T("PIC", "spanne"), rp.TEXT}, (w2_, -1): beide("marke", "spanne") | {rp.TEXT},
                    (c1_, 0): beide("marke", "spanne", "hell"), (c1_, -1): beide("marke", "spanne", "hell") | {rp.TEXT},
                    (c2_, 0): beide("marke", "spanne", "hell"), (c2_, 1): {T("QC"), T("QC", "spanne"), rp.TEXT}, (c2_, 2): {T("QC"), T("QC", "spanne"), rp.TEXT}, (c2_, 3): {T("PIC"), T("PIC", "spanne"), rp.TEXT},
                    (c2_, -1): beide("marke", "spanne", "hell") | {rp.TEXT},
                    (g1_, 0): beide("marke", "spanne") | {rp.TEXT}, (g1_, 1): beide("marke", "spanne") | {rp.TEXT}, (g1_, -1): beide("marke", "spanne") | {rp.TEXT},
                    **{(n1_, i_): beide("marke") for i_ in (0, 1, 2, -1)}, (a10_, 0): beide("marke", "hell"), (a10_, 1): beide("marke", "hell"),
                    (a3_, -1): beide("marke", "hell"), (a11_, -1): set(S("QC")) | set(S("PIC"))}
        for i_, k_ in enumerate(("QC", "QC", "PIC")):
            erwartet.update({("Fig2_margin_distribution", i_): {T(k_, "flaeche")}, ("Fig5_perturbation_flip_vs_margin", i_): {T(k_)}, (n2_, i_): {T(k_, "flaeche")}, (n2_, i_ + 3): {T(k_)}, (a3_, i_): {T(k_), T(k_, "hell")}, (a11_, i_): set(S(k_))})
        falsch, achsen_ohne = [], 0
        for name_, achsen_ in farben_felder.items():
            for i_, menge_ in enumerate(achsen_):
                j_ = -1 if i_ == len(achsen_) - 1 else i_
                soll_ = erwartet.get((name_, j_), set())
                achsen_ohne += not soll_
                if not soll_ <= menge_ or (menge_ & toene) - soll_ or ((name_, j_) in ((c1_, 0), (g1_, 0), (g1_, 1)) and pf.SPANNE_GRAU in menge_):
                    falsch.append((name_.split("_")[0], j_))
        ok(set(n_ for n_, _ in erwartet) <= set(farben_felder) and len(farben_felder) == 16 and achsen_ohne >= 16 and not falsch,
           f"F14 in {len(farben_felder)} Abbildungen traegt jedes Feld seine Farbe ({len(erwartet)} Achsen und Legenden), {achsen_ohne} uebrige sind ohne Feldfarbe; der Hauptlauf bleibt schwarz"
           + (f": {falsch}" if falsch else ""))
        ok(all(ohne_felder(m_) for m_ in farben_ohne["FigW1_corpora_and_windows"]) and rp.NEUTRAL_MARK in farben_ohne["FigW1_corpora_and_windows"][0]
           and all(ohne_felder(m_) for m_ in farben_ohne["Fig2_margin_distribution"][2:]) and rp.NEUTRAL_FILL in farben_ohne["Fig2_margin_distribution"][2]
           and farben_ohne["Fig2_margin_distribution"][0] & toene == {T("QC", "flaeche")} and rp.FIELD_COLOR == eigene_farben,
           "F14 ein Feld ohne eigene Farbe wird grau gezeichnet, neben einem Feld mit Farbe")
        ok(len(pdfs) >= 30 and not mit_bild, f"F13 in keinem der {len(pdfs)} PDF der gezeichneten Abbildungen steht ein Rasterbild" + (f": {mit_bild[:4]}" if mit_bild else ""))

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
        # mit Matrizen und Namen kommen zwei Fassungen dazu, die ohne bleiben daneben
        schreibe19(namen19.items())
        r8 = subprocess.run(aufruf[:-1] + [str(tmp / "abb9c"), "--only", "FigT1,FigA8", "--matrizen", str(tmp / "uebergaenge.json"), "--belastbar", str(tmp / "je_topic.csv"),
                                           "--namen", str(tmp / "namen.csv")], capture_output=True, text=True, cwd=str(HIER))
        w8_ = json.loads((tmp / "abb9c" / "werte.json").read_text()) if (tmp / "abb9c" / "werte.json").is_file() else {}
        ok(r8.returncode == 0 and sorted(w8_) == ["FigA8", "FigA8_namen", "FigT1", "FigT1_zufall"] and sorted(p_.stem for p_ in (tmp / "abb9c").glob("*.pdf"))
           == ["FigA8_robust_weak_signal_profiles", "FigA8_robust_weak_signals_named", "FigT1_transitions_across_clusterings", "FigT1_transitions_and_expectation"],
           "F6 mit --matrizen und --namen: FigT1 und FigA8 je in zwei Fassungen" + ("" if r8.returncode == 0 else " | " + r8.stderr[-300:] + r8.stdout[-300:]))
        # mit Gruppe und Ergebnissen der verschobenen Grenzen kommt FigC1 in der Fassung des Papers dazu
        roh20 = json.loads((tmp / "wiederkehr.json").read_text(encoding="utf-8"))
        for e_ in roh20:
            for g_ in gv20:
                if (e_["feld"], e_["phase"]) == (g_["feld"], g_["nr"]):
                    e_["wieder_entstanden"] = [x_ / 100.0 for x_ in g_["wieder"]["spanne"]]
        (tmp / "wiederkehr20.json").write_text(json.dumps(roh20), encoding="utf-8")
        r9 = subprocess.run(aufruf[:-1] + [str(tmp / "abb9d"), "--only", "FigC1", "--wiederkehr", str(tmp / "wiederkehr20.json"), "--grenze", str(tmp / "grenze")], capture_output=True, text=True, cwd=str(HIER))
        w9_ = json.loads((tmp / "abb9d" / "werte.json").read_text()) if (tmp / "abb9d" / "werte.json").is_file() else {}
        ok(r9.returncode == 0 and sorted(w9_) == ["FigC1", "FigC1_einstellungen"] and sorted(p_.stem for p_ in (tmp / "abb9d").glob("*.pdf")) == ["FigC1_stability_across_clusterings", "FigC1_stability_and_settings"],
           "F6 mit --grenze und --gruppe: FigC1 in zwei Fassungen" + ("" if r9.returncode == 0 else " | " + r9.stderr[-300:] + r9.stdout[-300:]))
        # --only mit einem Namen, den das Skript nicht kennt (etwa Fig3 statt FigM): klare Meldung, Rueckgabe 1, kein Ordner
        r7 = subprocess.run(aufruf[:-1] + [str(tmp / "abb8"), "--only", "Fig3"], capture_output=True, text=True, cwd=str(HIER))
        ok(r7.returncode == 1 and "Keine Abbildung gewaehlt" in r7.stdout and "FigM zeichnet die Abbildungen des Manuskripts" in r7.stdout and not (tmp / "abb8").exists()
           and "Traceback" not in r7.stderr, "F6 --only ohne eine bekannte Abbildung: Meldung statt Abbruch beim Schreiben, Rueckgabe 1")

    # ---- F15: Worte des Papers in allen Abbildungen, die hier gezeichnet worden sind
    fremd = [(n_, t_) for n_, ts_ in sorted(alle_texte.items()) for t_ in sorted(ts_) if FREMD.search(t_)]
    ok(len(alle_texte) >= 12 and not fremd, f"F15 {len(alle_texte)} Abbildungen ohne Ausdruck, den das Paper nicht verwendet" + (f": {fremd[:4]}" if fremd else ""))
    ok(all(FREMD.search(x_) for x_ in ("Clusterings with other UMAP seeds", "Re-emerging topics", "topics that re-emerge", "43 Weak Signals", "Flip rate", "corpus baseline", "Main run (B)", "the control run", "Complement", "margin $\\Delta$", "95 % of"))
       and not any(FREMD.search(x_) for x_ in ("pre-emergence", "Settled", "Weak Signal topics", "Main analysis (B)", "Monte Carlo runs", "Mean $\\Delta m_{\\mathrm{ws}}$", "95% range", "Share (%)")), "F15 der Suchausdruck trifft die alten Worte und laesst die neuen stehen")

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
