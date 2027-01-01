"""paper_figures_felder.py

Abbildungen ueber Felder, Fenster und Clusterungen hinweg im Stil fuer Research Policy (rp_style.py). Die Abbildungen
je Paar benachbarter Phasen zeichnet paper_figures_rp.py; hier stehen die Abbildungen, die mehrere Fenster, beide
Felder oder mehrere Clusterungen zugleich zeigen. Gelesen werden nur Ergebnisdateien mit Zahlen:

  --uebergaenge  Tabelle je Clusterung aus uebergaenge_clusterungen.py (uebergaenge_clusterungen_<feld>.csv)
  --matrizen     dazu uebergaenge_clusterungen_<feld>.json aus demselben Lauf (Uebergangsmatrix je Clusterung), fuer die Erwartung
                 bei zufaelliger Paarung in Teil B von FigT1
  --phasenwahl   Ordner mit <feld>/phasenwahl_<feld>.json aus phasenschalter/phasenwahl.py (ab 1.2, mit Eichung)
  --wiederkehr   Zusammenfassung der Clusterungen je Fenster (wiederkehr_zusammenfassung.json): Spannen ueber die
                 Clusterungen als kleinster Wert, Median, groesster Wert
  --gruppe       Fenster aus der Phasentabelle, auch aus verschiedenen Feldern, etwa quantum:3,quantum:4,pic:1; dazu
                 --daten ORDNER (der Ordner, in dem die Ergebnisordner der Felder liegen; Standard: Pipeline-Ordner).
                 Gelesen werden je Fenster signal_memberships.csv, dimension_scores.csv, efa_summary.json und
                 efa_pattern_<k>f.csv
  --namen        Tabelle mit den Spalten feld, phase, topic, name: von Hand vergebene Namen der Topics, die FigA8 zeigt
  Phasentabelle  phasenschalter/phasen.json (Fenster und Publikationen der Felder)

Abbildungen (Auswahlnamen fuer --only):
  FigT1 transitions_across_clusterings   Uebergaenge zwischen benachbarten Fenstern: Hauptlauf, Clusterungen mit
                                         anderen Startwerten und zufaellige Paarung; Verbleib der Weak Signals. Mit
                                         --matrizen zusaetzlich transitions_and_expectation: auch Teil B zeigt Erwartung und
                                         Spanne bei zufaelliger Paarung, beide Teile haben dieselbe Skala (Haupttext)
  FigW1 corpora_and_windows              Publikationen je Jahr in beiden Feldern mit den Fenstern (Haupttext)
  FigW2 phase_selection                  Phasenwahl je Feld: Jahreswerte, angepasster Verlauf, Bruchjahre mit
                                         Intervallen, Wachstumsraten mit geeichten Intervallen (Supplement)
  FigC1 stability_across_clusterings     Stabilitaet bei neuer Clusterung je Fenster: Topics, die wieder entstehen,
                                         und Anteile der vier Konfigurationen im Hauptlauf und ueber die Clusterungen
  FigG1 boundary_shift                   Grenzen der Fenster um ein Jahr verschoben (aus --grenze): wieder entstandene Topics und
                                         gleiche Konfiguration je Fenster und Richtung gegen die Spanne der Clusterungen
  FigN1 null_model_structure             Struktur gegen zwei Nullmodelle je Fenster: Topics ausserhalb der Hybridzone, Korrelation
                                         der Indikatoren innerhalb einer Dimension, Korrelation von Weak Signal und Emergent (Supplement)
  FigN2 configuration_shares_null        Anteile der vier Konfigurationen gegen dieselben Nullmodelle (Supplement); beide mit --nullmodell
  FigB1 membership_bands                 Baender der Zugehoerigkeiten ueber die Monte-Carlo-Laeufe fuer die belastbaren Topics
                                         (aus --belastbar, mit --grenze die nach E9), je Topic eine Zeile (Supplement)
  FigA8 robust_weak_signal_profiles      Profile der belastbaren Weak Signals aller Fenster (aus --belastbar; mit --grenze nur
                                         die, die auch die um ein Jahr verschobene Grenze ueberstehen): Tabelle mit Farbe,
                                         je Topic die fuenf Dimensionsscores, Zugehoerigkeit und Margin. Mit --namen
                                         zusaetzlich robust_weak_signals_named: Namen statt Nummern (Haupttext)
  FigM  Abbildungen des Manuskripts fuer die ein bis drei Fenster aus --gruppe nebeneinander: mit --satz haupttext
                                         Fig2 bis Fig6 (Margin, Profile der Konfigurationen, Referenzkohaerenz,
                                         Kippwahrscheinlichkeit, Ladungen) und Fig2N (Margin und Kippwahrscheinlichkeit in
                                         einem Bild, Datei Fig2_margin_and_noise), mit --satz anhang FigA2 bis FigA11 (ohne
                                         FigA1 und FigA8, die Begriffe oder Zuordnungen der Topics lesen), mit --satz
                                         alle beide. Ein einzelnes Fenster (--gruppe pic:1) ergibt den Satz eines Felds
                                         mit nur einem Fenster. Gezeichnet von paper_figures_rp.py, mit den Namen der
                                         Fenster nach Feld und Jahren. Zielordner: <out>/gruppe_<fenster>

Jede Funktion gibt die gezeichneten Zahlen zurueck (fuer Tests und fuer die Pruefung gegen die Quellen).

Aufruf:  python3 paper_figures_felder.py --uebergaenge PFAD.csv [--matrizen PFAD.json] --phasenwahl ORDNER --wiederkehr PFAD.json
                                         [--gruppe quantum:3,quantum:4,pic:1 [--satz haupttext|anhang|alle] [--daten ORDNER]]
                                         [--belastbar wiederkehr_je_topic.csv [--grenze ORDNER] [--begriffe] [--namen PFAD.csv]]
                                         [--felder quantum,pic] [--only FigT1,FigW1] [--out figures_felder] [--layout aus|melden|streng]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))     # mit python -I steht der Ordner des Skripts nicht im Suchpfad

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

import rp_style as rp

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "figures_felder"
PHASENTABELLE = BASE_DIR / "phasenschalter" / "phasen.json"

FELD_KURZ = {"quantum": "QC", "pic": "PIC"}
FELD_LANG = {"quantum": "Quantum computing (QC)", "pic": "Photonic integrated circuits (PIC)"}
FELD_NAME = {"quantum": "Quantum computing", "pic": "Photonic integrated circuits"}
ZIEL = [("ws_to_ws", "Weak Signal"), ("ws_to_emergent", "Emergent"), ("ws_to_trend", "Trend"), ("ws_to_complement", "Complement")]
BAND_GRAU = "#e4e4e4"
SPANNE_GRAU = "#c9c9c9"            # Spanne einer Reihe ohne eigene Farbe (Legende zu den Konfigurationen)
URTEIL_AB = 50                     # Urteil nur fuer Paare, deren beide Fenster im Hauptlauf so viele Topics haben


# ------------------------------------------------------------------ Helfer
def tsd(x: float) -> str:
    """Ganze Zahl mit englischem Tausendertrennzeichen."""
    return f"{int(round(x)):,}"


def jahre_text(a: int, b: int) -> str:
    return f"{a} to {b}"


def schwarm(werte, nah: float, schritt: float, breite: float) -> np.ndarray:
    """Seitliche Versaetze fuer einen Punktschwarm, ohne Zufall: Punkte mit nahen Werten ruecken abwechselnd nach
    rechts und links. nah ist der Abstand der Werte, ab dem zwei Punkte einander beruehren, schritt der seitliche
    Abstand zweier Punkte, breite der groesste Versatz."""
    werte = np.asarray(werte, dtype=float)
    versatz = np.zeros(len(werte))
    kandidaten = [0.0] + [s * k * schritt for k in range(1, 60) for s in (1, -1)]
    gesetzt: list[int] = []
    for i in np.argsort(werte, kind="stable"):
        for c in kandidaten:
            if abs(c) > breite + 1e-12:
                continue
            if all(abs(werte[i] - werte[j]) >= nah or abs(c - versatz[j]) >= schritt * 0.999 for j in gesetzt):
                versatz[i] = c
                break
        gesetzt.append(int(i))
    return versatz


def minus(text: str) -> str:
    """Echtes Minuszeichen statt Bindestrich (wie an den Achsen)."""
    return text.replace("-", "\u2212")


def hell(farbe: str, weiss: float = 0.58) -> tuple:
    """Aufgehellte Fassung einer Farbe (Anteil Weiss), fuer die Spanne hinter einer Marke derselben Farbe."""
    r, g, b = mcolors.to_rgb(farbe)
    return (r + (1 - r) * weiss, g + (1 - g) * weiss, b + (1 - b) * weiss)


pruefe_layout = rp.pruefe_layout          # gemeinsame Pruefung des Layouts (rp_style.py)


def feldname(ax, text: str, pad_pt: float = 5.0) -> None:
    """Name des Felds links ueber der Achse, auf der Grundlinie der Kennung (A), (B)."""
    ax.annotate(text, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, pad_pt), textcoords="offset points", fontsize=rp.FS["label"], fontweight="bold",
                ha="left", va="bottom", color=rp.TEXT, annotation_clip=False)


def _masse(ax, punkt_pt: float) -> tuple[float, float]:
    """Durchmesser eines Markers in Dateneinheiten der y- und der x-Achse."""
    fig = ax.figure
    b, h = fig.get_size_inches()
    pos = ax.get_position()
    hoehe_pt, breite_pt = pos.height * h * 72.0, pos.width * b * 72.0
    y0, y1 = ax.get_ylim()
    x0, x1 = ax.get_xlim()
    return punkt_pt / hoehe_pt * abs(y1 - y0), punkt_pt / breite_pt * abs(x1 - x0)


# ------------------------------------------------------------------ Daten
def lade_uebergaenge(pfad: Path) -> dict:
    """Tabelle je Clusterung -> je Paar die Zeile des Hauptlaufs und die Clusterungen, mit Anteilen in Prozent."""
    df = pd.read_csv(pfad, dtype={"clustering": str}, float_precision="round_trip")      # p-Werte genau wie geschrieben (Schwelle 0,05)
    noetig = {"pair", "clustering", "n_topics_phase1", "n_topics_phase2", "n_pairs", "n_same", "expected_same", "same_p2_5", "same_p97_5", "p_same",
              "n_ws_pairs", "ws_to_ws", "ws_to_emergent", "ws_to_trend", "ws_to_complement"}
    assert noetig <= set(df.columns), sorted(noetig - set(df.columns))
    aus = {}
    for paar, d in df.groupby("pair", sort=True):
        lauf, cl = d[d["clustering"] == "run"], d[d["clustering"] != "run"].copy()
        assert len(lauf) == 1 and len(cl) >= 1, (paar, len(lauf), len(cl))
        lauf = lauf.iloc[0]

        def anteile(z):
            n = z["n_pairs"].astype(float) if hasattr(z["n_pairs"], "astype") else float(z["n_pairs"])
            return {"gleich": 100.0 * z["n_same"] / n, "erwartet": 100.0 * z["expected_same"] / n,
                    "unten": 100.0 * z["same_p2_5"] / n, "oben": 100.0 * z["same_p97_5"] / n}
        a_cl, a_lauf = anteile(cl), anteile(lauf)
        ws_cl = {k: 100.0 * cl[k] / cl["n_ws_pairs"].where(cl["n_ws_pairs"] > 0) for k, _ in ZIEL}
        ws_lauf = {k: (100.0 * lauf[k] / lauf["n_ws_pairs"] if lauf["n_ws_pairs"] > 0 else np.nan) for k, _ in ZIEL}
        aus[paar] = {
            "feld": str(lauf["field"]) if "field" in d.columns else "",
            "topics": (int(lauf["n_topics_phase1"]), int(lauf["n_topics_phase2"])),
            "n_clusterungen": int(len(cl)),
            "gleich_lauf": float(a_lauf["gleich"]), "gleich": a_cl["gleich"].to_numpy(float),
            "erwartet": float(np.median(a_cl["erwartet"])), "band": (float(np.median(a_cl["unten"])), float(np.median(a_cl["oben"]))),
            "p_hoechstens_005": int(((cl["n_pairs"] > 0) & (cl["p_same"] <= 0.05)).sum()),
            "p_lauf": float(lauf["p_same"]),
            "ws_lauf": {k: float(v) for k, v in ws_lauf.items()}, "ws": {k: v.to_numpy(float) for k, v in ws_cl.items()},
            "ws_n_lauf": int(lauf["n_ws_pairs"]), "ws_n_median": float(np.median(cl["n_ws_pairs"])),
            "urteil": min(int(lauf["n_topics_phase1"]), int(lauf["n_topics_phase2"])) >= URTEIL_AB,
        }
    return aus


def lade_fenster(felder, tabelle: Path = PHASENTABELLE) -> dict:
    """Fenster je Feld aus der Phasentabelle: Nummer, Jahre, Publikationen."""
    t = json.loads(Path(tabelle).read_text(encoding="utf-8"))["felder"]
    return {f: [{"nr": int(p["nr"]), "jahre": (int(p["jahre"][0]), int(p["jahre"][1])), "publikationen": int(p["publikationen"])} for p in t[f]["phasen"]]
            for f in felder}


def lade_phasenwahl(ordner: Path, felder) -> dict:
    aus = {}
    for f in felder:
        d = json.loads((Path(ordner) / f / f"phasenwahl_{f}.json").read_text(encoding="utf-8"))
        e, an = d["ergebnis"], d["ergebnis"]["anpassung"]
        assert d["feld"] == f and len(e["abschnitte"]) == len(e["bruchjahre"]) + 1
        assert all("wachstum_intervall_geeicht_prozent" in ab for ab in e["abschnitte"]), "Ergebnis ohne Eichung (phasenwahl.py ab 1.2)"
        aus[f] = {
            "jahre": np.array(d["daten"]["jahre"], dtype=int), "publikationen": np.array(d["daten"]["publikationen"], dtype=float),
            "beginn": int(d["reihe"]["beginn"]), "ende": int(d["reihe"]["ende"]),
            "anpassung_jahre": np.array(an["jahre"], dtype=int), "anpassung_mittel": np.array(an["mittel"], dtype=float),
            "bruchjahre": [int(x) for x in e["bruchjahre"]], "bruch_intervalle": [(int(a), int(b)) for a, b in e["bruch_intervalle"]],
            "abschnitte": [{"von": int(ab["von"]), "bis": int(ab["bis"]), "wachstum": float(ab["wachstum_prozent"]),
                            "intervall": tuple(float(x) for x in ab["wachstum_intervall_geeicht_prozent"])} for ab in e["abschnitte"]],
            "niveau": float(d["eichung"]["niveau_geeicht_prozent"]),
        }
    return aus


def lade_wiederkehr(pfad: Path, tabelle: Path = PHASENTABELLE) -> list:
    """Zusammenfassung der Clusterungen je Fenster. Spannen kommen als (kleinster Wert, Median, groesster Wert) ueber
    die Clusterungen und werden hier zu Prozent; die Jahre je Fenster stammen aus der Phasentabelle."""
    roh = json.loads(Path(pfad).read_text(encoding="utf-8"))
    assert isinstance(roh, list) and roh, "Zusammenfassung der Clusterungen ist leer"

    def spanne(x):
        assert len(x) == 3 and x[0] <= x[1] <= x[2], f"Spanne nicht als kleinster Wert, Median, groesster Wert: {x}"
        return tuple(100.0 * float(v) for v in x)
    aus = []
    for e in roh:
        feld, nr = str(e["feld"]), int(e["phase"])
        try:
            jahre = next(p["jahre"] for p in lade_fenster([feld], tabelle)[feld] if p["nr"] == nr)
        except (KeyError, StopIteration, FileNotFoundError):
            jahre = None
        anteile = {}
        for k in rp.CLASS_ORDER:
            a = e["anteile"][k]                              # Schluessel der Ergebnisdateien, nicht der Name in den Abbildungen
            sp, lauf = spanne(a["clusterungen"]), 100.0 * float(a["hauptlauf"])
            klar = lauf < sp[0] - 0.02 or lauf > sp[2] + 0.02 or sp[0] + 0.02 < lauf < sp[2] - 0.02      # jenseits der Rundung auf vier Stellen
            assert not klar or bool(a["im_bereich"]) == (sp[0] <= lauf <= sp[2]), f"{feld} {nr} {k}: Angabe im_bereich passt nicht zu den Werten"
            anteile[k] = {"lauf": lauf, "spanne": sp, "im_bereich": bool(a["im_bereich"])}
        aus.append({"feld": feld, "nr": nr, "jahre": jahre, "topics": int(e["topics"]), "clusterungen": int(e["clusterungen"]),
                    "wieder": spanne(e["wieder_entstanden"]), "gleich": spanne(e["davon_gleiche_konfiguration"]), "anteile": anteile})
    return aus


# ------------------------------------------------------------------ FigT1
SPALTE_DER_MATRIX = {"ws_to_ws": "WS", "ws_to_emergent": "Emergent", "ws_to_trend": "Trend", "ws_to_complement": "Complement"}   # Namen in uebergaenge_clusterungen_<feld>.json


def lade_zufall(ueb: dict, pfad_csv: Path, pfad_json: Path) -> dict:
    """Ergaenzt je Paar mit Urteil die Erwartung bei zufaelliger Paarung fuer die Partner der Weak Signals ("ws_zufall").

    Zufaellige Paarung heisst: Die Partner einer Clusterung werden unter ihren Paaren neu verteilt, die Konfigurationen beider Seiten
    bleiben. Wie viele der n Weak Signals dann einen Partner der Konfiguration k haben, folgt der hypergeometrischen Verteilung (N Paare,
    davon C mit einem Partner der Konfiguration k). Je Clusterung sind das der Erwartungswert C/N und die zentralen 95 Prozent;
    gezeichnet werden wie in Teil A die Mediane ueber die Clusterungen. Die Matrizen muessen zur Tabelle je Clusterung passen."""
    from scipy.stats import hypergeom
    tab = pd.read_csv(pfad_csv, dtype={"clustering": str})
    roh = json.loads(Path(pfad_json).read_text(encoding="utf-8"))["pairs"]
    matrizen = {f"{z['from']}-{z['to']}": z["clusterings"] for z in roh}
    aus = {p: dict(u) for p, u in ueb.items()}
    for paar, u in aus.items():
        if not u["urteil"]:
            continue
        assert paar in matrizen, f"{Path(pfad_json).name}: Paar {paar} fehlt"
        cl = matrizen[paar]
        d = tab[(tab["pair"] == paar) & (tab["clustering"] != "run")]
        assert len(cl) == u["n_clusterungen"] == len(d), f"Paar {paar}: {len(cl)} Matrizen, {len(d)} Clusterungen in der Tabelle"
        je = {k: [] for k, _ in ZIEL}
        for z, (_, zeile) in zip(cl, d.iterrows()):
            m = z["matrix"]
            N, n = sum(v for r in m.values() for v in r.values()), sum(m["WS"].values())
            assert N == int(zeile["n_pairs"]) and n == int(zeile["n_ws_pairs"]) and all(m["WS"][SPALTE_DER_MATRIX[k]] == int(zeile[k]) for k, _ in ZIEL), \
                f"Paar {paar}, Startwert {z.get('seed')}: Matrix und Tabelle passen nicht zusammen"
            if n:
                for k, _ in ZIEL:
                    C = sum(r[SPALTE_DER_MATRIX[k]] for r in m.values())
                    je[k].append((100.0 * C / N, 100.0 * hypergeom.ppf(0.025, N, C, n) / n, 100.0 * hypergeom.ppf(0.975, N, C, n) / n))
        u["ws_zufall"] = {k: dict(zip(("erwartet", "unten", "oben"), (float(np.median(s)) for s in zip(*v)))) for k, v in je.items()}
        lauf = next(z["run"] for z in roh if f"{z['from']}-{z['to']}" == paar)["matrix"]          # Erwartung des Hauptlaufs aus seiner eigenen Matrix
        N, n = sum(v for r in lauf.values() for v in r.values()), sum(lauf["WS"].values())
        for k, _ in ZIEL:
            assert abs(100.0 * lauf["WS"][SPALTE_DER_MATRIX[k]] / n - u["ws_lauf"][k]) < 0.01, f"Paar {paar}: Matrix und Tabelle des Hauptlaufs passen nicht zusammen"
            u["ws_zufall"][k]["erwartet_lauf"] = 100.0 * sum(r[SPALTE_DER_MATRIX[k]] for r in lauf.values()) / N
    return aus


def figT1_transitions(ueb: dict, out_dir: Path = None, tabelle: Path = None, zufall: bool = False) -> dict:
    """Uebergaenge zwischen benachbarten Fenstern ueber die Clusterungen.

    Mit zufall=True (braucht lade_zufall) steht die zufaellige Paarung auch in (B), beide Teile haben dieselbe Skala, und ueber jeder
    Konfiguration stehen Median und Erwartung als Zahl. Offene Rauten zeigen die Erwartung des Hauptlaufs: Sie weicht von der der
    Clusterungen ab (Emergent 12,5 gegen 8 Prozent), und ohne sie wirkt der Hauptlauf auffaelliger, als er ist. Diese Fassung zeigt das Paper (Datei FigT1_transitions_and_expectation).

    (A) Anteil der Paare, die ihre Konfiguration behalten: Hauptlauf, Clusterungen, zufaellige Paarung.
    (B) Verbleib der Weak Signals mit Partner im Paar mit Urteil (beide Fenster mit mindestens 50 Topics); gibt es mehrere solche
        Paare, das spaeteste. Hat kein Paar zwei grosse Fenster, entfaellt (B) und die Abbildung zeigt nur (A)."""
    paare = sorted(ueb)
    mit_urteil = [p for p in paare if ueb[p]["urteil"]]
    pu = mit_urteil[-1] if mit_urteil else None
    feld = ueb[paare[0]]["feld"] or "quantum"
    fenster = _fenster_der_paare(paare, feld, tabelle or PHASENTABELLE)
    farbe = rp.feld_farbe(FELD_KURZ.get(feld, feld))
    breite = "double" if pu else "mid"
    zf = ueb[pu].get("ws_zufall") if zufall and pu else None
    assert zf or not zufall, "FigT1 mit Erwartung in (B) braucht ein Paar mit zwei grossen Fenstern und seine Matrizen (lade_zufall)"
    if pu:
        hoehe = 82.0 if zf else 78.0                          # die Legende mit Erwartung des Hauptlaufs braucht zwei Zeilen
        fig, (axa, axb) = rp.figure("double", height_mm=hoehe, ncols=2, gridspec_kw={"width_ratios": [1.0, 1.12] if zf else [1.22, 1.0]})   # mit Zahlen ueber den vier Spalten braucht (B) mehr Breite
        fig.subplots_adjust(left=0.062, right=0.985, top=1.0 - (14.9 if zf else 10.9) / hoehe, bottom=15.6 / hoehe, wspace=0.25 if zf else 0.27)
    else:
        fig, axa = rp.figure("mid", height_mm=78)
        fig.subplots_adjust(left=0.085, right=0.98, top=0.86, bottom=0.20)
    punkt = 4.2

    # ---- (A)
    oben = max(max(ueb[p]["gleich"].max(), ueb[p]["gleich_lauf"], ueb[p]["band"][1]) for p in paare)
    ymax = 10.0 * np.ceil((oben + 9.0) / 10.0)
    if zf:                                                    # dieselbe Skala in (A) und (B), oben Platz fuer zwei Zeilen
        hoch = max([z["oben"] for z in zf.values()] + [max(np.nanmax(ueb[pu]["ws"][k]), ueb[pu]["ws_lauf"][k]) for k, _ in ZIEL])
        ymax = max(ymax, 10.0 * np.ceil((hoch + 9.0) / 10.0))
    axa.set_xlim(-0.6, len(paare) - 0.4)
    axa.set_ylim(0, ymax)
    nah, schritt = _masse(axa, punkt * 1.02)
    werte = {"A": {}, "B": {}}
    for i, p in enumerate(paare):
        u = ueb[p]
        axa.add_patch(mpatches.Rectangle((i - 0.40, u["band"][0]), 0.80, u["band"][1] - u["band"][0], facecolor=BAND_GRAU, edgecolor="none", zorder=1))
        axa.plot([i - 0.40, i + 0.40], [u["erwartet"]] * 2, color=rp.REF_LINE, lw=0.9, zorder=2)
        dx = schwarm(u["gleich"], nah, schritt, 0.22)
        axa.scatter(i + 0.10 + dx, u["gleich"], s=punkt ** 2, marker="o", facecolor=farbe, edgecolor="white", linewidth=0.4, zorder=4)
        axa.scatter([i - 0.27], [u["gleich_lauf"]], s=(punkt * 1.25) ** 2, marker="D", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=5)
        axa.text(i, ymax * 0.985, f"$p$ \u2264 0.05 in\n{u['p_hoechstens_005']} of {u['n_clusterungen']}", ha="center", va="top", fontsize=rp.FS["annot"],
                 color=rp.TEXT if u["urteil"] else rp.TEXT_MUTED, linespacing=1.25)
        werte["A"][p] = {"lauf": u["gleich_lauf"], "median": float(np.median(u["gleich"])), "min": float(u["gleich"].min()), "max": float(u["gleich"].max()),
                         "erwartet": u["erwartet"], "band": u["band"], "p_hoechstens_005": u["p_hoechstens_005"], "n": u["n_clusterungen"]}
    axa.set_xticks(range(len(paare)))
    axa.set_xticklabels([f"{jahre_text(*fenster[p][0])} \u2192\n{jahre_text(*fenster[p][1])}\n{ueb[p]['topics'][0]} and {ueb[p]['topics'][1]} topics" if fenster[p]
                         else f"{p}\n{ueb[p]['topics'][0]} and {ueb[p]['topics'][1]} topics" for p in paare], linespacing=1.25)
    axa.tick_params(axis="x", length=0, pad=3)
    axa.set_ylabel("Pairs keeping their configuration (%)")
    axa.yaxis.set_major_locator(FixedLocator(np.arange(0, ymax + 1, 10)))
    rp.grid(axa, "y")
    if pu:
        rp.panel(axa, "A")

    if pu:
        # ---- (B)
        u = ueb[pu]
        obenb = max(max(np.nanmax(u["ws"][k]), u["ws_lauf"][k]) for k, _ in ZIEL)
        ymaxb = ymax if zf else 10.0 * np.ceil((obenb + 4.0) / 10.0)
        axb.set_xlim(-0.6, len(ZIEL) - 0.4)
        axb.set_ylim(0, ymaxb)
        nahb, schrittb = _masse(axb, punkt * 1.02)
        for i, (k, name) in enumerate(ZIEL):
            v = u["ws"][k]
            v = v[~np.isnan(v)]
            dx = schwarm(v, nahb, schrittb, 0.24)
            axb.scatter(i + 0.10 + dx, v, s=punkt ** 2, marker="o", facecolor=rp.CLASS_COLOR[name], edgecolor=rp.CLASS_EDGE[name], linewidth=0.4, zorder=4)
            med = float(np.median(v))
            axb.plot([i - 0.16, i + 0.36], [med, med], color=rp.TEXT, lw=1.0, zorder=3)
            if zf:
                axb.add_patch(mpatches.Rectangle((i - 0.42, zf[k]["unten"]), 0.84, zf[k]["oben"] - zf[k]["unten"], facecolor=BAND_GRAU, edgecolor="none", zorder=1))
                axb.plot([i - 0.42, i + 0.42], [zf[k]["erwartet"]] * 2, color=rp.REF_LINE, lw=0.9, zorder=2)
                axb.scatter([i - 0.30], [zf[k]["erwartet_lauf"]], s=(punkt * 1.05) ** 2, marker="D", facecolor="white", edgecolor=rp.TEXT, linewidth=0.7, zorder=5)
                axb.text(i, ymaxb * 0.985, f"median {med:.0f}%\nexpected {zf[k]['erwartet']:.0f}%", ha="center", va="top", fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.25)
            else:
                axb.text(i + 0.40, med, f"{med:.0f}%", ha="left", va="center", fontsize=rp.FS["annot"], color=rp.TEXT)
            axb.scatter([i - 0.30], [u["ws_lauf"][k]], s=(punkt * 1.25) ** 2, marker="D", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=6)
            werte["B"][k] = {"lauf": u["ws_lauf"][k], "median": med, "min": float(v.min()), "max": float(v.max()), **({"zufall": zf[k]} if zf else {})}
        werte["B"]["paar"] = pu
        axb.set_xticks(range(len(ZIEL)))
        axb.set_xticklabels([rp.CLASS_EN[name] for _, name in ZIEL])
        axb.tick_params(axis="x", length=0, pad=3)
        f1, f2 = fenster[pu] if fenster[pu] else ((0, 0), (0, 0))
        axb.set_xlabel(f"Configuration of the partner topic in {jahre_text(*f2)}", labelpad=5)
        axb.set_ylabel(f"Weak Signal topics of {jahre_text(*f1)}\nwith a partner topic (%)", linespacing=1.2)
        axb.yaxis.set_major_locator(FixedLocator(np.arange(0, ymaxb + 1, 10)))
        rp.grid(axb, "y")
        rp.panel(axb, "B")
    else:
        werte["B"] = None

    # ---- Legende ueber beiden Feldern
    ncl = ueb[paare[0]]["n_clusterungen"]
    griffe = [Line2D([0], [0], color="none", marker="D", markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.5, markersize=punkt * 1.25, label="Main analysis"),
              Line2D([0], [0], color="none", marker="o", markerfacecolor=farbe, markeredgecolor="white", markeredgewidth=0.4, markersize=punkt,
                     label=f"Clusterings with other random seeds ($n$ = {ncl})")]
    if zf:
        griffe.insert(1, Line2D([0], [0], color="none", marker="D", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.7, markersize=punkt * 1.05, label="Main analysis, expected (B)"))
    if pu:
        griffe += [Line2D([0], [0], color=rp.TEXT, lw=1.0, label="Median of the clusterings (B)"), _BandGriff(label="Random pairing: expectation and 95% range" + ("" if zf else " (A)"))]
    else:
        griffe += [_BandGriff(label="Random pairing: expectation and 95% range")]
    fig.legend(handles=griffe, loc="upper center", ncol=3 if zf else len(griffe), bbox_to_anchor=(0.50, 1.0), columnspacing=1.6,   # eine Zeile fuellt die Breite fast aus
               handler_map={_BandGriff: _BandZeichner()})
    pruefe_layout(fig, "FigT1")
    rp.save(fig, "FigT1_transitions_and_expectation" if zf else "FigT1_transitions_across_clusterings", breite, out_dir or OUT_DIR,
            note=f"Paare {', '.join(paare)}; " + (f"Verbleib der Weak Signals fuer Paar {pu}" if pu else "kein Paar mit zwei grossen Fenstern, ohne (B)")
                 + (", mit Erwartung bei zufaelliger Paarung" if zf else ""))
    return werte


class _BandGriff(mpatches.Patch):
    """Legendeneintrag: graues Band mit Linie."""


class _BandZeichner:
    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        x0, y0, b, h = handlebox.xdescent, handlebox.ydescent, handlebox.width, handlebox.height
        band = mpatches.Rectangle((x0, y0 - 0.15 * h), b, 1.3 * h, facecolor=BAND_GRAU, edgecolor="none", transform=handlebox.get_transform())
        linie = Line2D([x0, x0 + b], [y0 + 0.5 * h] * 2, color=rp.REF_LINE, lw=0.9, transform=handlebox.get_transform())
        handlebox.add_artist(band)
        handlebox.add_artist(linie)
        return band


def _fenster_der_paare(paare, feld: str = "quantum", tabelle: Path = PHASENTABELLE) -> dict:
    """Jahre der beiden Fenster je Paar ('1-2' ...) aus der Phasentabelle; ohne Tabelle oder Feld bleibt der Eintrag leer."""
    try:
        f = {p["nr"]: p["jahre"] for p in lade_fenster([feld], tabelle)[feld]}
        return {p: (f[int(p.split("-")[0])], f[int(p.split("-")[1])]) for p in paare}
    except (KeyError, FileNotFoundError, ValueError):
        return {p: None for p in paare}


# ------------------------------------------------------------------ FigW1
def _log_achse(ax, werte) -> None:
    ax.set_yscale("log")
    unten = 10.0 ** np.floor(np.log10(max(1.0, np.nanmin(werte))))
    oben = 10.0 ** np.ceil(np.log10(np.nanmax(werte) * 1.6))
    ax.set_ylim(unten * 0.75, oben)
    ax.yaxis.set_major_locator(FixedLocator([10.0 ** k for k in range(int(np.log10(unten)), int(np.log10(oben)) + 1)]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tsd(v)))


def figW1_corpora_windows(pw: dict, fenster: dict, out_dir: Path = None) -> dict:
    """Publikationen je Jahr in beiden Feldern mit den Fenstern der Auswertung (Haupttext)."""
    felder = list(pw)
    hoehe = 39.0 * len(felder) + 12.0
    fig, axes = rp.figure("mid", height_mm=hoehe, nrows=len(felder), sharex=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.118, right=0.985, top=1.0 - 5.5 / hoehe, bottom=10.5 / hoehe, hspace=0.22)
    beginn = min(d["beginn"] for d in pw.values())
    ende = max(d["ende"] for d in pw.values())
    werte = {}
    for ax, f, buchstabe in zip(axes, felder, "ABCD"):
        d = pw[f]
        m = (d["jahre"] >= beginn) & (d["publikationen"] > 0)
        x, y = d["jahre"][m], d["publikationen"][m]
        _log_achse(ax, y)
        ax.set_xlim(beginn - 0.7, ende + 0.7)
        y0, y1 = ax.get_ylim()
        erste = min(fe["jahre"][0] for fe in fenster[f])
        if erste > beginn:                                   # Jahre vor dem ersten Fenster: nur beschrieben
            ax.axvspan(beginn - 0.7, erste - 0.5, color="#efefef", lw=0, zorder=0)
            ax.text((beginn - 0.7 + erste - 0.5) / 2, 0.955, f"{jahre_text(beginn, erste - 1)}\ndescribed only", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=rp.FS["annot"], color=rp.TEXT_MUTED, style="italic", linespacing=1.25)
        for fe in fenster[f]:
            a, b = fe["jahre"]
            if a > beginn:
                ax.axvline(a - 0.5, color=rp.REF_LINE, lw=0.6, zorder=1)
            rate = next((ab["wachstum"] for ab in d["abschnitte"] if ab["bis"] == b or (b >= ende and ab["bis"] >= ende)), None)
            text = jahre_text(a, b) + (minus(f"\n{rate:+.0f}% p.a.") if rate is not None else "")
            ax.text((a + b) / 2.0, 0.955, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.25)
        farbe = rp.feld_farbe(FELD_KURZ.get(f, f))
        ax.plot(x, y, color=farbe, lw=1.3, marker="o", markersize=3.2, markerfacecolor=farbe, markeredgecolor="white", markeredgewidth=0.3, zorder=3)
        ax.set_ylabel("Publications per year")
        rp.grid(ax, "y")
        rp.panel(ax, buchstabe, x=-0.015)
        feldname(ax, FELD_LANG.get(f, f))
        werte[f] = {"jahre": x.tolist(), "publikationen": y.tolist(), "fenster": [fe["jahre"] for fe in fenster[f]],
                    "raten": [round(ab["wachstum"], 4) for ab in d["abschnitte"]]}
    axes[-1].set_xlabel("Publication year")
    axes[-1].xaxis.set_major_locator(FixedLocator(list(range(5 * ((beginn + 4) // 5), ende + 1, 5))))
    _pruefe_fensterbreite(fig, axes)
    pruefe_layout(fig, "FigW1")
    rp.save(fig, "FigW1_corpora_and_windows", "mid", out_dir or OUT_DIR, note="Jahreswerte ab dem Beginn der Anpassung; Fenster aus der Phasentabelle")
    return werte


def _pruefe_fensterbreite(fig, axes) -> None:
    """Die Beschriftung eines Fensters darf die Grenzlinien links und rechts nicht beruehren."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in axes:
        grenzen = sorted([ax.transData.transform((l.get_xdata()[0], 1.0))[0] for l in ax.lines if len(l.get_xdata()) == 2 and l.get_xdata()[0] == l.get_xdata()[1]]
                         + [ax.bbox.x0, ax.bbox.x1])
        for t in ax.texts:
            if " to " not in t.get_text():
                continue
            bb = t.get_window_extent(r)
            mitte = (bb.x0 + bb.x1) / 2.0
            links = max(g for g in grenzen if g <= mitte)
            rechts = min(g for g in grenzen if g >= mitte)
            assert bb.x0 >= links + 1.0 and bb.x1 <= rechts - 1.0, f"FigW1: Beschriftung {t.get_text()!r} passt nicht in ihr Fenster"


# ------------------------------------------------------------------ FigW2
def figW2_phase_selection(pw: dict, out_dir: Path = None) -> dict:
    """Phasenwahl je Feld (Supplement): oben Jahreswerte, angepasster Verlauf und Bruchjahre mit Intervallen,
    unten die Wachstumsrate je Abschnitt mit dem geeichten Intervall."""
    felder = list(pw)
    fig, axes = rp.figure("double", height_mm=104, nrows=2, ncols=len(felder), sharex="col", gridspec_kw={"height_ratios": [2.5, 1.0]})
    axes = np.asarray(axes).reshape(2, len(felder))
    fig.subplots_adjust(left=0.088, right=0.99, top=0.865, bottom=0.095, hspace=0.13, wspace=0.185)
    x_von = min(int(d["jahre"][d["publikationen"] > 0].min()) for d in pw.values())
    x_bis = max(d["ende"] for d in pw.values())
    werte = {}
    for j, (f, buchstabe) in enumerate(zip(felder, ("A", "B", "C", "D"))):
        d, ax, axr = pw[f], axes[0, j], axes[1, j]
        farbe, spanne_farbe = rp.feld_farbe(FELD_KURZ.get(f, f)), rp.feld_farbe(FELD_KURZ.get(f, f), "spanne")
        da = d["publikationen"] > 0
        _log_achse(ax, d["publikationen"][da])
        ax.set_xlim(x_von - 1.2, x_bis + 1.2)
        for (lo, hi), jahr in zip(d["bruch_intervalle"], d["bruchjahre"]):
            for a in (ax, axr):
                a.axvspan(lo, hi, color=BAND_GRAU, lw=0, zorder=0)
                a.axvline(jahr, color=rp.REF_LINE, lw=0.7, zorder=1)
            ax.text(jahr, 1.012, str(jahr), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=rp.FS["annot"], fontweight="bold", color=rp.TEXT)
        vor = da & (d["jahre"] < d["beginn"])
        drin = da & (d["jahre"] >= d["beginn"])
        ax.scatter(d["jahre"][vor], d["publikationen"][vor], s=9, marker="o", facecolor="white", edgecolor=farbe, linewidth=0.7, zorder=3)
        ax.plot(d["anpassung_jahre"], d["anpassung_mittel"], color=rp.TEXT, lw=1.0, zorder=3)
        ax.scatter(d["jahre"][drin], d["publikationen"][drin], s=11, marker="o", facecolor=farbe, edgecolor="white", linewidth=0.35, zorder=4)
        ax.text(d["beginn"] - 0.6, 0.04, f"fitted from {d['beginn']}", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=rp.FS["annot"],
                color=rp.TEXT_MUTED, style="italic")
        if j == 0:
            ax.set_ylabel("Publications per year")
        rp.grid(ax, "y")
        rp.panel(ax, buchstabe, x=-0.015)
        feldname(ax, FELD_NAME.get(f, f))
        # ---- Wachstumsrate je Abschnitt
        raten = [ab["wachstum"] for ab in d["abschnitte"]]
        grenzen = [ab["intervall"] for ab in d["abschnitte"]]
        unten, oben = min(g[0] for g in grenzen), max(g[1] for g in grenzen)
        spanne = oben - unten
        axr.set_ylim(min(0.0, unten) - 0.16 * spanne, oben + 0.34 * spanne)
        axr.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10], prune="upper"))
        axr.axhline(0.0, color=rp.REF_LINE, lw=0.6, zorder=1)
        for ab in d["abschnitte"]:
            axr.fill_between([ab["von"], ab["bis"]], [ab["intervall"][0]] * 2, [ab["intervall"][1]] * 2, color=spanne_farbe, lw=0, zorder=2)
            axr.plot([ab["von"], ab["bis"]], [ab["wachstum"]] * 2, color=rp.TEXT, lw=1.0, zorder=3)
            axr.text((ab["von"] + ab["bis"]) / 2.0, ab["intervall"][1] + 0.06 * spanne, minus(f"{ab['wachstum']:+.1f}%"), ha="center", va="bottom", fontsize=rp.FS["annot"],
                     color=rp.TEXT, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        if j == 0:
            axr.set_ylabel("Growth per year (%)")
        axr.set_xlabel("Publication year")
        axr.xaxis.set_major_locator(FixedLocator(list(range(10 * ((x_von + 9) // 10), x_bis + 1, 10))))
        rp.grid(axr, "y")
        werte[f] = {"bruchjahre": d["bruchjahre"], "bruch_intervalle": d["bruch_intervalle"], "raten": [round(r, 4) for r in raten],
                    "intervalle": [tuple(round(x, 4) for x in g) for g in grenzen], "beginn": d["beginn"], "niveau": d["niveau"],
                    "jahre_vor_beginn": int(vor.sum()), "jahre_in_der_anpassung": int(drin.sum())}
    kurz = [FELD_KURZ.get(f, f) for f in felder]
    eintraege = [(rp.je_feld(kurz, lambda k: Line2D([0], [0], color="none", marker="o", markerfacecolor=rp.feld_farbe(k), markeredgecolor="white", markeredgewidth=0.35, markersize=3.8)),
                  "Publications per year"),
                 (rp.je_feld(kurz, lambda k: Line2D([0], [0], color="none", marker="o", markerfacecolor="white", markeredgecolor=rp.feld_farbe(k), markeredgewidth=0.7, markersize=3.4)),
                  "Not in the fit"),
                 (Line2D([0], [0], color=rp.TEXT, lw=1.0), "Fitted joinpoint model"),
                 (mpatches.Patch(facecolor=BAND_GRAU, edgecolor="none"), "Break year: 95% interval"),
                 (rp.je_feld(kurz, lambda k: mpatches.Patch(facecolor=rp.feld_farbe(k, "spanne"), edgecolor="none")), "Growth rate: calibrated 95% interval")]
    rp.legende(fig, eintraege, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0), columnspacing=1.3)
    fig.align_ylabels(axes[:, 0])
    pruefe_layout(fig, "FigW2")
    rp.save(fig, "FigW2_phase_selection", "double", out_dir or OUT_DIR, note="Phasenwahl mit geeichten Intervallen der Wachstumsraten")
    return werte


# ------------------------------------------------------------------ FigC1
# Einstellungen des Topicmodells in Teil B: Name in sensitivity_parameter_hparam.csv, kleinere Werte, Wert des Hauptlaufs, groessere Werte, Beschriftung
EINSTELLUNGEN = [("hdbscan_min_cluster_size", (15, 20), 25, (30, 40), "Minimum cluster size\n15, 20 | 30, 40"),
                 ("hdbscan_min_samples", (5,), 8, (12,), "Minimum samples\n5 | 12"),
                 ("umap_n_neighbors", (10,), 15, (30,), "Neighbours in the reduction\n10 | 30")]
GRENZEN_NAME = "Phase boundaries, one year\nearlier | later"


def lade_einstellungen(fenster: list, gv: list) -> list:
    """Je Fenster der Gruppe der Anteil der Topics des Hauptlaufs, die unter anderen Einstellungen wieder entstehen (Prozent):
    aus sensitivity_parameter_hparam.csv im Ordner der Phase (Spalte share_topics_recovered) und, fuer die um ein Jahr verschobenen
    Grenzen, aus lade_grenzverschiebung. Massstab ist die Spanne ueber die Clusterungen mit anderen Startwerten."""
    aus = []
    for f in fenster:
        t = pd.read_csv(f["ordner"] / "sensitivity_parameter_hparam.csv")
        fehlt = {"param", "value", "control", "share_topics_recovered"} - set(t.columns)
        assert not fehlt, f"{f['ordner'].name}/sensitivity_parameter_hparam.csv: Spalten fehlen: {sorted(fehlt)}"

        def anteil(param, wert):
            z = t[(t["param"] == param) & (t["value"].astype(float) == float(wert))]
            assert len(z) == 1, f"{f['ordner'].name}: erwartet eine Zeile fuer {param} = {wert}, gefunden {len(z)}"
            return 100.0 * float(z["share_topics_recovered"].iloc[0]), str(z["control"].iloc[0])
        reihen = []
        for param, kleiner, eigen, groesser, name in EINSTELLUNGEN:
            wert, kontrolle = anteil(param, eigen)
            assert kontrolle == "yes" and abs(wert - 100.0) < 1e-9, f"{f['ordner'].name}: {param} = {eigen} ist nicht die Einstellung des Hauptlaufs"
            reihen.append({"param": param, "name": name, "links": {str(w): anteil(param, w)[0] for w in kleiner}, "rechts": {str(w): anteil(param, w)[0] for w in groesser}})
        g = [e for e in gv if e["feld"] == f["feld"] and e["nr"] == f["nr"]]
        assert len(g) == 1, f"{f['feld']}, Phase {f['nr']}: keine Ergebnisse der verschobenen Grenzen"
        reihen.append({"param": "phase_boundaries", "name": GRENZEN_NAME, "links": {"-1": g[0]["wieder"]["frueher"]}, "rechts": {"1": g[0]["wieder"]["spaeter"]}})
        aus.append({"feld": f["feld"], "kurz": f["kurz"], "nr": f["nr"], "jahre": f["jahre"], "topics": g[0]["topics"], "clusterungen": g[0]["clusterungen"],
                    "startwerte": g[0]["wieder"]["spanne"], "reihen": reihen})
    return aus


def _wieder_entstanden(ax, wk: list, punkt: float, breite: float, ab: float) -> None:
    """Teil A von FigC1: Anteil der Topics, die wieder entstehen, und der wieder entstandenen mit derselben Konfiguration."""
    n = len(wk)
    ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(0, 100)
    for i, e in enumerate(wk):
        k_ = FELD_KURZ.get(e["feld"], e["feld"])
        for reihe, y, linie, marke in (("wieder", i - ab, rp.feld_farbe(k_, "spanne"), dict(marker="o", facecolor=rp.feld_farbe(k_), edgecolor="white", linewidth=0.4, s=punkt ** 2)),
                                       ("gleich", i + ab, rp.feld_farbe(k_, "hell"), dict(marker="s", facecolor="white", edgecolor=rp.feld_farbe(k_), linewidth=0.9, s=(punkt * 0.86) ** 2))):
            lo, med, hi = e[reihe]
            ax.plot([lo, hi], [y, y], color=linie, lw=breite, solid_capstyle="butt", zorder=2)
            ax.scatter([med], [y], zorder=4, **marke)
            ax.text(lo - 2.2, y, f"{med:.0f}", ha="right", va="center", fontsize=rp.FS["annot"], color=rp.TEXT)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{FELD_KURZ.get(e['feld'], e['feld'])}, {jahre_text(*e['jahre']) if e['jahre'] else 'phase ' + str(e['nr'])}\n{e['topics']} topics" for e in wk],
                       linespacing=1.2)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax.set_xlabel("Share (%)")
    rp.grid(ax, "x")
    for i in range(1, n):                                     # Linie zwischen den Feldern
        if wk[i]["feld"] != wk[i - 1]["feld"]:
            ax.axhline(i - 0.5, color=rp.REF_LINE, lw=0.5, zorder=1)


def _griffe_wieder(kurz: list, punkt: float, breite: float) -> list:
    return [(rp.je_feld(kurz, lambda k: Line2D([0], [0], color=rp.feld_farbe(k, "spanne"), lw=breite, marker="o", markerfacecolor=rp.feld_farbe(k), markeredgecolor="white",
                                               markeredgewidth=0.4, markersize=punkt)), "Topics of the main analysis that recur (A)"),
            (rp.je_feld(kurz, lambda k: Line2D([0], [0], color=rp.feld_farbe(k, "hell"), lw=breite, marker="s", markerfacecolor="white", markeredgecolor=rp.feld_farbe(k),
                                               markeredgewidth=0.9, markersize=punkt * 0.86)), "Recurring topics with the same dominant configuration (A)")]


def figC1_stability_and_settings(wk: list, ein: list, out_dir: Path = None) -> dict:
    """Stabilitaet der Topics, wie das Paper sie seit dem 29.12.2026 zeigt (Datei FigC1_stability_and_settings).

    (A) wie in figC1_stability: Topics, die bei anderem Startwert wieder entstehen, und darunter die mit derselben Konfiguration.
    (B) je grossem Fenster der Anteil der Topics des Hauptlaufs, die unter einer anderen Einstellung des Topicmodells oder bei
        verschobenen Grenzen wieder entstehen; dahinter die Spanne und der Median ueber die Clusterungen mit anderen Startwerten.
        Dreiecke nach links: kleinerer Wert oder Grenzen ein Jahr frueher; nach rechts, offen: groesserer Wert oder ein Jahr spaeter.
    Die Anteile der Konfigurationen, die figC1_stability in (B) zeigt, stehen im Paper in Table 4."""
    n, m = len(wk), len(ein)
    ncl = {e["clusterungen"] for e in wk} | {e["clusterungen"] for e in ein}
    assert len(ncl) == 1, f"Fenster mit verschieden vielen Clusterungen: {sorted(ncl)}"
    ncl = ncl.pop()
    wieder = {(e["feld"], e["nr"]): e["wieder"] for e in wk}
    for e in ein:                                             # zwei Dateien nennen dieselbe Spanne; sie muessen uebereinstimmen
        assert np.allclose(e["startwerte"], wieder[(e["feld"], e["nr"])], atol=0.06), f"{e['feld']}, Phase {e['nr']}: Spanne der Clusterungen in den Dateien verschieden"
    hoehe, B = 33.5 + 9.4 * n, rp.WIDTH_MM["double"]
    fig, axes = rp.figure("double", height_mm=hoehe, ncols=1 + m)
    axa, axb = axes[0], list(axes[1:])
    punkt, breite, ab = 4.2, 2.6, 0.17
    unten, oben = 13.5 / hoehe, 1.0 - 20.0 / hoehe
    links_a, breit_a, links_b, rechts, spalt = 27.0 / B, 44.0 / B, 109.5 / B, 1.0 - 3.4 / B, 6.0 / B
    breit_b = (rechts - links_b - (m - 1) * spalt) / m
    axa.set_position([links_a, unten, breit_a, oben - unten])
    for j, ax in enumerate(axb):
        ax.set_position([links_b + j * (breit_b + spalt), unten, breit_b, oben - unten])
    _wieder_entstanden(axa, wk, punkt, breite, ab)
    rp.panel(axa, "A", x=-0.015)
    feldname(axa, "Other random seeds")
    namen = [r_["name"] for r_ in ein[0]["reihen"]]
    for ax, e in zip(axb, ein):
        assert [r_["name"] for r_ in e["reihen"]] == namen
        lo, med, hi = e["startwerte"]
        ax.set_xlim(0, 100); ax.set_ylim(len(namen) - 0.5, -0.5)
        ax.axvspan(lo, hi, color=rp.feld_farbe(e["kurz"], "spanne"), lw=0, zorder=1)
        ax.axvline(med, color=rp.feld_farbe(e["kurz"]), lw=1.1, zorder=2)
        for i, r_ in enumerate(e["reihen"]):
            ax.scatter(list(r_["links"].values()), [i - 0.13] * len(r_["links"]), s=(punkt * 1.25) ** 2, marker="<", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=5)
            ax.scatter(list(r_["rechts"].values()), [i + 0.13] * len(r_["rechts"]), s=(punkt * 1.25) ** 2, marker=">", facecolor="white", edgecolor=rp.TEXT, linewidth=0.8, zorder=5)
        ax.set_yticks(range(len(namen)))
        ax.set_yticklabels(namen if ax is axb[0] else [""] * len(namen), linespacing=1.2)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
        rp.grid(ax, "x")
        feldname(ax, f"{e['kurz']}, {jahre_text(*e['jahre'])}")
    rp.panel(axb[0], "B", x=-0.03)
    fig.canvas.draw()
    grund = axa.xaxis.label.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height
    fig.text((links_b + rechts) / 2.0, grund, "Topics of the main analysis that recur (%)", ha="center", va="bottom", fontsize=rp.FS["label"], color=rp.TEXT)
    fig.text(0.008, 2.2 / hoehe, f"(A) Marks: median. Bars: range\nof the {ncl} clusterings.", ha="left", va="bottom", fontsize=rp.FS["annot"], color=rp.TEXT_MUTED, style="italic", linespacing=1.2)
    kurz = [FELD_KURZ.get(e["feld"], e["feld"]) for e in wk]
    eintraege = _griffe_wieder(kurz, punkt, breite) + [
        (rp.je_feld(kurz, lambda k: Line2D([0], [0], color=rp.feld_farbe(k, "spanne"), lw=breite + 2.4, solid_capstyle="butt", marker="|", markeredgecolor=rp.feld_farbe(k), markeredgewidth=1.2,
                                           markersize=6.5)), f"Other random seeds ($n$ = {ncl}): range and median (B)"),
        (Line2D([0], [0], color="none", marker="<", markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.5, markersize=punkt * 1.25), "Smaller value, or boundaries one year earlier (B)"),
        (Line2D([0], [0], color="none", marker=">", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.8, markersize=punkt * 1.25), "Larger value, or boundaries one year later (B)")]
    rp.legende(fig, eintraege, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=2.0, handlelength=2.8, handletextpad=0.9)
    pruefe_layout(fig, "FigC1")
    rp.save(fig, "FigC1_stability_and_settings", "double", out_dir or OUT_DIR, note=f"{n} Fenster, {ncl} Clusterungen je Fenster; andere Einstellungen und Grenzen fuer {m} Fenster")
    werte = {f"{e['feld']}-{e['nr']}": {"topics": e["topics"], "jahre": e["jahre"], "wieder": e["wieder"], "gleich": e["gleich"]} for e in wk}
    werte["einstellungen"] = {f"{e['feld']}-{e['nr']}": {"startwerte": e["startwerte"], **{r_["param"]: {**r_["links"], **r_["rechts"]} for r_ in e["reihen"]}} for e in ein}
    werte["clusterungen"] = ncl
    return werte


def figC1_stability(wk: list, out_dir: Path = None) -> dict:
    """Stabilitaet bei neuer Clusterung, eine Zeile je Fenster. Das Paper zeigt seit dem 29.12.2026 figC1_stability_and_settings.

    (A) Anteil der Topics des Hauptlaufs, die wieder entstehen, und Anteil der wieder entstandenen Topics mit derselben
        staerksten Konfiguration: Median und Spanne ueber die Clusterungen.
    (B) Anteil der Topics je staerkster Konfiguration: Hauptlauf, dazu Median und Spanne ueber die Clusterungen."""
    n = len(wk)
    ncl = {e["clusterungen"] for e in wk}
    assert len(ncl) == 1, f"Fenster mit verschieden vielen Clusterungen: {sorted(ncl)}"
    ncl = ncl.pop()
    hoehe = 29.5 + 9.4 * n
    fig, axes = rp.figure("double", height_mm=hoehe, ncols=6, sharey=True, gridspec_kw={"width_ratios": [1.9, 0.40, 1, 1, 1, 1]})
    fig.subplots_adjust(left=0.142, right=0.985, top=1.0 - 16.0 / hoehe, bottom=13.5 / hoehe, wspace=0.16)
    axa, luecke, axb = axes[0], axes[1], list(axes[2:])
    luecke.set_visible(False)
    punkt, breite, ab = 4.2, 2.6, 0.17
    wechsel = [i for i in range(1, n) if wk[i]["feld"] != wk[i - 1]["feld"]]
    werte = {}

    # ---- (A)
    _wieder_entstanden(axa, wk, punkt, breite, ab)
    rp.panel(axa, "A", x=-0.015)
    feldname(axa, "Recurring topics")

    # ---- (B)
    oben = max(max(a["spanne"][2], a["lauf"]) for e in wk for a in e["anteile"].values())
    xmax = 5.0 * np.ceil((oben + 3.0) / 5.0)
    for ax, k in zip(axb, rp.CLASS_ORDER):
        ax.set_xlim(0, xmax)
        for i, e in enumerate(wk):
            a = e["anteile"][k]
            lo, med, hi = a["spanne"]
            ax.plot([lo, hi], [i + ab, i + ab], color=hell(rp.CLASS_COLOR[k]), lw=breite, solid_capstyle="butt", zorder=2)
            ax.scatter([med], [i + ab], s=punkt ** 2, marker="o", facecolor=rp.CLASS_COLOR[k], edgecolor=rp.CLASS_EDGE[k], linewidth=0.4, zorder=4)
            ax.scatter([a["lauf"]], [i - ab], s=(punkt * 1.2) ** 2, marker="D", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=5)
        ax.xaxis.set_major_locator(FixedLocator(np.arange(0, xmax + 0.1, 20)))
        ax.tick_params(axis="y", length=0)
        rp.grid(ax, "x")
        feldname(ax, rp.CLASS_EN[k])
    rp.panel(axb[0], "B", x=-0.03)
    for ax in axb:
        for i in wechsel:                                    # Linie zwischen den Feldern
            ax.axhline(i - 0.5, color=rp.REF_LINE, lw=0.5, zorder=1)
    for i, e in enumerate(wk):
        werte[f"{e['feld']}-{e['nr']}"] = {"topics": e["topics"], "jahre": e["jahre"], "wieder": e["wieder"], "gleich": e["gleich"],
                                             "anteile": {k: e["anteile"][k] for k in rp.CLASS_ORDER}}
    werte["clusterungen"] = ncl
    werte["ausserhalb"] = sum(1 for e in wk for a in e["anteile"].values() if not a["im_bereich"])

    # ---- gemeinsame Achsenbeschriftung der vier Konfigurationen, Hinweis zur Lesart, Legende
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    grund = axa.xaxis.label.get_window_extent(r).y0 / fig.bbox.height
    mitte = (axb[0].get_position().x0 + axb[-1].get_position().x1) / 2.0
    fig.text(mitte, grund, "Topics with this dominant configuration (%)", ha="center", va="bottom", fontsize=rp.FS["label"], color=rp.TEXT)
    fig.text(0.008, 2.2 / hoehe, f"Marks: median. Bars: range\nof the {ncl} clusterings.", ha="left", va="bottom", fontsize=rp.FS["annot"], color=rp.TEXT_MUTED,
             style="italic", linespacing=1.2)
    kurz = [FELD_KURZ.get(e["feld"], e["feld"]) for e in wk]
    eintraege = _griffe_wieder(kurz, punkt, breite) + [
                 (Line2D([0], [0], color="none", marker="D", markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.5, markersize=punkt * 1.2), "Main analysis (B)"),
                 (Line2D([0], [0], color=SPANNE_GRAU, lw=breite, marker="o", markerfacecolor="#8f8f8f", markeredgecolor="#4d4d4d", markeredgewidth=0.4, markersize=punkt),
                  f"Clusterings with other random seeds ($n$ = {ncl}) (B)")]
    rp.legende(fig, eintraege, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0), columnspacing=2.0, handlelength=2.8)
    pruefe_layout(fig, "FigC1")
    rp.save(fig, "FigC1_stability_across_clusterings", "double", out_dir or OUT_DIR, note=f"{n} Fenster, {ncl} Clusterungen je Fenster; Spannen aus der Zusammenfassung")
    return werte


# ------------------------------------------------------------------ FigM: Abbildungen des Manuskripts ueber Felder hinweg
def lade_gruppe(gruppe: str, tabelle: Path = PHASENTABELLE, daten: Path = BASE_DIR) -> list:
    """'quantum:3,quantum:4,pic:1' -> je Fenster Feld, Kurzname, Nummer, Jahre und Ergebnisordner (aus der Phasentabelle)."""
    t = json.loads(Path(tabelle).read_text(encoding="utf-8"))["felder"]
    aus = []
    for teil in [x.strip() for x in gruppe.split(",") if x.strip()]:
        feld, _, nr = teil.partition(":")
        assert feld in t and nr.isdigit(), f"Fenster {teil!r}: erwartet <Feld der Phasentabelle>:<Nummer der Phase>"
        f, nr = t[feld], int(nr)
        ph = [p for p in f["phasen"] if int(p["nr"]) == nr]
        assert len(ph) == 1, f"{feld} hat keine Phase {nr}"
        aus.append({"feld": feld, "kurz": f.get("kurz") or FELD_KURZ.get(feld, feld), "nr": nr, "jahre": (int(ph[0]["jahre"][0]), int(ph[0]["jahre"][1])),
                    "ordner": Path(daten) / f["wurzel"] / f["variante"] / ph[0].get("ausgabe", f"output_phase{nr}")})
    assert 1 <= len(aus) <= 3, "eine Gruppe hat ein bis drei Fenster"
    return aus


def gruppenname(fenster: list) -> str:
    return "gruppe_" + "_".join(f"{f['kurz'].lower()}{f['nr']}" for f in fenster)


HAUPTTEXT = ("Fig2", "Fig2N", "Fig3", "Fig4", "Fig5", "Fig6")
DATEI = {"Fig2N": "Fig2_margin_and_noise"}        # Abbildungen, deren Datei nicht mit dem Auswahlnamen beginnt
ANHANG = ("FigA2", "FigA3", "FigA4", "FigA5", "FigA6", "FigA7", "FigA9", "FigA10", "FigA11")


def zufall_der_margin(fenster: list) -> dict:
    """Je Fenster der Gruppe der mittlere Anteil der Topics mit einer Margin ab 0,10 unter den zwei Nullmodellen (Prozent, kleinster
    und groesster Wert), aus nullmodel_summary_both_phases.csv im Ergebnisordner des Felds. Fehlt die Datei, bleibt das Fenster aus."""
    aus = {}
    for i, f in enumerate(fenster, start=1):
        pfad = f["ordner"].parent / "nullmodel_summary_both_phases.csv"
        if not pfad.is_file():
            continue
        t = pd.read_csv(pfad)
        z = t[t["phase"] == f["nr"]]
        assert sorted(z["model"]) == sorted(NULLMODELLE), f"{pfad.name}: erwartet je eine Zeile fuer {' und '.join(NULLMODELLE)} in Phase {f['nr']}"
        w = sorted(100.0 * float(v) for v in z["null_share_clear_mean"])
        aus[i] = (w[0], w[-1])
    return aus


def figM_manuskript_ueber_felder(fenster: list, out_dir: Path = None, nur=HAUPTTEXT) -> dict:
    """Abbildungen des Manuskripts fuer ein bis drei Fenster, auch aus verschiedenen Feldern: im Haupttext Fig2 (Margin), Fig2N
    (Margin und Kippwahrscheinlichkeit in einem Bild), Fig3 (Profile der Konfigurationen), Fig4 (Referenzkohaerenz), Fig5 (Kippwahrscheinlichkeit) und Fig6 (Ladungen), dazu auf Wunsch
    die Abbildungen des Anhangs (ANHANG; FigA9 nur fuer ein oder zwei Fenster). Ein einzelnes Fenster ergibt den Satz eines
    Felds mit nur einem Fenster (PIC). Gezeichnet wird mit den Funktionen aus paper_figures_rp.py, damit die Abbildungen je Paar
    und die ueber Felder hinweg gleich aussehen. Begriffe der Topics werden nicht gelesen. Die Rueckgabe nennt unter
    "abbildungen", was gezeichnet wurde, und unter "entfallen", was verlangt war und nicht gezeichnet wurde (etwa Fig6, wenn kein
    Fenster Faktoren hat; eine fruehere Fassung im Ordner loescht paper_figures_rp.py dann)."""
    import paper_figures_rp as pr
    ziel = Path(out_dir or OUT_DIR) / gruppenname(fenster)
    pr.PHASES = {i: {"dir": f["ordner"], "years": f["jahre"], "nr": f["nr"], "feld": f["kurz"]} for i, f in enumerate(fenster, start=1)}
    pr.FENSTER = tuple(pr.PHASES)
    pr.OUT_DIR = ziel
    braucht = {"Fig4": ["reference_overlap_p{nr}.csv"], "Fig5": ["perturbation_topics.csv"], "Fig2N": ["perturbation_topics.csv"], "FigA2": ["tem_metrics.csv"],
               "FigA5": [pr.config.INDICATOR_FILE], "FigA10": ["topic_quality_per_topic.csv"], "FigA11": ["perturbation_summary.csv"]}
    for i in pr.FENSTER:
        namen = ["signal_memberships.csv", "dimension_scores.csv", "efa_summary.json"] + [d.format(nr=pr.phase_nr(i)) for n in nur for d in braucht.get(n, [])]
        fehlt = [n for n in namen if not (pr.PHASES[i]["dir"] / n).is_file()]
        if fehlt:
            raise FileNotFoundError(f"{pr.phase_label(i)}: {', '.join(fehlt)} fehlt in {pr.PHASES[i]['dir']}")
    data = {i: pr.load_phase(i, begriffe=False) for i in pr.FENSTER}
    # Fig4 und Fig5: die Funktionen heissen in paper_figures_rp.py umgekehrt (dort erklaert), gewaehlt wird nach dem Dateinamen
    jobs = {"Fig2": lambda: pr.fig2_margin_distribution(data), "Fig2N": lambda: pr.fig2_margin_and_noise(data, zufall_der_margin(fenster)), "Fig3": lambda: pr.fig3_class_profiles(data),
            "Fig4": lambda: pr.fig5_ws_reference_coherence(data), "Fig5": lambda: pr.fig4_perturbation_flip(data), "Fig6": pr.fig6_efa_loadings,
            "FigA2": lambda: pr.figA2_extended_tem(data), "FigA3": pr.figA3_scree, "FigA4": pr.figA4_factor_correlations,
            "FigA5": lambda: [pr.figA5_indicator_correlations(i) for i in pr.FENSTER], "FigA6": lambda: pr.figA6_dimension_heatmap(data),
            "FigA7": lambda: pr.figA7_membership_heatmap(data), "FigA9": lambda: pr.figA9_structure_compare(data),
            "FigA10": pr.figA10_topic_quality, "FigA11": pr.figA11_perturbation_by_class}
    unbekannt = [n for n in nur if n not in jobs]
    assert not unbekannt, f"ueber Felder hinweg gibt es nur {', '.join(jobs)}; verlangt: {', '.join(unbekannt)}"
    ergebnis = {}
    bisher = list(rp._MANIFEST)                              # das Manifest des Ordners nennt nur die Abbildungen dieser Gruppe
    rp._MANIFEST[:] = []
    try:
        for n in nur:
            ergebnis[n] = jobs[n]()
        eigene = set(DATEI.values())
        gezeichnet = [n for n in nur if any(z["file"] == DATEI[n] if n in DATEI else z["file"] not in eigene and re.match(re.escape(n) + r"[a-c]?_", z["file"])
                                            for z in rp._MANIFEST)]
        for zeile in rp._MANIFEST:
            zeile["note"] = (zeile.get("note") + "; " if zeile.get("note") else "") + "Fenster: " + ", ".join(pr.phase_label(i) for i in pr.FENSTER)
        rp.write_manifest(ziel)
    finally:
        rp._MANIFEST[:] = bisher
    werte = {"gruppe": [f"{f['feld']}:{f['nr']}" for f in fenster], "ordner": ziel.name, "abbildungen": gezeichnet,
             "entfallen": [n for n in nur if n not in gezeichnet], "fenster": {}}
    if ergebnis.get("Fig2N"):
        werte["margin_und_rauschen"] = ergebnis["Fig2N"]
    for i, f in zip(pr.FENSTER, fenster):
        df = data[i]["classified"]
        m, n = df["margin"], len(df)
        efa = json.loads((f["ordner"] / "efa_summary.json").read_text(encoding="utf-8"))
        mit = bool(efa.get("loadings_reported", True))
        k = int(efa["n_reference"]) if mit else None
        lad = pd.read_csv(f["ordner"] / f"efa_pattern_{k}f.csv", index_col=0) if mit else None
        werte["fenster"][f"{f['feld']}-{f['nr']}"] = {
            "name": pr.phase_label(i), "topics": n, "median_margin": float(m.median()),
            "unter_005": int((m < 0.05).sum()), "unter_010": int((m < 0.10).sum()),
            "konfigurationen": {c: int((df["signal_type"] == c).sum()) for c in rp.CLASS_ORDER},
            "profile": {c: [round(float(x), 6) for x in df[df["signal_type"] == c][pr.config.DIM_NAMES].mean()] for c in rp.CLASS_ORDER   # Reihenfolge der Ergebnisdateien
                        if (df["signal_type"] == c).any()},
            "faktoren": k, "kmo": efa.get("kmo"),
            "ladungen": {str(z): [round(float(x), 6) for x in lad.loc[z]] for z in lad.index} if mit else None}
    return werte


# ------------------------------------------------------------------ verschobene Grenzen der Fenster
def lade_grenzverschiebung(ordner: Path, felder, tabelle: Path = PHASENTABELLE) -> list:
    """Je Fenster die Ergebnisse der um ein Jahr verschobenen Grenzen (grenzverschiebung_<feld>_phasen.csv): Anteil der Topics des
    Hauptlaufs, die wieder entstehen, und Anteil der wieder entstandenen mit derselben Konfiguration, je Richtung; dazu als
    Massstab Minimum, Median und Maximum derselben Groessen ueber die Clusterungen mit anderen Startwerten (Spalten benchmark_*).
    Alle Anteile in Prozent."""
    fen = lade_fenster(felder, tabelle)
    kurz = {f: (v.get("kurz") or FELD_KURZ.get(f, f)) for f, v in json.loads(Path(tabelle).read_text(encoding="utf-8"))["felder"].items()}
    aus = []
    for feld in felder:
        t = pd.read_csv(Path(ordner) / f"grenzverschiebung_{feld}_phasen.csv")
        spalten = ["shift_years", "phase", "n_topics_main", "n_topics_recovered", "share_topics_recovered", "n_recovered_same_configuration", "share_recovered_same_configuration", "benchmark_n_runs"] \
            + [f"benchmark_{g}_{k}" for g in ("share_topics_recovered", "share_recovered_same_configuration") for k in ("min", "median", "max")]
        fehlt = [c for c in spalten if c not in t.columns]
        assert not fehlt, f"grenzverschiebung_{feld}_phasen.csv: Spalten fehlen: {fehlt}"
        for nr in sorted(int(x) for x in t["phase"].unique()):
            z = t[t["phase"] == nr]
            assert sorted(int(x) for x in z["shift_years"]) == [-1, 1], f"{feld}, Phase {nr}: erwartet je eine Zeile fuer -1 und +1 Jahr"
            eintrag = {"feld": feld, "kurz": kurz.get(feld, feld), "nr": nr, "jahre": next((f["jahre"] for f in fen.get(feld, []) if int(f["nr"]) == nr), None), "topics": int(z["n_topics_main"].iloc[0]),
                       "clusterungen": int(z["benchmark_n_runs"].iloc[0])}
            for name, g, zahl in (("wieder", "share_topics_recovered", "n_topics_recovered"), ("gleich", "share_recovered_same_configuration", "n_recovered_same_configuration")):
                sp = [100.0 * float(z[f"benchmark_{g}_{k}"].iloc[0]) for k in ("min", "median", "max")]
                assert sp[0] <= sp[1] <= sp[2], f"{feld}, Phase {nr}: Spanne in falscher Reihenfolge ({g})"
                eintrag[name] = {"spanne": sp, "frueher": 100.0 * float(z[z["shift_years"] == -1][g].iloc[0]), "spaeter": 100.0 * float(z[z["shift_years"] == 1][g].iloc[0]),
                                 "n_frueher": int(z[z["shift_years"] == -1][zahl].iloc[0]), "n_spaeter": int(z[z["shift_years"] == 1][zahl].iloc[0])}
            aus.append(eintrag)
    return aus


def figG1_boundary_shift(gv: list, out_dir: Path = None) -> dict:
    """Wie viel an den Grenzen der Fenster haengt: je Fenster der Anteil der Topics des Hauptlaufs, die bei um ein Jahr frueher
    oder spaeter gelegten Grenzen wieder entstehen (A), und der Anteil der wieder entstandenen mit derselben staerksten
    Konfiguration (B), gegen die Spanne derselben Groessen ueber die Clusterungen mit anderen Startwerten. Liegt ein Dreieck in
    der Spanne, aendert die verschobene Grenze nicht mehr als ein anderer Startwert."""
    n = len(gv)
    assert n >= 1, "keine Fenster"
    ncl = {e["clusterungen"] for e in gv}
    assert len(ncl) == 1, f"Fenster mit verschieden vielen Clusterungen: {sorted(ncl)}"
    ncl = ncl.pop()
    hoehe = 27.0 + 9.4 * n
    fig, axes = rp.figure("double", height_mm=hoehe, ncols=2, sharey=True)
    fig.subplots_adjust(left=0.142, right=0.985, top=1.0 - 14.5 / hoehe, bottom=12.5 / hoehe, wspace=0.09)
    punkt, breite = 4.2, 2.6
    wechsel = [i for i in range(1, n) if gv[i]["feld"] != gv[i - 1]["feld"]]
    werte = {"clusterungen": ncl, "fenster": {}}
    for ax, reihe, titel, buchstabe in zip(axes, ("wieder", "gleich"), ("Topics of the main analysis that recur", "Recurring topics with the same dominant configuration"), "AB"):
        ax.set_xlim(0, 100); ax.set_ylim(n - 0.5, -0.5)
        for i, e in enumerate(gv):
            lo, med, hi = e[reihe]["spanne"]
            k_ = e.get("kurz") or FELD_KURZ.get(e["feld"], e["feld"])
            ax.plot([lo, hi], [i, i], color=rp.feld_farbe(k_, "spanne"), lw=breite + 2.4, solid_capstyle="butt", zorder=2)
            ax.plot([med, med], [i - 0.30, i + 0.30], color=rp.feld_farbe(k_), lw=1.2, zorder=3)
            # die zwei Richtungen leicht uebereinander: bei gleichem Wert laege sonst ein Dreieck auf dem anderen
            ax.scatter([e[reihe]["frueher"]], [i - 0.17], s=(punkt * 1.25) ** 2, marker="<", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=5)
            ax.scatter([e[reihe]["spaeter"]], [i + 0.17], s=(punkt * 1.25) ** 2, marker=">", facecolor="white", edgecolor=rp.TEXT, linewidth=0.8, zorder=5)
        ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
        ax.set_xlabel("Share (%)")
        ax.tick_params(axis="y", length=0, pad=4)
        rp.grid(ax, "x")
        rp.panel(ax, buchstabe, x=-0.015)
        feldname(ax, titel)
        for i in wechsel:
            ax.axhline(i - 0.5, color=rp.REF_LINE, lw=0.5, zorder=1)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([f"{e.get('kurz') or FELD_KURZ.get(e['feld'], e['feld'])}, {jahre_text(*e['jahre']) if e['jahre'] else 'phase ' + str(e['nr'])}\n{e['topics']} topics" for e in gv],
                            linespacing=1.2)
    kurz = [e.get("kurz") or FELD_KURZ.get(e["feld"], e["feld"]) for e in gv]
    eintraege = [(rp.je_feld(kurz, lambda k: Line2D([0], [0], color=rp.feld_farbe(k, "spanne"), lw=breite + 2.4, solid_capstyle="butt", marker="|", markeredgecolor=rp.feld_farbe(k),
                                                    markeredgewidth=1.2, markersize=6.5)), f"Clusterings with other random seeds ($n$ = {ncl}): range and median"),
                 (Line2D([0], [0], color="none", marker="<", markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.5, markersize=punkt * 1.25), "Boundaries one year earlier"),
                 (Line2D([0], [0], color="none", marker=">", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.8, markersize=punkt * 1.25), "Boundaries one year later")]
    rp.legende(fig, eintraege, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), columnspacing=2.0, handlelength=2.8, handletextpad=0.9)
    for e in gv:
        werte["fenster"][f"{e['feld']}-{e['nr']}"] = {"topics": e["topics"], "jahre": e["jahre"], "wieder": e["wieder"], "gleich": e["gleich"],
                                                       "in_der_spanne": {r_: {k: bool(e[r_]["spanne"][0] - 1e-9 <= e[r_][k] <= e[r_]["spanne"][2] + 1e-9) for k in ("frueher", "spaeter")}
                                                                         for r_ in ("wieder", "gleich")}}
    werte["unter_der_spanne"] = sum(1 for e in gv for r_ in ("wieder", "gleich") for k in ("frueher", "spaeter") if e[r_][k] < e[r_]["spanne"][0] - 1e-9)
    pruefe_layout(fig, "FigG1")
    rp.save(fig, "FigG1_boundary_shift", "double", out_dir or OUT_DIR, note=f"{n} Fenster, Grenzen um ein Jahr verschoben, Massstab {ncl} Clusterungen je Fenster")
    return werte


# ------------------------------------------------------------------ Nullmodelle
NULLMODELLE = ("independent", "block")        # jede Spalte fuer sich permutiert; alle Indikatoren einer Dimension gemeinsam
NULL_GRAU = {"independent": "#c9c9c9", "block": "#8f8f8f"}
NULL_VERSATZ = {"independent": -0.19, "block": 0.19}
NULL_NAME = {"independent": "Null model 1: every indicator permuted on its own", "block": "Null model 2: the indicators of a dimension permuted together"}
NULL_MASSE = (("share_clear", "p_share_clear"), ("mean_within_dim_r", "p_within_dim_r"), ("r_ws_ec", "p_r_ws_ec"))


def lade_nullmodell(felder, tabelle: Path = PHASENTABELLE, daten: Path = BASE_DIR) -> list:
    """Je Fenster die Ergebnisse der zwei Nullmodelle aus dem Ergebnisordner des Felds: nullmodel_summary_both_phases.csv
    (Strukturmasse: beobachteter Wert, Mittel und mittlere 95 Prozent der Replikate, p-Wert) und klassenanteile_null.csv
    (Anteil je Konfiguration: beobachtet, Mittel, mittlere 95 Prozent, p-Wert zweiseitig und nach Holm). Anteile bleiben
    Anteile (0 bis 1); die Abbildungen rechnen in Prozent um."""
    t = json.loads(Path(tabelle).read_text(encoding="utf-8"))["felder"]
    fen = lade_fenster(felder, tabelle)
    spalte = {"Weak Signal": "m_ws", "Emergent": "m_ec", "Trend": "m_trend", "Complement": "m_latent"}
    aus = []
    for feld in felder:
        ordner = Path(daten) / t[feld]["wurzel"] / t[feld]["variante"]
        zus = pd.read_csv(ordner / "nullmodel_summary_both_phases.csv")
        ant = pd.read_csv(ordner / "klassenanteile_null.csv")
        noetig = ["phase", "model", "reps", "n_topics"] + [c for m, p_ in NULL_MASSE for c in (f"real_{m}", f"null_{m}_mean", f"null_{m}_p2.5", f"null_{m}_p97.5", p_)]
        fehlt = [c for c in noetig if c not in zus.columns]
        assert not fehlt, f"{feld}: nullmodel_summary_both_phases.csv: Spalten fehlen: {fehlt}"
        fehlt = [c for c in ("phase", "model", "klasse", "real", "null_mean", "null_p2_5", "null_p97_5", "p_two_sided", "outside_95") if c not in ant.columns]
        assert not fehlt, f"{feld}: klassenanteile_null.csv: Spalten fehlen: {fehlt}"
        for w in fen[feld]:
            nr = int(w["nr"])
            z, a = zus[zus["phase"] == nr], ant[ant["phase"] == nr]
            assert sorted(z["model"]) == sorted(NULLMODELLE), f"{feld}, Phase {nr}: erwartet je eine Zeile fuer {' und '.join(NULLMODELLE)} in nullmodel_summary_both_phases.csv"
            assert len(a) == 2 * len(spalte), f"{feld}, Phase {nr}: erwartet {2 * len(spalte)} Zeilen in klassenanteile_null.csv, gefunden {len(a)}"
            assert z["n_topics"].nunique() == 1 and z["reps"].nunique() == 1, f"{feld}, Phase {nr}: die zwei Nullmodelle nennen verschiedene Zahlen"
            e = {"feld": feld, "kurz": t[feld].get("kurz") or FELD_KURZ.get(feld, feld), "nr": nr, "jahre": w["jahre"], "topics": int(z["n_topics"].iloc[0]),
                 "replikate": int(z["reps"].iloc[0])}
            for modell in NULLMODELLE:
                zm = z[z["model"] == modell].iloc[0]
                e[modell] = {}
                for mass, p_ in NULL_MASSE:
                    lo, hi = float(zm[f"null_{mass}_p2.5"]), float(zm[f"null_{mass}_p97.5"])
                    assert lo <= hi + 1e-12, f"{feld}, Phase {nr}, {modell}: Spanne in falscher Reihenfolge ({mass})"
                    e[modell][mass] = {"beobachtet": float(zm[f"real_{mass}"]), "mittel": float(zm[f"null_{mass}_mean"]), "spanne": [lo, hi], "p": float(zm[p_])}
                e[modell]["anteile"] = {}
                for name, k in spalte.items():
                    za = a[(a["model"] == modell) & (a["klasse"] == k)]
                    assert len(za) == 1, f"{feld}, Phase {nr}, {modell}: erwartet eine Zeile fuer {k} in klassenanteile_null.csv"
                    za = za.iloc[0]
                    lo, hi = float(za["null_p2_5"]), float(za["null_p97_5"])
                    assert lo <= hi + 1e-12, f"{feld}, Phase {nr}, {modell}: Spanne in falscher Reihenfolge ({k})"
                    e[modell]["anteile"][name] = {"beobachtet": float(za["real"]), "mittel": float(za["null_mean"]), "spanne": [lo, hi], "p": float(za["p_two_sided"]),
                                                  "p_holm": float(za["p_holm"]) if "p_holm" in za.index and pd.notna(za["p_holm"]) else None,
                                                  "ausserhalb": str(za["outside_95"]).strip().lower() in ("true", "1")}
            aus.append(e)
    return aus


def _null_zeilen(nm: list) -> list:
    return [f"{e['kurz']}, {jahre_text(*e['jahre']) if e['jahre'] else 'phase ' + str(e['nr'])}\n{e['topics']} topics" for e in nm]


def _null_legende(fig, nm: list, beobachtet, x: float = 0.53) -> None:
    """beobachtet: Griff fuer den beobachteten Wert, bei FigN1 je Feld (rp.je_feld)."""
    reps = {e["replikate"] for e in nm}
    assert len(reps) == 1, f"Fenster mit verschieden vielen Replikaten: {sorted(reps)}"
    eintraege = [(Line2D([0], [0], color=NULL_GRAU[m], lw=3.4, marker="|", markeredgecolor=rp.TEXT, markeredgewidth=0.8, markersize=6.0), NULL_NAME[m]) for m in NULLMODELLE]
    eintraege += [(beobachtet, "Observed"), (Line2D([0], [0], color="none", marker="none"), f"Bars: central 95% of {tsd(reps.pop())} replicates, tick: mean")]
    rp.legende(fig, eintraege, loc="upper center", ncol=2, bbox_to_anchor=(x, 1.0), columnspacing=2.4, handlelength=2.2)


def _null_baender(ax, i: int, e: dict, wert, faktor: float = 1.0, modelle=NULLMODELLE) -> None:
    """Die Baender der Nullmodelle in einer Zeile: oben das Modell mit einzeln permutierten Indikatoren, darunter das mit
    gemeinsam permutierten Dimensionen."""
    for m in modelle:
        d = wert(e[m])
        y = i + NULL_VERSATZ[m]
        ax.plot([faktor * d["spanne"][0], faktor * d["spanne"][1]], [y, y], color=NULL_GRAU[m], lw=3.4, solid_capstyle="butt", zorder=2)
        ax.plot([faktor * d["mittel"]] * 2, [y - 0.15, y + 0.15], color=rp.TEXT, lw=0.8, zorder=3)


def figN1_null_model(nm: list, out_dir: Path = None) -> dict:
    """Struktur gegen die zwei Nullmodelle, je Fenster eine Zeile: Anteil der Topics ausserhalb der Hybridzone (Margin ab 0,10),
    mittlere Korrelation der Indikatoren innerhalb einer Dimension (Betrag) und Korrelation der Zugehoerigkeiten zu Weak Signal
    und Emergent. Das zweite Nullmodell erhaelt die Korrelationen innerhalb der Dimensionen; in (B) steht deshalb nur das erste."""
    n = len(nm)
    assert n >= 1, "keine Fenster"
    hoehe = 31.0 + 9.4 * n
    fig, axes = rp.figure("double", height_mm=hoehe, ncols=3, sharey=True)
    fig.subplots_adjust(left=0.142, right=0.985, top=1.0 - 18.5 / hoehe, bottom=12.5 / hoehe, wspace=0.14)
    marke = lambda k: dict(marker="D", markerfacecolor=rp.feld_farbe(k), markeredgecolor="white", markeredgewidth=0.5, markersize=4.6)  # noqa: E731
    wechsel = [i for i in range(1, n) if nm[i]["feld"] != nm[i - 1]["feld"]]
    alle = lambda mass, modelle: [v for e in nm for m in modelle for v in (e[m][mass]["beobachtet"], *e[m][mass]["spanne"])]  # noqa: E731
    oben_b = max(0.5, round(0.1 * float(np.ceil((max(alle("mean_within_dim_r", ("independent",))) + 0.02) / 0.1 - 1e-9)), 1))
    c_werte = alle("r_ws_ec", NULLMODELLE)
    unten_c = min(-0.4, -round(0.2 * float(np.ceil((-min(c_werte) + 0.04) / 0.2 - 1e-9)), 1))
    oben_c = max(0.8, round(0.2 * float(np.ceil((max(c_werte) + 0.04) / 0.2 - 1e-9)), 1))
    assert unten_c >= -1.0 and oben_c <= 1.0
    felder_ = (("share_clear", NULLMODELLE, 100.0, (0, 100), [0, 25, 50, 75, 100], "Topics outside the hybrid zone", "Share with a margin of at least 0.10 (%)"),
               ("mean_within_dim_r", ("independent",), 1.0, (0, oben_b), [round(0.1 * k, 1) for k in range(int(round(oben_b / 0.1)) + 1)], "Indicators of the same dimension",
                "Mean absolute correlation"),
               ("r_ws_ec", NULLMODELLE, 1.0, (unten_c, oben_c), [round(unten_c + 0.4 * k, 1) for k in range(int(round((oben_c - unten_c) / 0.4)) + 1)],
                "Weak Signal and Emergent", "Correlation of the two memberships"))
    for ax, (mass, modelle, faktor, grenzen, ticks, titel, achse), buchstabe in zip(axes, felder_, "ABC"):
        ax.set_xlim(*grenzen); ax.set_ylim(n - 0.5, -0.5)
        for i, e in enumerate(nm):
            _null_baender(ax, i, e, lambda d, mass=mass: d[mass], faktor, modelle)
            ax.plot([faktor * e["independent"][mass]["beobachtet"]], [i], linestyle="none", zorder=5, **marke(e["kurz"]))
        if grenzen[0] < 0:
            ax.axvline(0, color=rp.REF_LINE, lw=0.6, zorder=1)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([minus(f"{t:g}") for t in ticks])
        ax.set_xlabel(achse)
        ax.tick_params(axis="y", length=0, pad=4)
        rp.grid(ax, "x")
        rp.panel(ax, buchstabe, x=-0.015)
        feldname(ax, titel)
        for i in wechsel:
            ax.axhline(i - 0.5, color=rp.REF_LINE, lw=0.5, zorder=1)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(_null_zeilen(nm), linespacing=1.2)
    _null_legende(fig, nm, rp.je_feld([e["kurz"] for e in nm], lambda k: Line2D([0], [0], color="none", **marke(k))))
    werte = {"replikate": nm[0]["replikate"], "fenster": {}}
    for e in nm:
        werte["fenster"][f"{e['feld']}-{e['nr']}"] = {
            "topics": e["topics"], "jahre": e["jahre"],
            **{m: {mass: dict(e[m][mass], ueber_der_spanne=bool(e[m][mass]["beobachtet"] > e[m][mass]["spanne"][1] + 1e-12),
                              unter_der_spanne=bool(e[m][mass]["beobachtet"] < e[m][mass]["spanne"][0] - 1e-12)) for mass, _ in NULL_MASSE} for m in NULLMODELLE}}
    pruefe_layout(fig, "FigN1")
    rp.save(fig, "FigN1_null_model_structure", "double", out_dir or OUT_DIR, note=f"{n} Fenster, zwei Nullmodelle mit je {nm[0]['replikate']} Replikaten")
    return werte


def figN2_configuration_shares_null(nm: list, out_dir: Path = None) -> dict:
    """Anteile der vier Konfigurationen gegen die zwei Nullmodelle, je Fenster eine Zeile und je Konfiguration ein Feld."""
    n = len(nm)
    assert n >= 1, "keine Fenster"
    hoehe = 31.0 + 9.4 * n
    fig, axes = rp.figure("double", height_mm=hoehe, ncols=4, sharey=True)
    fig.subplots_adjust(left=0.142, right=0.985, top=1.0 - 18.5 / hoehe, bottom=12.5 / hoehe, wspace=0.10)
    wechsel = [i for i in range(1, n) if nm[i]["feld"] != nm[i - 1]["feld"]]
    hoechster = max(v for e in nm for m in NULLMODELLE for d in e[m]["anteile"].values() for v in (d["beobachtet"], d["spanne"][1]))
    oben = max(60, int(20 * np.ceil((100.0 * hoechster + 2.0) / 20.0 - 1e-9)))
    assert oben <= 100
    for ax, k in zip(axes, rp.CLASS_ORDER):
        ax.set_xlim(0, oben); ax.set_ylim(n - 0.5, -0.5)
        for i, e in enumerate(nm):
            _null_baender(ax, i, e, lambda d, k=k: d["anteile"][k], 100.0)
            ax.plot([100.0 * e["independent"]["anteile"][k]["beobachtet"]], [i], linestyle="none", marker="D", markerfacecolor=rp.CLASS_COLOR[k], markeredgecolor=rp.CLASS_EDGE[k],
                    markeredgewidth=0.6, markersize=4.8, zorder=5)
        ax.xaxis.set_major_locator(FixedLocator(list(range(0, oben + 1, 20))))
        ax.set_xlabel("Share of topics (%)")
        ax.tick_params(axis="y", length=0, pad=4)
        rp.grid(ax, "x")
        feldname(ax, rp.CLASS_EN[k])
        for i in wechsel:
            ax.axhline(i - 0.5, color=rp.REF_LINE, lw=0.5, zorder=1)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(_null_zeilen(nm), linespacing=1.2)
    _null_legende(fig, nm, Line2D([0], [0], color="none", marker="D", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.7, markersize=4.6))
    werte = {"replikate": nm[0]["replikate"], "fenster": {}, "ausserhalb": {m: 0 for m in NULLMODELLE}}
    for e in nm:
        assert all(abs(e["independent"]["anteile"][c]["beobachtet"] - e["block"]["anteile"][c]["beobachtet"]) < 1e-9 for c in e["block"]["anteile"]), \
            f"{e['feld']}, Phase {e['nr']}: die zwei Nullmodelle nennen verschiedene beobachtete Anteile"
        werte["fenster"][f"{e['feld']}-{e['nr']}"] = {"topics": e["topics"], "jahre": e["jahre"], **{m: e[m]["anteile"] for m in NULLMODELLE}}
        for m in NULLMODELLE:
            werte["ausserhalb"][m] += sum(1 for d in e[m]["anteile"].values() if d["ausserhalb"])
    pruefe_layout(fig, "FigN2")
    rp.save(fig, "FigN2_configuration_shares_null", "double", out_dir or OUT_DIR, note=f"{n} Fenster, Anteile der Konfigurationen gegen zwei Nullmodelle mit je {nm[0]['replikate']} Replikaten")
    return werte


# ------------------------------------------------------------------ belastbare Weak Signals
def lade_belastbare(pfad: Path, grenze: Path = None, konfiguration: str | None = "Weak Signal") -> dict:
    """Die belastbaren Topics einer Konfiguration aus wiederkehr_je_topic.csv (Spalte belastbar: Margin ab 0,10, stabil in allen
    Varianten der Regel, in mindestens 16 von 20 Clusterungen dieselbe Konfiguration). Mit dem Ordner der Grenzverschiebung
    (grenzverschiebung_<feld>_topics.csv) bleiben nur die, die bei um ein Jahr verschobenen Grenzen in beiden Richtungen wieder
    entstehen und ihre Konfiguration behalten (Entscheidung E9 vom 24.12.2026). konfiguration=None nimmt alle vier.
    Rueckgabe: Liste (feld, phase, topic), die Konfiguration je Topic und Zaehlwerte."""
    w = pd.read_csv(pfad)
    fehlt = {"feld", "phase", "topic", "konfiguration", "belastbar"} - set(w.columns)
    assert not fehlt, f"{Path(pfad).name}: Spalten fehlen: {sorted(fehlt)}"
    b = w[w["belastbar"].astype(int) == 1]
    if konfiguration is not None:
        b = b[b["konfiguration"] == konfiguration]
    alle = [(str(r.feld), int(r.phase), int(r.topic)) for r in b.itertuples()]
    aus = {"belastbar_gesamt": int((w["belastbar"].astype(int) == 1).sum()), "belastbar": len(alle), "konfiguration": konfiguration, "mit_grenze": grenze is not None,
           "konfig": {(str(r.feld), int(r.phase), int(r.topic)): str(r.konfiguration) for r in b.itertuples()}}
    if grenze is None:
        aus["topics"] = alle
        return aus
    bleibt = []
    for feld in sorted({f for f, _, _ in alle}):
        g = pd.read_csv(Path(grenze) / f"grenzverschiebung_{feld}_topics.csv")
        fehlt = {"shift_years", "phase", "topic", "recovered", "same_configuration"} - set(g.columns)
        assert not fehlt, f"grenzverschiebung_{feld}_topics.csv: Spalten fehlen: {sorted(fehlt)}"
        gut = g[g["recovered"].astype(bool) & g["same_configuration"].astype(bool)].groupby(["phase", "topic"])["shift_years"].nunique()
        richtungen = int(g["shift_years"].nunique())
        bleibt += [(f, p_, t_) for f, p_, t_ in alle if f == feld and int(gut.get((p_, t_), 0)) == richtungen]
    aus["topics"] = bleibt
    return aus


def figB1_membership_bands(bel: dict, tabelle: Path = PHASENTABELLE, daten: Path = BASE_DIR, out_dir: Path = None) -> dict:
    """Baender der Zugehoerigkeiten fuer die belastbaren Topics aller Fenster (Supplement): je Topic eine Zeile, je Konfiguration
    eine Spalte; darin die Spanne vom 5. bis zum 95. Perzentil ueber die Monte-Carlo-Laeufe (monte_carlo_baender.csv), deren
    Median und der Wert des Hauptlaufs. Rechts der Anteil der Laeufe mit derselben staerksten Konfiguration. Die Topics stehen
    je Fenster nach ihrer Konfiguration im Hauptlauf, darin nach der Margin."""
    import paper_figures_rp as pr
    spalte = {"Weak Signal": "m_ws", "Emergent": "m_ec", "Trend": "m_trend", "Complement": "m_latent"}
    klassen = list(rp.CLASS_ORDER)
    assert set(klassen) == set(spalte), f"Schluessel der Konfigurationen: {sorted(klassen)}"
    reihenfolge = []
    for x in bel["topics"]:
        if x[:2] not in reihenfolge:
            reihenfolge.append(x[:2])
    reihenfolge.sort(key=lambda fp: (list(FELD_KURZ).index(fp[0]) if fp[0] in FELD_KURZ else 99, fp[0], fp[1]))
    assert bel["topics"], "kein belastbares Topic"
    plan, zeilen, y, laeufe = [], [], 0.0, set()
    for feld, phase in reihenfolge:
        f = lade_gruppe(f"{feld}:{phase}", tabelle, daten)[0]
        mem = pd.read_csv(f["ordner"] / "signal_memberships.csv").set_index("topic")
        band = pd.read_csv(f["ordner"] / "monte_carlo_baender.csv").set_index("topic")
        fehlt = [c for k in spalte.values() for c in (f"{k}_median", f"{k}_p5", f"{k}_p95")] + ["anteil_gleich_dominant"]
        fehlt = [c for c in fehlt if c not in band.columns]
        assert not fehlt, f"{f['ordner'].name}/monte_carlo_baender.csv: Spalten fehlen: {fehlt}"
        eigene = []
        for _, _, topic in [x for x in bel["topics"] if x[:2] == (feld, phase)]:
            assert topic in mem.index and topic in band.index, f"{feld}, Phase {phase}: Topic {topic} fehlt in den Ergebnisdateien"
            m = {k: float(mem.loc[topic, c]) for k, c in spalte.items()}
            stark = max(m, key=m.get)
            erwartet = bel.get("konfig", {}).get((feld, phase, topic))
            assert erwartet in (None, stark), f"{feld}, Phase {phase}, Topic {topic}: Konfiguration {stark} im Hauptlauf, {erwartet} in der Tabelle der belastbaren Topics"
            werte = sorted(m.values())
            eigene.append({"feld": feld, "phase": phase, "topic": int(topic), "konfiguration": stark, "margin": werte[-1] - werte[-2], "lauf": m,
                           "band": {k: [float(band.loc[topic, f"{c}_p5"]), float(band.loc[topic, f"{c}_median"]), float(band.loc[topic, f"{c}_p95"])] for k, c in spalte.items()},
                           "gleich": 100.0 * float(band.loc[topic, "anteil_gleich_dominant"])})
        eigene.sort(key=lambda z: (klassen.index(z["konfiguration"]), -z["margin"]))
        plan.append(("name", f"{f['kurz']}, {jahre_text(*f['jahre'])}", y)); y += 0.9
        for z in eigene:
            plan.append(("topic", z, y)); y += 1.0
        y += 0.45
        zeilen += eigene
    hoehe_einheiten = y - 0.45
    zeile_mm, kopf_mm, fuss_mm = 4.3, 13.0, 21.0
    H = kopf_mm + zeile_mm * hoehe_einheiten + fuss_mm
    fig, axes = rp.figure("double", height_mm=H, ncols=4, sharey=True)
    B = rp.WIDTH_MM["double"]
    fig.subplots_adjust(left=30.0 / B, right=1.0 - 17.0 / B, top=1.0 - kopf_mm / H, bottom=fuss_mm / H, wspace=0.10)
    punkt, breite = 3.6, 2.4
    for ax, k in zip(axes, klassen):
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(hoehe_einheiten - 0.4, -0.6)
        for art, was, yy in plan:
            if art == "name":
                if ax is axes[0]:
                    ax.text(-0.03 - (30.0 - 1.5) / (ax.get_position().width * B) * 1.06, yy, was, ha="left", va="center", fontsize=rp.FS["label"], fontweight="bold",
                            color=rp.TEXT, clip_on=False)
                continue
            lo, med, hi = was["band"][k]
            eigen = was["konfiguration"] == k
            ax.plot([lo, hi], [yy, yy], color=hell(rp.CLASS_COLOR[k], 0.45 if eigen else 0.72), lw=breite, solid_capstyle="butt", zorder=2)
            ax.plot([med, med], [yy - 0.30, yy + 0.30], color=rp.CLASS_EDGE[k] if eigen else rp.TEXT_MUTED, lw=0.8, zorder=3)
            ax.scatter([was["lauf"][k]], [yy], s=punkt ** 2, marker="D", facecolor=rp.TEXT if eigen else "white", edgecolor=rp.TEXT, linewidth=0.5, zorder=5)
        ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1.0]))
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.tick_params(axis="y", length=0, pad=3)
        rp.grid(ax, "x")
        feldname(ax, rp.CLASS_EN[k])
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks([yy for art, _, yy in plan if art == "topic"])
    axes[0].set_yticklabels([f"T{was['topic']}" for art, was, _ in plan if art == "topic"])
    for art, was, yy in plan:                                 # rechts: Anteil der Laeufe mit derselben staerksten Konfiguration
        if art == "topic":
            axes[-1].text(1.03 + 0.5 * 17.0 / (axes[-1].get_position().width * B) * 1.06, yy, f"{was['gleich']:.0f}", ha="center", va="center", fontsize=rp.FS["small"],
                          color=rp.TEXT, clip_on=False)
    fig.text(1.0 - 8.5 / B, 1.0 - (kopf_mm - 1.2) / H, "same\n(%)", ha="center", va="bottom", fontsize=rp.FS["small"], color=rp.TEXT, linespacing=1.15)
    fig.text((30.0 / B + 1.0 - 17.0 / B) / 2.0, (fuss_mm - 8.6) / H, "Membership", ha="center", va="top", fontsize=rp.FS["label"], color=rp.TEXT)
    griffe = [Line2D([0], [0], color=SPANNE_GRAU, lw=breite, marker="|", markeredgecolor=rp.TEXT_MUTED, markeredgewidth=0.8, markersize=6.0,
                     label="Monte Carlo runs: 5th to 95th percentile and median"),
              Line2D([0], [0], color="none", marker="D", markerfacecolor=rp.TEXT, markeredgecolor=rp.TEXT, markeredgewidth=0.5, markersize=punkt, label="Main analysis, dominant configuration"),
              Line2D([0], [0], color="none", marker="D", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.5, markersize=punkt, label="Main analysis, other configurations")]
    fig.legend(handles=griffe, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=2.0)
    pruefe_layout(fig, "FigB1")
    n = len(zeilen)
    rp.save(fig, "FigB1_membership_bands", "double", out_dir or OUT_DIR,
            note=f"{n} belastbare Topics" + (" (auch bei verschobener Grenze)" if bel.get("mit_grenze") else "") + "; Baender aus monte_carlo_baender.csv")
    return {"topics": [{k: z[k] for k in ("feld", "phase", "topic", "konfiguration", "margin", "lauf", "band", "gleich")} for z in zeilen], "gezeigt": n,
            "mit_grenze": bool(bel.get("mit_grenze")), "kleinster_anteil_gleich": min(z["gleich"] for z in zeilen),
            "hauptlauf_ausserhalb_des_bands": int(sum(not (z["band"][k][0] - 1e-9 <= z["lauf"][k] <= z["band"][k][2] + 1e-9) for z in zeilen for k in z["lauf"]))}


def lade_namen(pfad: Path) -> dict:
    """Von Hand vergebene Namen der Topics aus einer Tabelle mit den Spalten feld, phase, topic, name -> {(feld, phase, topic): Name}.

    Die Tabelle gehoert zu einer Auswertung, nicht zum Code: Die Namen vergeben die Autoren, nachdem sie die Begriffe eines Topics gelesen
    haben. Sie stehen woertlich in der Abbildung, deshalb sind Formelzeichen und Umbrueche ausgeschlossen."""
    t = pd.read_csv(pfad, dtype={"feld": str, "name": str}, keep_default_na=False)
    fehlt = {"feld", "phase", "topic", "name"} - set(t.columns)
    assert not fehlt, f"{Path(pfad).name}: Spalten fehlen: {sorted(fehlt)}"
    aus = {}
    for z in t.itertuples():
        k, name = (z.feld.strip(), int(z.phase), int(z.topic)), z.name.strip()
        assert k not in aus, f"{Path(pfad).name}: zwei Namen fuer {k[0]}, Phase {k[1]}, Topic {k[2]}"
        assert name and len(name) <= 60 and not re.search(r"[$\\\n\r\t]", name), f"{Path(pfad).name}: Name fuer {k} ist leer, laenger als 60 Zeichen oder enthaelt ein Formelzeichen"
        aus[k] = name
    assert len({(f, p_, n) for (f, p_, _), n in aus.items()}) == len(aus), f"{Path(pfad).name}: derselbe Name fuer zwei Topics eines Fensters"
    return aus


def _textbreite_mm(texte, groesse: float) -> float:
    """Breite des laengsten Texts in Millimetern, in der Schrift der Abbildungen."""
    fig = rp.plt.figure(figsize=(8, 1), dpi=300)
    r = fig.canvas.get_renderer()
    b = max(fig.text(0, 0.5, t, fontsize=groesse).get_window_extent(r).width for t in texte) / 300.0 * 25.4
    rp.plt.close(fig)
    return b


def figA8_robust_weak_signals(bel: dict, tabelle: Path = PHASENTABELLE, daten: Path = BASE_DIR, out_dir: Path = None, begriffe: bool = False, namen: dict = None) -> dict:
    """Profile der belastbaren Weak Signals aller Fenster als Tabelle mit Farbe: je Topic eine Zeile mit den fuenf
    Dimensionsscores (Wert in der Zelle, Farbe wie in FigA6), der Zugehoerigkeit und der Margin; ueber den Topics jedes Fensters
    steht als Bezug der Median aller Weak Signals desselben Fensters.

    Ersetzt im Manuskript die Radare der sechs hoechsten Zugehoerigkeiten je Fenster (FigA8a und FigA8b in paper_figures_rp.py):
    in den zwei grossen Fenstern von QC ist keines jener Topics belastbar. Eine Tabelle statt Radaren, weil die Werte der
    belastbaren Topics bis auf eines eng beieinander liegen: auf einer gemeinsamen Radarskala, die das eine Topic fasst, waeren
    die uebrigen kaum zu unterscheiden; in der Tabelle steht jeder Wert. Begriffe der Topics stehen nur mit begriffe=True
    neben der Nummer (sie stammen aus lizenzierten Texten; ob sie veroeffentlicht werden duerfen, ist offen).

    Mit namen (aus lade_namen) steht statt der Nummer der von Hand vergebene Name des Topics. Diese Fassung zeigt das Paper (Datei
    FigA8_robust_weak_signals_named); das Zeichen der Zugehoerigkeit steht dort wie in Abschnitt 3.4, mit ws als Hochzahl."""
    assert not (begriffe and namen), "FigA8: entweder Begriffe oder Namen"
    import paper_figures_rp as pr
    reihenfolge = []
    for x in bel["topics"]:
        if x[:2] not in reihenfolge:
            reihenfolge.append(x[:2])
    reihenfolge.sort(key=lambda fp: (list(FELD_KURZ).index(fp[0]) if fp[0] in FELD_KURZ else 99, fp[0], fp[1]))
    assert bel["topics"], "kein belastbares Topic dieser Konfiguration"
    je_fenster, zeilen = {}, []
    for feld, phase in reihenfolge:
        f = lade_gruppe(f"{feld}:{phase}", tabelle, daten)[0]
        mem = pd.read_csv(f["ordner"] / "signal_memberships.csv").set_index("topic")
        dim = pd.read_csv(f["ordner"] / "dimension_scores.csv").set_index("topic")
        ws = mem.index[mem[["m_ws", "m_ec", "m_trend", "m_latent"]].values.argmax(axis=1) == 0]
        kw = {}
        if begriffe:                                          # wie load_phase in paper_figures_rp.py: Begriffe im Wortlaut, Reihenfolge der Datei
            kw = {int(t): gr["keyword"].tolist() for t, gr in pr.indikatoren.begriffe(f["ordner"]).groupby("topic")}
        je_fenster[(feld, phase)] = {"f": f, "median": {d_: float(dim.loc[ws, d_].median()) for d_ in pr.config.DIM_NAMES}, "n_ws": int(len(ws)),
                                     "name": f"{f['kurz']}, {jahre_text(*f['jahre'])}"}
        eigene = []
        for _, _, topic in [x for x in bel["topics"] if x[:2] == (feld, phase)]:
            assert topic in mem.index and topic in dim.index, f"{feld}, Phase {phase}: Topic {topic} fehlt in den Ergebnisdateien"
            m = mem.loc[topic]
            andere = max(float(m["m_trend"]), float(m["m_ec"]), float(m["m_latent"]))
            assert float(m["m_ws"]) > andere, f"{feld}, Phase {phase}, Topic {topic}: im Hauptlauf kein Weak Signal"
            eigene.append({"feld": feld, "phase": phase, "topic": int(topic), "name": je_fenster[(feld, phase)]["name"], "m_ws": float(m["m_ws"]),
                           "margin": float(m["m_ws"]) - andere, "profil": {d_: float(dim.loc[topic, d_]) for d_ in pr.config.DIM_NAMES},
                           "median": je_fenster[(feld, phase)]["median"], "begriffe": pr.lead_terms(kw.get(int(topic), [])) if kw else ""})
        zeilen += sorted(eigene, key=lambda z: -z["m_ws"])
    # Zeilen der Tabelle: je Fenster erst der Median, dann die Topics; zwischen den Fenstern eine halbe Zeile Abstand
    plan, y = [], 0.0
    for fp in reihenfolge:
        plan.append(("name", fp, y)); y += 0.85
        plan.append(("median", fp, y)); y += 1.0
        for z in [z for z in zeilen if (z["feld"], z["phase"]) == fp]:
            plan.append(("topic", z, y)); y += 1.0
        y += 0.5
    hoehe_einheiten = y - 0.5
    lim = 2.0
    breite = "mid" if not begriffe else "double"
    links_mm, zelle_mm = (46.0 if not begriffe else 96.0), 12.5
    x_m, x_margin = 4.5 + 0.85, 4.5 + 1.95                    # Mitte der zwei Spalten rechts, in Zellbreiten
    if namen:
        ohne = [z for z in zeilen if (z["feld"], z["phase"], z["topic"]) not in namen]
        assert not ohne, "FigA8 mit Namen: ohne Namen sind " + ", ".join(f"{z['feld']} Phase {z['phase']} T{z['topic']}" for z in ohne)
        for z in zeilen:
            z["bezeichnung"] = namen[(z["feld"], z["phase"], z["topic"])]
        x_m, x_margin = 4.5 + 0.80, 4.5 + 1.75
        # links: der laengste Name, 0.25 Zellen bis zu den Zellen und 1.5 mm Rand
        links_mm = max(46.0, round(_textbreite_mm([z["bezeichnung"] for z in zeilen], rp.FS["small"]) + 0.25 * zelle_mm + 1.5, 1))
        if links_mm > 50.0:                                   # laengere Namen haben neben den zwei Spalten rechts nur auf dem breiten Blatt Platz
            breite = "double"
        assert links_mm <= 100.0, "FigA8 mit Namen: ein Name ist zu lang fuer das Blatt"
    B, zeile_mm = rp.WIDTH_MM[breite], 6.2
    kopf_mm, fuss_mm = 9.0, 31.0
    H = kopf_mm + zeile_mm * hoehe_einheiten + fuss_mm
    fig, ax = rp.figure(breite, height_mm=H)
    fig.subplots_adjust(left=links_mm / B, right=(links_mm + 5 * zelle_mm) / B, top=1.0 - kopf_mm / H, bottom=fuss_mm / H)
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(hoehe_einheiten - 0.5, -0.5)
    norm = mcolors.Normalize(-lim, lim)
    x_text = -0.5 - (links_mm - 1.5) / zelle_mm                # linker Rand der Zeilennamen, in Zellbreiten
    for art, was, yy in plan:
        if art == "name":                                     # Name des Fensters als Kopf seiner Zeilen
            ax.text(x_text, yy + 0.05, je_fenster[was]["name"], ha="left", va="center", fontsize=rp.FS["label"], fontweight="bold", color=rp.TEXT, clip_on=False)
            continue
        werte = je_fenster[was]["median"] if art == "median" else was["profil"]
        for j, v in enumerate(werte[d_] for d_ in pr.DIM_NAMES):   # Spalten in der Reihenfolge der Abbildungen
            farbe = rp.CMAP_DIV(norm(max(-lim, min(lim, v))))
            ax.add_patch(mpatches.Rectangle((j - 0.5, yy - 0.5), 1.0, 1.0, facecolor=farbe if art == "topic" else "white", edgecolor="white", linewidth=0.8, zorder=1))
            ax.text(j, yy, minus(f"{v:.2f}"), ha="center", va="center", fontsize=rp.FS["small"],
                    color=rp.ink(farbe) if art == "topic" else rp.TEXT_MUTED, fontstyle="normal" if art == "topic" else "italic", zorder=3)
        if art == "median":
            d = je_fenster[was]
            ax.text(-0.75, yy, f"median of {d['n_ws']} Weak Signal topics", ha="right", va="center", fontsize=rp.FS["small"], color=rp.TEXT_MUTED, fontstyle="italic", clip_on=False)
            ax.plot([-0.5, 4.5], [yy + 0.5, yy + 0.5], color=rp.TEXT, lw=0.5, zorder=4)
        else:
            ax.text(-0.75, yy, was["bezeichnung"] if namen else f"T{was['topic']}" + (f": {was['begriffe']}" if was["begriffe"] else ""), ha="right", va="center", fontsize=rp.FS["small"], color=rp.TEXT, clip_on=False)
            ax.text(x_m, yy, f"{was['m_ws']:.2f}", ha="center", va="center", fontsize=rp.FS["small"], color=rp.TEXT, clip_on=False)
            ax.text(x_margin, yy, f"{was['margin']:.2f}", ha="center", va="center", fontsize=rp.FS["small"], color=rp.TEXT, clip_on=False)
    for j, c in enumerate(rp.DIM_EN_CODES):
        ax.text(j, -0.85, c, ha="center", va="bottom", fontsize=rp.FS["label"], fontweight="bold", color=rp.TEXT, clip_on=False)
    ax.text(x_m, -0.85, "$m^{\\mathrm{ws}}$" if namen else "$m_{\\mathrm{ws}}$", ha="center", va="bottom", fontsize=rp.FS["label"], color=rp.TEXT, clip_on=False)
    ax.text(x_margin, -0.85, "margin", ha="center", va="bottom", fontsize=rp.FS["label"], color=rp.TEXT, clip_on=False)
    ax.axis("off")
    cax = fig.add_axes([links_mm / B, 20.5 / H, 5 * zelle_mm / B, 2.6 / H])
    # Ohne Spitzen: Die Farben enden bei -2 und 2, Werte jenseits davon tragen die Endfarbe (ihre Zahl steht in der Zelle). Das sagen
    # die Enden der Skala als "kleiner oder gleich" und "groesser oder gleich". Bis 26.12.2026 standen dort Spitzen, die wie eine
    # Fortsetzung der Skala wirkten.
    cb = fig.colorbar(rp.plt.cm.ScalarMappable(norm=norm, cmap=rp.CMAP_DIV), cax=cax, orientation="horizontal")
    cb.set_label("Dimension score (mean of z-standardised indicators)"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5); cb.outline.set_linewidth(0.5)
    cb.set_ticks([-2, -1, 0, 1, 2]); cb.set_ticklabels(["$\\leq$ " + minus("-2"), minus("-1"), "0", "1", "$\\geq$ 2"])
    kuerzel = [f"{k}: {n[0].lower() + n[1:]}" for k, n in zip(rp.DIM_EN_CODES, rp.DIM_EN_NAMES)]
    fig.text(0.5, 1.2 / H, "      ".join(kuerzel[:3]) + "\n" + "      ".join(kuerzel[3:]), ha="center", va="bottom", fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.25)
    rp.pruefe_layout(fig, "FigA8")
    n = len(zeilen)
    rp.save(fig, "FigA8_robust_weak_signals_named" if namen else "FigA8_robust_weak_signal_profiles", breite, out_dir or OUT_DIR,
            note=f"{n} belastbare Weak Signals" + (" (auch bei verschobener Grenze)" if bel.get("mit_grenze") else "")
                 + (", mit Namen" if namen else ", mit Begriffen" if begriffe else ", ohne Begriffe"))
    # Profile fuer werte.json als Listen in der Reihenfolge der Ergebnisdateien (config.DIM_NAMES), wie bisher
    return {"topics": [{k: (list(z[k].values()) if k in ("profil", "median") else z[k]) for k in ("feld", "phase", "topic", "name", "m_ws", "margin", "profil", "median") + (("bezeichnung",) if namen else ())}
                       for z in zeilen], "farbskala": [-lim, lim],
            "belastbar_gesamt": bel["belastbar_gesamt"], "belastbar_konfiguration": bel["belastbar"], "gezeigt": n, "mit_grenze": bool(bel.get("mit_grenze")),
            "weak_signals_je_fenster": {f"{f}-{p_}": d["n_ws"] for (f, p_), d in je_fenster.items()},
            "ausserhalb_der_farbskala": int(sum(abs(v) > lim for z in zeilen for v in z["profil"].values()))}


# ------------------------------------------------------------------ Aufruf
def main() -> None:
    ap = argparse.ArgumentParser(description="Abbildungen ueber Felder, Fenster und Clusterungen (Research Policy)")
    ap.add_argument("--uebergaenge", default=None, help="uebergaenge_clusterungen_<feld>.csv aus uebergaenge_clusterungen.py")
    ap.add_argument("--matrizen", default=None, help="uebergaenge_clusterungen_<feld>.json zum selben Lauf wie --uebergaenge: FigT1 zusaetzlich mit der Erwartung bei "
                                                     "zufaelliger Paarung in Teil B")
    ap.add_argument("--phasenwahl", default=None, help="Ordner mit <feld>/phasenwahl_<feld>.json")
    ap.add_argument("--wiederkehr", default=None, help="wiederkehr_zusammenfassung.json (Spannen ueber die Clusterungen je Fenster)")
    ap.add_argument("--gruppe", default=None, help="Fenster fuer FigM, etwa quantum:3,quantum:4,pic:1 (ein bis drei)")
    ap.add_argument("--belastbar", default=None, help="wiederkehr_je_topic.csv (Spalte belastbar) fuer FigA8")
    ap.add_argument("--grenze", default=None, help="Ordner mit grenzverschiebung_<feld>_phasen.csv und _topics.csv: Eingabe fuer FigG1; FigA8 zeigt damit nur Topics, die auch "
                                                   "die verschobene Grenze ueberstehen")
    ap.add_argument("--nullmodell", action="store_true", help="FigN1 und FigN2 zeichnen: liest je Feld aus --felder nullmodel_summary_both_phases.csv und "
                                                              "klassenanteile_null.csv im Ergebnisordner des Felds (unter --daten)")
    ap.add_argument("--begriffe", action="store_true", help="FigA8 mit den fuehrenden Begriffen der Topics im Kopf (liest topic_keywords.csv; nur lokal)")
    ap.add_argument("--namen", default=None, help="Tabelle mit feld, phase, topic, name: FigA8 zusaetzlich mit diesen Namen statt der Nummern")
    ap.add_argument("--satz", default="haupttext", choices=("haupttext", "anhang", "alle"),
                    help="welche Abbildungen FigM zeichnet: Fig2, Fig2N und Fig3 bis Fig6, die des Anhangs (FigA2 bis FigA11 ohne FigA1 und FigA8) oder beide")
    ap.add_argument("--daten", default=None, help="Ordner, in dem die Ergebnisordner der Felder liegen (Standard: Pipeline-Ordner)")
    ap.add_argument("--felder", default="quantum,pic", help="Felder der Phasentabelle, kommagetrennt")
    ap.add_argument("--phasentabelle", default=None, help="Phasentabelle (Standard phasenschalter/phasen.json)")
    ap.add_argument("--only", default=None, help="kommagetrennte Praefixe, z. B. FigT1,FigW1")
    ap.add_argument("--layout", default="melden", choices=("aus", "melden", "streng"),
                    help="Pruefung des Layouts beim Speichern (rp_style.save): Befunde melden (Standard), die Abbildung abbrechen oder nicht pruefen")
    ap.add_argument("--out", default=None, help="Zielordner (Standard figures_felder/ im Pipeline-Ordner)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT_DIR
    tabelle = Path(a.phasentabelle) if a.phasentabelle else PHASENTABELLE
    felder = [f for f in a.felder.split(",") if f]
    nur = [x.strip() for x in a.only.split(",")] if a.only else None
    will = lambda name: nur is None or any(name.startswith(x) for x in nur)  # noqa: E731
    werte, gescheitert = {}, {}

    def zeichne(name, tun):
        """Eine gescheiterte Abbildung haelt die uebrigen nicht auf; sie steht am Ende in der Meldung und der Aufruf endet mit 1."""
        try:
            werte[name] = tun()
        except Exception as e:  # noqa: BLE001
            gescheitert[name] = f"{type(e).__name__}: {e}"
            print(f"  GESCHEITERT {name}: {gescheitert[name]}")
            rp.plt.close("all")

    bekannt = ("FigT1", "FigW1", "FigW2", "FigC1", "FigM", "FigA8", "FigG1", "FigB1", "FigN1", "FigN2")
    if not any(will(n_) for n_ in bekannt):                   # sonst entstuende kein Ordner, und der Aufruf scheiterte erst beim Schreiben
        print(f"Keine Abbildung gewaehlt: --only kennt {', '.join(bekannt)} (FigM zeichnet die Abbildungen des Manuskripts fuer die Gruppe, siehe --satz)")
        sys.exit(1)
    out.mkdir(parents=True, exist_ok=True)
    rp.LAYOUT = a.layout
    rp.LAYOUT_BEFUNDE.clear()
    print(f"Abbildungen nach {out} (Schrift {rp.active_font()})")
    if will("FigT1"):
        assert a.uebergaenge, "FigT1 braucht --uebergaenge"
        zeichne("FigT1", lambda: figT1_transitions(lade_uebergaenge(Path(a.uebergaenge)), out, tabelle))
        if a.matrizen:
            zeichne("FigT1_zufall", lambda: figT1_transitions(lade_zufall(lade_uebergaenge(Path(a.uebergaenge)), Path(a.uebergaenge), Path(a.matrizen)), out, tabelle, zufall=True))
    if will("FigW1") or will("FigW2"):
        assert a.phasenwahl, "FigW1 und FigW2 brauchen --phasenwahl"
        if will("FigW1"):
            zeichne("FigW1", lambda: figW1_corpora_windows(lade_phasenwahl(Path(a.phasenwahl), felder), lade_fenster(felder, tabelle), out))
        if will("FigW2"):
            zeichne("FigW2", lambda: figW2_phase_selection(lade_phasenwahl(Path(a.phasenwahl), felder), out))
    if will("FigC1"):
        assert a.wiederkehr, "FigC1 braucht --wiederkehr"
        zeichne("FigC1", lambda: figC1_stability(lade_wiederkehr(Path(a.wiederkehr), tabelle), out))
        if a.grenze and a.gruppe:                             # mit den Ergebnissen anderer Einstellungen und verschobener Grenzen
            zeichne("FigC1_einstellungen", lambda: figC1_stability_and_settings(
                lade_wiederkehr(Path(a.wiederkehr), tabelle), lade_einstellungen(lade_gruppe(a.gruppe, tabelle, Path(a.daten) if a.daten else BASE_DIR), lade_grenzverschiebung(Path(a.grenze), felder, tabelle)), out))
    if will("FigM"):
        assert a.gruppe, "FigM braucht --gruppe"
        satz = {"haupttext": HAUPTTEXT, "anhang": ANHANG, "alle": HAUPTTEXT + ANHANG}[a.satz]
        zeichne("FigM", lambda: figM_manuskript_ueber_felder(lade_gruppe(a.gruppe, tabelle, Path(a.daten) if a.daten else BASE_DIR), out, nur=satz))
    if will("FigG1") and not a.grenze and nur is None:        # wie FigA8: ohne --only und ohne die Eingabe bleibt die Abbildung aus
        print("  FigG1 nicht gezeichnet: --grenze nicht angegeben")
    elif will("FigG1"):
        assert a.grenze, "FigG1 braucht --grenze"
        zeichne("FigG1", lambda: figG1_boundary_shift(lade_grenzverschiebung(Path(a.grenze), felder, tabelle), out))
    if will("FigA8") and not a.belastbar and nur is None:     # ohne --only und ohne die Tabelle: FigA8 bleibt aus, die uebrigen Aufrufe aendern sich nicht
        print("  FigA8 nicht gezeichnet: --belastbar nicht angegeben")
    elif will("FigA8"):
        assert a.belastbar, "FigA8 braucht --belastbar"
        zeichne("FigA8", lambda: figA8_robust_weak_signals(lade_belastbare(Path(a.belastbar), Path(a.grenze) if a.grenze else None), tabelle,
                                                           Path(a.daten) if a.daten else BASE_DIR, out, begriffe=a.begriffe))
        if a.namen:
            zeichne("FigA8_namen", lambda: figA8_robust_weak_signals(lade_belastbare(Path(a.belastbar), Path(a.grenze) if a.grenze else None), tabelle,
                                                                     Path(a.daten) if a.daten else BASE_DIR, out, namen=lade_namen(Path(a.namen))))
    if will("FigB1") and not a.belastbar and nur is None:
        print("  FigB1 nicht gezeichnet: --belastbar nicht angegeben")
    elif will("FigB1"):
        assert a.belastbar, "FigB1 braucht --belastbar"
        zeichne("FigB1", lambda: figB1_membership_bands(lade_belastbare(Path(a.belastbar), Path(a.grenze) if a.grenze else None, konfiguration=None), tabelle,
                                                        Path(a.daten) if a.daten else BASE_DIR, out))
    if (will("FigN1") or will("FigN2")) and not a.nullmodell and nur is None:
        print("  FigN1 und FigN2 nicht gezeichnet: --nullmodell nicht angegeben")
    elif will("FigN1") or will("FigN2"):
        nm_ = None
        try:
            nm_ = lade_nullmodell(felder, tabelle, Path(a.daten) if a.daten else BASE_DIR)
        except Exception as e:  # noqa: BLE001
            for name in [n_ for n_ in ("FigN1", "FigN2") if will(n_)]:
                gescheitert[name] = f"{type(e).__name__}: {e}"
                print(f"  GESCHEITERT {name}: {gescheitert[name]}")
        if nm_ is not None and will("FigN1"):
            zeichne("FigN1", lambda: figN1_null_model(nm_, out))
        if nm_ is not None and will("FigN2"):
            zeichne("FigN2", lambda: figN2_configuration_shares_null(nm_, out))
    rp.write_manifest(out)
    (out / "werte.json").write_text(json.dumps(werte, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)), encoding="utf-8")
    n_abb = len(rp._MANIFEST) + len(werte.get("FigM", {}).get("abbildungen", []))
    entfallen = werte.get("FigM", {}).get("entfallen", [])
    if a.layout != "aus":
        mit = {k: len(v) for k, v in rp.LAYOUT_BEFUNDE.items() if v}
        print(f"Layout: {len(rp.LAYOUT_BEFUNDE)} Abbildungen geprueft, {len(mit)} mit Befunden" + (": " + ", ".join(f"{k} ({v})" for k, v in mit.items()) if mit else ""))
    print(f"fertig: {n_abb} Abbildungen" + (f" ({', '.join(entfallen)} entfallen)" if entfallen else "") + f", gezeichnete Zahlen in {out / 'werte.json'}")
    if gescheitert:
        print(f"NICHT GEZEICHNET: {', '.join(gescheitert)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
