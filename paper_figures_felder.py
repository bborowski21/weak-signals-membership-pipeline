"""paper_figures_felder.py

Abbildungen ueber Felder, Fenster und Clusterungen hinweg im Stil fuer Research Policy (rp_style.py). Die Abbildungen
je Paar benachbarter Phasen zeichnet paper_figures_rp.py; hier stehen die Abbildungen, die mehrere Fenster, beide
Felder oder mehrere Clusterungen zugleich zeigen. Gelesen werden nur Ergebnisdateien mit Zahlen:

  --uebergaenge  Tabelle je Clusterung aus uebergaenge_clusterungen.py (uebergaenge_clusterungen_<feld>.csv)
  --phasenwahl   Ordner mit <feld>/phasenwahl_<feld>.json aus phasenschalter/phasenwahl.py (ab 1.2, mit Eichung)
  --wiederkehr   Zusammenfassung der Clusterungen je Fenster (wiederkehr_zusammenfassung.json): Spannen ueber die
                 Clusterungen als kleinster Wert, Median, groesster Wert
  --gruppe       Fenster aus der Phasentabelle, auch aus verschiedenen Feldern, etwa quantum:3,quantum:4,pic:1; dazu
                 --daten ORDNER (der Ordner, in dem die Ergebnisordner der Felder liegen; Standard: Pipeline-Ordner).
                 Gelesen werden je Fenster signal_memberships.csv, dimension_scores.csv, efa_summary.json und
                 efa_pattern_<k>f.csv
  Phasentabelle  phasenschalter/phasen.json (Fenster und Publikationen der Felder)

Abbildungen (Auswahlnamen fuer --only):
  FigT1 transitions_across_clusterings   Uebergaenge zwischen benachbarten Fenstern: Hauptlauf, Clusterungen mit
                                         anderen Startwerten und zufaellige Paarung; Verbleib der Weak Signals
  FigW1 corpora_and_windows              Publikationen je Jahr in beiden Feldern mit den Fenstern (Haupttext)
  FigW2 phase_selection                  Phasenwahl je Feld: Jahreswerte, angepasster Verlauf, Bruchjahre mit
                                         Intervallen, Wachstumsraten mit geeichten Intervallen (Supplement)
  FigC1 stability_across_clusterings     Stabilitaet bei neuer Clusterung je Fenster: Topics, die wieder entstehen,
                                         und Anteile der vier Konfigurationen im Hauptlauf und ueber die Clusterungen
  FigM  Fig2, Fig3 und Fig6 des Manuskripts fuer die Fenster aus --gruppe nebeneinander (Margin, Profile der
                                         Konfigurationen, Ladungen); gezeichnet von paper_figures_rp.py, mit den Namen
                                         der Fenster nach Feld und Jahren. Zielordner: <out>/gruppe_<fenster>

Jede Funktion gibt die gezeichneten Zahlen zurueck (fuer Tests und fuer die Pruefung gegen die Quellen).

Aufruf:  python3 paper_figures_felder.py --uebergaenge PFAD.csv --phasenwahl ORDNER --wiederkehr PFAD.json
                                         [--gruppe quantum:3,quantum:4,pic:1 [--daten ORDNER]]
                                         [--felder quantum,pic] [--only FigT1,FigW1] [--out figures_felder]
"""
from __future__ import annotations

import argparse
import json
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
SPANNE_GRAU = "#c9c9c9"            # Spanne einer Reihe ohne eigene Farbe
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
            a = e["anteile"][rp.CLASS_EN[k]]
            sp, lauf = spanne(a["clusterungen"]), 100.0 * float(a["hauptlauf"])
            klar = lauf < sp[0] - 0.02 or lauf > sp[2] + 0.02 or sp[0] + 0.02 < lauf < sp[2] - 0.02      # jenseits der Rundung auf vier Stellen
            assert not klar or bool(a["im_bereich"]) == (sp[0] <= lauf <= sp[2]), f"{feld} {nr} {k}: Angabe im_bereich passt nicht zu den Werten"
            anteile[k] = {"lauf": lauf, "spanne": sp, "im_bereich": bool(a["im_bereich"])}
        aus.append({"feld": feld, "nr": nr, "jahre": jahre, "topics": int(e["topics"]), "clusterungen": int(e["clusterungen"]),
                    "wieder": spanne(e["wieder_entstanden"]), "gleich": spanne(e["davon_gleiche_konfiguration"]), "anteile": anteile})
    return aus


# ------------------------------------------------------------------ FigT1
def figT1_transitions(ueb: dict, out_dir: Path = None, tabelle: Path = None) -> dict:
    """Uebergaenge zwischen benachbarten Fenstern ueber die Clusterungen.

    (A) Anteil der Paare, die ihre Konfiguration behalten: Hauptlauf, Clusterungen, zufaellige Paarung.
    (B) Verbleib der Weak Signals mit Partner im Paar mit Urteil (beide Fenster mit mindestens 50 Topics); gibt es mehrere solche
        Paare, das spaeteste. Hat kein Paar zwei grosse Fenster, entfaellt (B) und die Abbildung zeigt nur (A)."""
    paare = sorted(ueb)
    mit_urteil = [p for p in paare if ueb[p]["urteil"]]
    pu = mit_urteil[-1] if mit_urteil else None
    fenster = _fenster_der_paare(paare, ueb[paare[0]]["feld"] or "quantum", tabelle or PHASENTABELLE)
    breite = "double" if pu else "mid"
    if pu:
        fig, (axa, axb) = rp.figure("double", height_mm=78, ncols=2, gridspec_kw={"width_ratios": [1.22, 1.0]})
        fig.subplots_adjust(left=0.062, right=0.985, top=0.86, bottom=0.20, wspace=0.27)
    else:
        fig, axa = rp.figure("mid", height_mm=78)
        fig.subplots_adjust(left=0.085, right=0.98, top=0.86, bottom=0.20)
    punkt = 4.2

    # ---- (A)
    oben = max(max(ueb[p]["gleich"].max(), ueb[p]["gleich_lauf"], ueb[p]["band"][1]) for p in paare)
    ymax = 10.0 * np.ceil((oben + 9.0) / 10.0)
    axa.set_xlim(-0.6, len(paare) - 0.4)
    axa.set_ylim(0, ymax)
    nah, schritt = _masse(axa, punkt * 1.02)
    werte = {"A": {}, "B": {}}
    for i, p in enumerate(paare):
        u = ueb[p]
        axa.add_patch(mpatches.Rectangle((i - 0.40, u["band"][0]), 0.80, u["band"][1] - u["band"][0], facecolor=BAND_GRAU, edgecolor="none", zorder=1))
        axa.plot([i - 0.40, i + 0.40], [u["erwartet"]] * 2, color=rp.REF_LINE, lw=0.9, zorder=2)
        dx = schwarm(u["gleich"], nah, schritt, 0.22)
        axa.scatter(i + 0.10 + dx, u["gleich"], s=punkt ** 2, marker="o", facecolor=rp.NEUTRAL_FILL, edgecolor="white", linewidth=0.4, zorder=4)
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
        ymaxb = 10.0 * np.ceil((obenb + 4.0) / 10.0)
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
            axb.text(i + 0.40, med, f"{med:.0f}%", ha="left", va="center", fontsize=rp.FS["annot"], color=rp.TEXT)
            axb.scatter([i - 0.30], [u["ws_lauf"][k]], s=(punkt * 1.25) ** 2, marker="D", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=5)
            werte["B"][k] = {"lauf": u["ws_lauf"][k], "median": med, "min": float(v.min()), "max": float(v.max())}
        werte["B"]["paar"] = pu
        axb.set_xticks(range(len(ZIEL)))
        axb.set_xticklabels([rp.CLASS_EN[name] for _, name in ZIEL])
        axb.tick_params(axis="x", length=0, pad=3)
        f1, f2 = fenster[pu] if fenster[pu] else ((0, 0), (0, 0))
        axb.set_xlabel(f"Configuration of the partner topic in {jahre_text(*f2)}", labelpad=5)
        axb.set_ylabel(f"Weak Signals of {jahre_text(*f1)}\nwith a partner topic (%)", linespacing=1.2)
        axb.yaxis.set_major_locator(FixedLocator(np.arange(0, ymaxb + 1, 10)))
        rp.grid(axb, "y")
        rp.panel(axb, "B")
    else:
        werte["B"] = None

    # ---- Legende ueber beiden Feldern
    ncl = ueb[paare[0]]["n_clusterungen"]
    griffe = [Line2D([0], [0], color="none", marker="D", markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.5, markersize=punkt * 1.25, label="Main run"),
              Line2D([0], [0], color="none", marker="o", markerfacecolor=rp.NEUTRAL_FILL, markeredgecolor="white", markeredgewidth=0.4, markersize=punkt,
                     label=f"Clusterings with other UMAP seeds ($n$ = {ncl})")]
    if pu:
        griffe += [Line2D([0], [0], color=rp.TEXT, lw=1.0, label="Median of the clusterings (B)"), _BandGriff(label="Random pairing: expectation and 95% range (A)")]
    else:
        griffe += [_BandGriff(label="Random pairing: expectation and 95% range")]
    fig.legend(handles=griffe, loc="upper center", ncol=len(griffe), bbox_to_anchor=(0.53, 1.0), columnspacing=1.6, handler_map={_BandGriff: _BandZeichner()})
    pruefe_layout(fig, "FigT1")
    rp.save(fig, "FigT1_transitions_across_clusterings", breite, out_dir or OUT_DIR,
            note=f"Paare {', '.join(paare)}; " + (f"Verbleib der Weak Signals fuer Paar {pu}" if pu else "kein Paar mit zwei grossen Fenstern, ohne (B)"))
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
        ax.plot(x, y, color=rp.TEXT, lw=0.9, marker="o", markersize=2.6, markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.3, zorder=3)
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
        ax.scatter(d["jahre"][vor], d["publikationen"][vor], s=9, marker="o", facecolor="white", edgecolor=rp.NEUTRAL_EDGE, linewidth=0.6, zorder=3)
        ax.plot(d["anpassung_jahre"], d["anpassung_mittel"], color=rp.TEXT, lw=1.0, zorder=3)
        ax.scatter(d["jahre"][drin], d["publikationen"][drin], s=10, marker="o", facecolor=rp.NEUTRAL_FILL, edgecolor="white", linewidth=0.35, zorder=4)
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
            axr.fill_between([ab["von"], ab["bis"]], [ab["intervall"][0]] * 2, [ab["intervall"][1]] * 2, color="#c6d7ea", lw=0, zorder=2)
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
    griffe = [Line2D([0], [0], color="none", marker="o", markerfacecolor=rp.NEUTRAL_FILL, markeredgecolor="white", markeredgewidth=0.35, markersize=3.6, label="Publications per year"),
              Line2D([0], [0], color="none", marker="o", markerfacecolor="white", markeredgecolor=rp.NEUTRAL_EDGE, markeredgewidth=0.6, markersize=3.4, label="Not in the fit"),
              Line2D([0], [0], color=rp.TEXT, lw=1.0, label="Fitted joinpoint model"),
              mpatches.Patch(facecolor=BAND_GRAU, edgecolor="none", label="Break year: 95% interval"),
              mpatches.Patch(facecolor="#c6d7ea", edgecolor="none", label="Growth rate: calibrated 95% interval")]
    fig.legend(handles=griffe, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0), columnspacing=1.3)
    fig.align_ylabels(axes[:, 0])
    pruefe_layout(fig, "FigW2")
    rp.save(fig, "FigW2_phase_selection", "double", out_dir or OUT_DIR, note="Phasenwahl mit geeichten Intervallen der Wachstumsraten")
    return werte


# ------------------------------------------------------------------ FigC1
def figC1_stability(wk: list, out_dir: Path = None) -> dict:
    """Stabilitaet bei neuer Clusterung, eine Zeile je Fenster.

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
    axa.set_ylim(n - 0.5, -0.5)
    wechsel = [i for i in range(1, n) if wk[i]["feld"] != wk[i - 1]["feld"]]
    werte = {}

    # ---- (A)
    axa.set_xlim(0, 100)
    for i, e in enumerate(wk):
        for reihe, y, linie, marke in (("wieder", i - ab, hell(rp.NEUTRAL_FILL), dict(marker="o", facecolor=rp.NEUTRAL_FILL, edgecolor="white", linewidth=0.4, s=punkt ** 2)),
                                       ("gleich", i + ab, SPANNE_GRAU, dict(marker="s", facecolor="white", edgecolor=rp.TEXT, linewidth=0.8, s=(punkt * 0.86) ** 2))):
            lo, med, hi = e[reihe]
            axa.plot([lo, hi], [y, y], color=linie, lw=breite, solid_capstyle="butt", zorder=2)
            axa.scatter([med], [y], zorder=4, **marke)
            axa.text(lo - 2.2, y, f"{med:.0f}", ha="right", va="center", fontsize=rp.FS["annot"], color=rp.TEXT)
    axa.set_yticks(range(n))
    axa.set_yticklabels([f"{FELD_KURZ.get(e['feld'], e['feld'])}, {jahre_text(*e['jahre']) if e['jahre'] else 'window ' + str(e['nr'])}\n{e['topics']} topics" for e in wk],
                        linespacing=1.2)
    axa.tick_params(axis="y", length=0, pad=4)
    axa.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    axa.set_xlabel("Share (%)")
    rp.grid(axa, "x")
    rp.panel(axa, "A", x=-0.015)
    feldname(axa, "Re-emerging topics")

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
    for ax in [axa] + axb:
        for i in wechsel:                                    # Linie zwischen den Feldern
            ax.axhline(i - 0.5, color=rp.REF_LINE, lw=0.5, zorder=1)
    for i, e in enumerate(wk):
        werte[f"{e['feld']}-{e['nr']}"] = {"topics": e["topics"], "jahre": e["jahre"], "wieder": e["wieder"], "gleich": e["gleich"],
                                             "anteile": {rp.CLASS_EN[k]: e["anteile"][k] for k in rp.CLASS_ORDER}}
    werte["clusterungen"] = ncl
    werte["ausserhalb"] = sum(1 for e in wk for a in e["anteile"].values() if not a["im_bereich"])

    # ---- gemeinsame Achsenbeschriftung der vier Konfigurationen, Hinweis zur Lesart, Legende
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    grund = axa.xaxis.label.get_window_extent(r).y0 / fig.bbox.height
    mitte = (axb[0].get_position().x0 + axb[-1].get_position().x1) / 2.0
    fig.text(mitte, grund, "Topics with this strongest configuration (%)", ha="center", va="bottom", fontsize=rp.FS["label"], color=rp.TEXT)
    fig.text(0.008, 2.2 / hoehe, f"Marks: median. Bars: range\nof the {ncl} clusterings.", ha="left", va="bottom", fontsize=rp.FS["annot"], color=rp.TEXT_MUTED,
             style="italic", linespacing=1.2)
    griffe = [Line2D([0], [0], color=hell(rp.NEUTRAL_FILL), lw=breite, marker="o", markerfacecolor=rp.NEUTRAL_FILL, markeredgecolor="white", markeredgewidth=0.4, markersize=punkt,
                     label="Topics of the main run that re-emerge (A)"),
              Line2D([0], [0], color=SPANNE_GRAU, lw=breite, marker="s", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.8, markersize=punkt * 0.86,
                     label="Re-emerged topics with the same strongest configuration (A)"),
              Line2D([0], [0], color="none", marker="D", markerfacecolor=rp.TEXT, markeredgecolor="white", markeredgewidth=0.5, markersize=punkt * 1.2, label="Main run (B)"),
              Line2D([0], [0], color=SPANNE_GRAU, lw=breite, marker="o", markerfacecolor="#8f8f8f", markeredgecolor="#4d4d4d", markeredgewidth=0.4, markersize=punkt,
                     label=f"Clusterings with other UMAP seeds ($n$ = {ncl}) (B)")]
    fig.legend(handles=griffe, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0), columnspacing=2.0, handlelength=2.2)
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


def figM_manuskript_ueber_felder(fenster: list, out_dir: Path = None, nur=("Fig2", "Fig3", "Fig6")) -> dict:
    """Fig2 (Margin), Fig3 (Profile der Konfigurationen) und Fig6 (Ladungen) des Manuskripts fuer Fenster aus verschiedenen
    Feldern nebeneinander. Gezeichnet wird mit den Funktionen aus paper_figures_rp.py, damit die Abbildungen je Paar und die
    ueber Felder hinweg gleich aussehen. Begriffe der Topics werden nicht gelesen. Die Rueckgabe nennt unter "abbildungen", was
    gezeichnet wurde, und unter "entfallen", was verlangt war und nicht gezeichnet wurde (etwa Fig6, wenn kein Fenster Faktoren hat;
    eine fruehere Fassung im Ordner loescht paper_figures_rp.py dann)."""
    import paper_figures_rp as pr
    ziel = Path(out_dir or OUT_DIR) / gruppenname(fenster)
    pr.PHASES = {i: {"dir": f["ordner"], "years": f["jahre"], "nr": f["nr"], "feld": f["kurz"]} for i, f in enumerate(fenster, start=1)}
    pr.FENSTER = tuple(pr.PHASES)
    pr.OUT_DIR = ziel
    for i in pr.FENSTER:
        fehlt = [n for n in ("signal_memberships.csv", "dimension_scores.csv", "efa_summary.json") if not (pr.PHASES[i]["dir"] / n).is_file()]
        if fehlt:
            raise FileNotFoundError(f"{pr.phase_label(i)}: {', '.join(fehlt)} fehlt in {pr.PHASES[i]['dir']}")
    data = {i: pr.load_phase(i, begriffe=False) for i in pr.FENSTER}
    jobs = {"Fig2": lambda: pr.fig2_margin_distribution(data), "Fig3": lambda: pr.fig3_class_profiles(data), "Fig6": pr.fig6_efa_loadings}
    unbekannt = [n for n in nur if n not in jobs]
    assert not unbekannt, f"ueber Felder hinweg gibt es nur {', '.join(jobs)}; verlangt: {', '.join(unbekannt)}"
    bisher = list(rp._MANIFEST)                              # das Manifest des Ordners nennt nur die Abbildungen dieser Gruppe
    rp._MANIFEST[:] = []
    try:
        for n in nur:
            jobs[n]()
        gezeichnet = [n for n in nur if any(z["file"].startswith(n + "_") for z in rp._MANIFEST)]
        for zeile in rp._MANIFEST:
            zeile["note"] = (zeile.get("note") + "; " if zeile.get("note") else "") + "Fenster: " + ", ".join(pr.phase_label(i) for i in pr.FENSTER)
        rp.write_manifest(ziel)
    finally:
        rp._MANIFEST[:] = bisher
    werte = {"gruppe": [f"{f['feld']}:{f['nr']}" for f in fenster], "ordner": ziel.name, "abbildungen": gezeichnet,
             "entfallen": [n for n in nur if n not in gezeichnet], "fenster": {}}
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
            "konfigurationen": {rp.CLASS_EN[c]: int((df["signal_type"] == c).sum()) for c in rp.CLASS_ORDER},
            "profile": {rp.CLASS_EN[c]: [round(float(x), 6) for x in df[df["signal_type"] == c][pr.DIM_NAMES].mean()] for c in rp.CLASS_ORDER
                        if (df["signal_type"] == c).any()},
            "faktoren": k, "kmo": efa.get("kmo"),
            "ladungen": {str(z): [round(float(x), 6) for x in lad.loc[z]] for z in lad.index} if mit else None}
    return werte


# ------------------------------------------------------------------ Aufruf
def main() -> None:
    ap = argparse.ArgumentParser(description="Abbildungen ueber Felder, Fenster und Clusterungen (Research Policy)")
    ap.add_argument("--uebergaenge", default=None, help="uebergaenge_clusterungen_<feld>.csv aus uebergaenge_clusterungen.py")
    ap.add_argument("--phasenwahl", default=None, help="Ordner mit <feld>/phasenwahl_<feld>.json")
    ap.add_argument("--wiederkehr", default=None, help="wiederkehr_zusammenfassung.json (Spannen ueber die Clusterungen je Fenster)")
    ap.add_argument("--gruppe", default=None, help="Fenster fuer FigM, etwa quantum:3,quantum:4,pic:1")
    ap.add_argument("--daten", default=None, help="Ordner, in dem die Ergebnisordner der Felder liegen (Standard: Pipeline-Ordner)")
    ap.add_argument("--felder", default="quantum,pic", help="Felder der Phasentabelle, kommagetrennt")
    ap.add_argument("--phasentabelle", default=None, help="Phasentabelle (Standard phasenschalter/phasen.json)")
    ap.add_argument("--only", default=None, help="kommagetrennte Praefixe, z. B. FigT1,FigW1")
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

    print(f"Abbildungen nach {out} (Schrift {rp.active_font()})")
    if will("FigT1"):
        assert a.uebergaenge, "FigT1 braucht --uebergaenge"
        zeichne("FigT1", lambda: figT1_transitions(lade_uebergaenge(Path(a.uebergaenge)), out, tabelle))
    if will("FigW1") or will("FigW2"):
        assert a.phasenwahl, "FigW1 und FigW2 brauchen --phasenwahl"
        if will("FigW1"):
            zeichne("FigW1", lambda: figW1_corpora_windows(lade_phasenwahl(Path(a.phasenwahl), felder), lade_fenster(felder, tabelle), out))
        if will("FigW2"):
            zeichne("FigW2", lambda: figW2_phase_selection(lade_phasenwahl(Path(a.phasenwahl), felder), out))
    if will("FigC1"):
        assert a.wiederkehr, "FigC1 braucht --wiederkehr"
        zeichne("FigC1", lambda: figC1_stability(lade_wiederkehr(Path(a.wiederkehr), tabelle), out))
    if will("FigM"):
        assert a.gruppe, "FigM braucht --gruppe"
        zeichne("FigM", lambda: figM_manuskript_ueber_felder(lade_gruppe(a.gruppe, tabelle, Path(a.daten) if a.daten else BASE_DIR), out))
    rp.write_manifest(out)
    (out / "werte.json").write_text(json.dumps(werte, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)), encoding="utf-8")
    n_abb = len(rp._MANIFEST) + len(werte.get("FigM", {}).get("abbildungen", []))
    entfallen = werte.get("FigM", {}).get("entfallen", [])
    print(f"fertig: {n_abb} Abbildungen" + (f" ({', '.join(entfallen)} entfallen)" if entfallen else "") + f", gezeichnete Zahlen in {out / 'werte.json'}")
    if gescheitert:
        print(f"NICHT GEZEICHNET: {', '.join(gescheitert)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
