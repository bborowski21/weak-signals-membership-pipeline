"""paper_figures_rp.py

Abbildungen des Manuskripts im Stil für Research Policy (Elsevier); Stil, Palette und Zweitkodierung in
rp_style.py. Liest nur vorhandene Artefakte (output_phase1/, output_phase2/, output_cross_phase/, optional
perturbation_*.csv) und schreibt je Abbildung PDF (Vektor, exakte Endbreite), TIFF (RGB, LZW, 600 dpi), PNG
(Sichtprobe, 300 dpi) und eine Graustufenprobe, dazu manifest.csv und palette.json. Seit v2.4.1 ist dies die
Fassung, mit der die Abbildungen des Manuskripts gebaut sind (bis v2.4 lag sie außerhalb des Repos, FigA9 kam
aus der älteren Repo-Fassung; deren Geometrie, 140 x 110 mm, steht jetzt hier).

Abbildungen (Auswahlnamen für --only und Dateinamen wie im Manuskript):
  Haupttext   Fig1 configuration_profiles, Fig2 margin_distribution, Fig3 class_profiles,
              Fig4 ws_reference_coherence, Fig5 perturbation_flip_vs_margin, Fig6 efa_pattern_loadings
  Anhang A    FigA1 temporal_evolution, FigA2 extended_tem, FigA3 scree_parallel_analysis,
              FigA4 factor_correlations, FigA5a/b indicator_correlations, FigA6 dimension_heatmap,
              FigA7 membership_heatmap, FigA8a/b ws_detail_radars, FigA9 structure_compare_phases,
              FigA10 topic_quality_boxplots, FigA11 perturbation_flip_by_margin_class
  Supplement  FigS1 model_interface (Abbildung S16 zeichnet make_figS16.py)
  Nicht im Manuskript  FigP1 migration_sankey, FigP2 membership_shift, FigP3 signature_scatter

Fenster: Ohne Zutun gilt das Paar des berichteten Laufs, benannt nach der Nummer der Phase. Setzt der Aufrufer in PHASES einen
Kurznamen des Felds (feld='QC'), heissen die Fenster nach Feld und Jahren. Fig2, Fig3 und Fig6 zeichnen ein bis drei Fenster
(FENSTER); ueber Felder hinweg ruft paper_figures_felder.py sie auf (--gruppe).

Pruefung des Layouts (--layout, Standard melden): Vor dem Speichern prueft rp_style jede Abbildung darauf, ob ein Text ueber
den Rand ragt, zwei Texte einander ueberdecken oder Daten ausserhalb ihrer Achse liegen (eine Radarlinie ueber der Radialachse,
Punkte ausserhalb der Grenzen). Befunde stehen in der Ausgabe (LAYOUT ...) und als Zahl in der Spalte layout von manifest.csv;
bei Abbildungen mit Begriffen von Topics (FigA8) nennt die Ausgabe nur Zahlen. "streng" bricht eine Abbildung mit Befund ab,
"aus" prueft nicht. Achsen mit festen Grenzen wachsen, wenn die Werte nicht hineinpassen (Fig3, Fig5, FigA8, FigA9, FigA11).
In den Radaren liegen die Ringwerte unter den Daten: ein Profil ist immer ganz zu sehen.

Aufruf:  python3 paper_figures_rp.py [--run-dir LAUFORDNER] [--only Fig2,FigA3] [--perturbation-dir PFAD]
                                     [--out figures_rp] [--layout aus|melden|streng]
"""
from __future__ import annotations

import argparse
import json
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MPath
from matplotlib.ticker import MaxNLocator, FixedLocator, MultipleLocator

warnings.filterwarnings("ignore")

import rp_style as rp
import config
from config import BASE_DIR, INDICATOR_DIMENSIONS, SIGNAL_NAMES
import indikatoren

P1_DIR = BASE_DIR / "output_phase1"
P2_DIR = BASE_DIR / "output_phase2"
CROSS_DIR = BASE_DIR / "output_cross_phase"
OUT_DIR = BASE_DIR / "figures_rp"
PERT_DIR: Path | None = None
LAUF: str | None = None                            # Laufkennung fuer das Manifest (der Treiber setzt sie bei neuen Feldern)

# Das Paar benachbarter Phasen: Schluessel 1 und 2 sind die Stellen im Paar; Nummer und Jahre der Phase setzt der
# Aufrufer aus der Phasentabelle (phasenschalter/felder_lauf.py), ohne ihn gilt das Paar des berichteten Laufs.
PHASES = {1: {"dir": P1_DIR, "years": (2000, 2015), "nr": 1}, 2: {"dir": P2_DIR, "years": (2016, 2025), "nr": 2}}
# Die gezeigten Fenster (Schluessel von PHASES). Die Abbildungen je Paar zeigen immer zwei. Fig2, Fig3 und Fig6 zeichnen auch
# eines oder drei, etwa zwei Phasen eines Felds neben einer Phase eines anderen (paper_figures_felder.py, --gruppe).
FENSTER = (1, 2)
ZAHLWORT = {16: "Sixteen", 18: "Eighteen"}
ZAHLWORT_KLEIN = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def phase_nr(ph: int) -> int:
    return PHASES[ph].get("nr", ph)


def phase_feld(ph: int):
    """Kurzname des Felds (QC, PIC), wenn der Aufrufer ihn setzt. Dann heissen die Fenster nach Feld und Jahren statt
    nach der Nummer der Phase (Entscheidung vom 24.12.2026). Ohne ihn bleibt alles wie im berichteten Lauf."""
    return PHASES[ph].get("feld") or None


def phase_label(ph: int) -> str:
    y0, y1 = PHASES[ph]["years"]
    if phase_feld(ph):
        return f"{phase_feld(ph)}, {y0} to {y1}"
    return f"Phase {phase_nr(ph)} ({y0} to {y1})"


def phase_label_n(ph: int, n: int) -> str:
    y0, y1 = PHASES[ph]["years"]
    if phase_feld(ph):
        return f"{phase_feld(ph)}\n{y0} to {y1}\n$n$ = {n}"
    return f"Phase {phase_nr(ph)}\n({y0} to {y1})\n$n$ = {n}"


def phase_kurz(ph: int) -> str:
    """Kurzname fuer Achsen und Differenzen: 'Phase 2' wie bisher, mit Feld die Jahre."""
    y0, y1 = PHASES[ph]["years"]
    return f"{y0} to {y1}" if phase_feld(ph) else f"Phase {phase_nr(ph)}"


def fenster_der_abbildung(datei: str) -> str:
    """Die Fenster, die eine Abbildung zeigt, fuer das Manifest: beide des Paars, bei FigA5a, FigA8a und ihren Geschwistern
    nur das eigene; die Schemata Fig1 und FigS1 zeigen keine Daten."""
    kopf = datei.split("_")[0]
    if kopf in ("Fig1", "FigS1"):
        return ""
    if kopf[:-1] in ("FigA5", "FigA8") and kopf[-1] in "abc":
        ph = "abc".index(kopf[-1]) + 1
        return phase_label(ph) if ph in PHASES else ""
    return "; ".join(phase_label(ph) for ph in FENSTER)


def referenz_faktoren(ph: int) -> int:
    """Zahl der Faktoren der Referenzloesung der EFA dieser Phase (efa_summary.json)."""
    return int(json.loads((PHASES[ph]["dir"] / "efa_summary.json").read_text())["n_reference"])


def phasen_mit_ladungen(name: str) -> list:
    """Die Phasen des Paars, fuer die Schritt 3 Faktoren gerechnet hat. Nach den neuen Rechenregeln fehlen sie, wenn der KMO
    unter der Schwelle liegt (loadings_reported in efa_summary.json); die Abbildung zeigt dann nur die andere Phase."""
    mit = []
    for ph in FENSTER:
        s = json.loads((PHASES[ph]["dir"] / "efa_summary.json").read_text())
        if s.get("loadings_reported", True):
            mit.append(ph)
        else:
            print(f"  {name}: {phase_label(ph)} ohne Faktoren ({s.get('reason')})")
    if not mit:
        print(f"  {name} uebersprungen: keines der Fenster hat Faktoren")
        for f in OUT_DIR.rglob(f"{name}_*"):                  # keine fruehere Fassung stehen lassen
            f.unlink()
    return mit


MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]
MEMB_LABEL = dict(SIGNAL_NAMES)                    # Schluessel der Konfigurationen aus config; in den Abbildungen steht rp.CLASS_EN
CLS = rp.CLASS_ORDER
NOISE = [0.05, 0.10, 0.20]
NOISE_MARKER = {0.05: "o", 0.10: "s", 0.20: "^"}
NOISE_HATCH = {0.05: "", 0.10: "///", 0.20: "xx"}     # dicht genug fuer schmale Balken; bis zum 27.12.2026 "//" und "x"

# Reihenfolge der Dimensionen in den Abbildungen: rp.DIM_DE, wie in den Tabellen des Papers. Gelesen wird immer nach dem Namen, die
# Reihenfolge der Spalten in den Ergebnisdateien (config.DIM_NAMES) spielt keine Rolle.
DIM_NAMES = list(rp.DIM_DE)
assert sorted(DIM_NAMES) == sorted(config.DIM_NAMES), "rp_style und config nennen verschiedene Dimensionen"
# Radarachsen: identische Beschriftung in Fig1, Fig3 und FigA9 (Richtung im Namen, s. rp_style)
RADAR_NAME = {"PE": "Low\nperceptibility", "DI": "Low\ndiffusion", "DS": "Early developmental\nstage", "EO": "Epistemic\nopenness", "IP": "Impact\npotential"}
RADAR_LABELS = [RADAR_NAME[c] for c in rp.DIM_EN_CODES]                                                     # Zweispalter
RADAR_LABELS_NARROW = [RADAR_NAME[c].replace("Early developmental", "Early\ndevelopmental") for c in rp.DIM_EN_CODES]   # Einspalter
RADAR_A8_RANGE = (3.0, -1.5)   # (rmax, rmin) fuer FigA8a UND FigA8b, damit das Paar vergleichbar ist


# ------------------------------------------------------------------ Daten
def load_phase(ph: int, begriffe: bool = True) -> dict:
    """begriffe=False laesst die Begriffe der Topics aus (fuer Abbildungen, die nur Zahlen zeigen)."""
    d = PHASES[ph]["dir"]
    mem = pd.read_csv(d / "signal_memberships.csv", index_col=0)
    mem.index.name = "topic"
    mem["signal_type"] = mem[MEMB].idxmax(axis=1).map(MEMB_LABEL)
    mem["ws_distance"] = 1.0 - mem["m_ws"]
    dim = pd.read_csv(d / "dimension_scores.csv", index_col=0)
    dim.index.name = "topic"
    classified = mem.join(dim, how="left")
    if not begriffe:
        return {"classified": classified, "kw": {}, "dir": d}
    kw_df = indikatoren.begriffe(d)
    topic_kw = {tid: list(zip(g["keyword"].tolist(), g["score"].tolist())) for tid, g in kw_df.groupby("topic")}
    return {"classified": classified, "kw": topic_kw, "dir": d}


def counts_by_class(df: pd.DataFrame) -> dict:
    return {c: int((df["signal_type"] == c).sum()) for c in CLS}


def pert_paths(ph: int):
    """perturbation_topics.csv und perturbation_summary.csv fuer eine Phase (Pipeline-Ordner oder --perturbation-dir)."""
    cands = [PHASES[ph]["dir"]]
    if PERT_DIR is not None:
        cands += [PERT_DIR / f"phase{phase_nr(ph)}", PERT_DIR / f"output_phase{phase_nr(ph)}", PERT_DIR]
    for c in cands:
        if (c / "perturbation_topics.csv").exists():
            return c / "perturbation_topics.csv", c / "perturbation_summary.csv"
    return None, None


def set_run_dir(run: Path) -> None:
    """Liest alle Laufdaten aus einem Laufordner (output_phase1/2, output_cross_phase).

    Ersetzt das Setzen der Modulvariablen von aussen (so hat es der Treiber des
    Neulaufs vom 29./30.09. gemacht). Ohne --run-dir bleibt der Pipeline-Ordner.
    """
    global P1_DIR, P2_DIR, CROSS_DIR
    run = Path(run).resolve()
    P1_DIR, P2_DIR, CROSS_DIR = run / "output_phase1", run / "output_phase2", run / "output_cross_phase"
    PHASES[1]["dir"], PHASES[2]["dir"] = P1_DIR, P2_DIR


def margin_axis_upper(values, step: float = 0.05, floor: float = 0.55) -> float:
    """Obere Grenze einer Margin-Achse: naechstes Vielfaches von step ueber dem groessten Wert.

    30.09.: Die Grenze war fest (Fig2 0,55, Fig5 0,53). Im Neulauf hat P2 T251 die Margin
    0,586 und fehlte deshalb in beiden Abbildungen. Jetzt folgt die Achse den Daten, fuer
    beide Panels gleich, damit die Phasen vergleichbar bleiben; mindestens floor.
    """
    vmax = max(float(np.nanmax(np.asarray(v, dtype=float))) for v in values)
    return max(floor, float(np.ceil((vmax - 1e-9) / step) * step))


def lead_terms(words, n: int = 2, limit: int = 40) -> str:
    """Die n fuehrenden Begriffe eines Topics fuer einen Paneltitel, nie mitten im Wort gekuerzt.

    30.09.: Vorher wurde die Zeichenkette hart bei 30 Zeichen abgeschnitten
    ("T60: tomographic probability, tomog"). Passen die n Begriffe nicht in limit
    Zeichen, steht nur der erste da; ist schon der erste zu lang, wird an einer
    Wortgrenze gekuerzt.
    """
    words = [w for w in words if w][:n]
    s = ", ".join(words)
    if len(s) > limit and words:
        s = words[0]
    if len(s) > limit:
        s = textwrap.shorten(s, width=limit, placeholder=" ...")
    return s


def radar_axes(ax, labels, rmax=None, rmin=None, label_pad=4, codes=False):
    """Radarachse; die Achsenbeschriftung wird als eigene Textebene ueber alles gelegt.

    Bei einem Polarplot sitzen die Beschriftungen auf dem aeusseren Kreis. Als
    Achsenbeschriftung werden sie von Rahmen und Radialgitter durchschnitten, weil
    matplotlib beide nach der Achse zeichnet (betraf „Developmental stage" und
    „Impact potential"). Deshalb: Achsenbeschriftung abschalten und die Namen mit
    weisser Freistellflaeche und hoher Zeichenebene selbst setzen.
    """
    n = len(labels)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(ang)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=rp.FS["small"], colors=rp.TEXT_MUTED, length=0)
    ax.grid(color=rp.GRID, linewidth=0.4)
    ax.spines["polar"].set_color(rp.GRID)
    ax.spines["polar"].set_linewidth(0.6)
    ax.spines["polar"].set_zorder(1.5)         # unter den Ringwerten (rp.radial_ticks, 1.6): sonst laeuft der Aussenkreis durch den aeussersten Wert
    if rmax is not None:
        ax.set_ylim(rmin if rmin is not None else 0, rmax)
    r_out = ax.get_ylim()[1]
    off = label_pad + 3.0                      # Abstand in Punkten vom Aussenkreis
    for a, text in zip(ang, labels):
        phi = np.pi / 2 - a                    # Bildschirmwinkel (theta_offset pi/2, Richtung -1)
        cx, cy = np.cos(phi), np.sin(phi)
        ha = "left" if cx > 0.2 else ("right" if cx < -0.2 else "center")
        va = "bottom" if cy > 0.2 else ("top" if cy < -0.2 else "center")
        ax.annotate(text, xy=(a, r_out), xytext=(off * cx, off * cy), textcoords="offset points",
                    ha=ha, va=va, multialignment="center", clip_on=False, zorder=25,
                    fontsize=rp.FS["tick"] if codes else rp.FS["label"], color=rp.TEXT,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    for lab in ax.get_yticklabels():           # Radiuswerte ebenfalls freistellen
        lab.set_bbox(dict(facecolor="white", edgecolor="none", pad=1.0))
    return ang


def closed(vals):
    v = list(vals)
    return v + v[:1]


# ================================================================ HAUPTTEXT
FIG1_PROFILE = {k: [v[c] for c in rp.DIM_EN_CODES] for k, v in {  # ordinal 1 bis 5, stilisiert nach Thesis Kap. 3 (Framework-Schema)
    MEMB_LABEL["m_ws"]:    dict(EO=5.0, PE=4.7, DS=4.6, DI=4.2, IP=5.0),
    MEMB_LABEL["m_ec"]:    dict(EO=3.2, PE=3.2, DS=3.1, DI=2.7, IP=4.0),
    MEMB_LABEL["m_trend"]: dict(EO=1.2, PE=1.3, DS=1.3, DI=1.8, IP=3.5),   # IP 27.09.: ueber der Mitte, unter EC (Formel und Abb. 3)
}.items()}


def fig1_configuration_profiles() -> None:
    """Stilisierte Profile der Konfigurationen im Fuenf-Dimensionen-Raum (Konzeptabbildung, Schritt 2)."""
    labels = RADAR_LABELS_NARROW
    profiles = FIG1_PROFILE
    fig, ax = rp.figure("single", height_mm=88, polar=True)
    ang = radar_axes(ax, labels, rmax=5.2, label_pad=6)
    a = closed(ang)
    for c, vals in profiles.items():
        ax.plot(a, closed(vals), color=rp.CLASS_COLOR[c], ls=rp.CLASS_LS[c], lw=1.2, marker=rp.CLASS_MARKER[c],
                markersize=3.5, markerfacecolor=rp.CLASS_COLOR[c], markeredgecolor=rp.CLASS_EDGE[c], markeredgewidth=0.5,
                label=rp.CLASS_EN[c], zorder=3)
        ax.fill(a, closed(vals), color=rp.CLASS_COLOR[c], alpha=0.06, zorder=2)
    rp.radial_ticks(ax, [1, 2, 3, 4, 5], angle_deg=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, handlelength=2.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.20, right=0.795, top=0.88, bottom=0.17)
    # Bei 18 Grad lag die 1 auf der Linie von Trend (deren Radius dort 1,04) und die 4 an der Linie von Weak Signal (4,18):
    # die Ringwerte ruecken an die naechste Stelle, an der keiner von einer Linie gekreuzt wird.
    rp.ringwerte_freistellen(fig, [ax], bisher=18.0)
    rp.save(fig, "Fig1_configuration_profiles", "single", OUT_DIR, note="Konzeptabbildung, stilisierte Profile")


# --- Abbildung S1, eingesetzt am 07.09.2026 ---------------------------
# Schema der Schnittstelle zwischen Einheitenbildung und Indikatorschicht.
# Konzeptabbildung ohne Daten, wie fig1. Herleitung und Befunde im
# Kopfkommentar von figS1_model_interface.py.
def figS1_model_interface() -> None:
    """Schnittstelle zwischen Einheitenbildung und Indikatorschicht (Konzeptabbildung)."""
    fig, ax = rp.figure("mid", height_mm=112)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    FILL_IN = "#f2f2f2"
    FILL_STEP = "#ffffff"
    FILL_PASS = "#e6e6e6"
    FILL_OUT = "#f2f2f2"
    FILL_DESC = "#fafafa"
    EDGE = "#333333"

    def box(x, y, w, h, fill, ls="-", lw=0.6):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                       linewidth=lw, edgecolor=EDGE, facecolor=fill,
                                       linestyle=ls, zorder=2))

    def step(x, y, w, h, titel, detail, fill=FILL_STEP):
        box(x, y, w, h, fill)
        ax.text(x + w / 2, y + h * 0.66, titel, ha="center", va="center", zorder=3,
                fontsize=rp.FS["label"], color=rp.TEXT)
        ax.text(x + w / 2, y + h * 0.26, detail, ha="center", va="center", zorder=3,
                fontsize=rp.FS["small"], color=rp.TEXT_MUTED, linespacing=1.3)

    def arrow(x, y0, y1, lw=0.7, color=EDGE, scale=8):
        ax.annotate("", xy=(x, y1), xytext=(x, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw,
                                    shrinkA=0, shrinkB=0, mutation_scale=scale))

    # --- was hineingeht ------------------------------------------------
    box(26, 93, 48, 6, FILL_IN)
    ax.text(50, 96, "Bibliometric records", ha="center", va="center",
            fontsize=rp.FS["label"], color=rp.TEXT, zorder=3)
    arrow(50, 93, 89.5)

    # --- die Einheitenbildung, gestrichelt umrahmt ----------------------
    # facecolor "none": eine weisse Fuellung wuerde die Pfeile zwischen den
    # Schritten verdecken, weil der Rahmen nach ihnen liegt.
    ax.add_patch(mpatches.FancyBboxPatch((3, 45), 94, 44, boxstyle="round,pad=0,rounding_size=1.0",
                                   linewidth=0.9, edgecolor=EDGE, facecolor="none",
                                   linestyle=(0, (4, 2)), zorder=1))
    ax.text(4.6, 87.2, "Unit formation", ha="left", va="top", zorder=3,
            fontsize=rp.FS["small"], color=rp.TEXT_MUTED, style="italic")

    step(17, 76, 54, 9.5, "Sentence embeddings",
         "all-MiniLM-L6-v2, 384 dimensions")
    arrow(44, 76, 72)
    step(17, 62.5, 54, 9.5, "Dimensionality reduction",
         "UMAP, 384 to 15 components, 15 neighbours, cosine")
    arrow(44, 62.5, 58.5)
    step(17, 49, 54, 9.5, "Density-based clustering",
         "HDBSCAN, minimum cluster size 25, minimum samples 8")

    # Die TF-IDF-Begriffe aus Schritt 1 stehen daneben: Sie beschreiben die Topics, speisen aber
    # keinen der 16 Indikatoren (bis v2.5 hier als c-TF-IDF beschriftet; klassenbasiertes c-TF-IDF
    # rechnet nur Schritt 3c fuer die Topic-Guete).
    box(74, 49, 16, 9.5, FILL_DESC)
    ax.text(82, 55.4, "TF-IDF", ha="center", va="center", zorder=3,
            fontsize=rp.FS["small"], color=rp.TEXT)
    ax.text(82, 51.8, "15 terms per topic\n(descriptive)", ha="center", va="center",
            zorder=3, fontsize=rp.FS["cell"], color=rp.TEXT_MUTED, linespacing=1.3)
    ax.annotate("", xy=(74, 53.75), xytext=(71, 53.75), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=rp.TEXT_MUTED, linewidth=0.6,
                                shrinkA=0, shrinkB=0, mutation_scale=6))

    # --- die Schnittstelle ---------------------------------------------
    ax.plot([1, 99], [42, 42], linestyle=(0, (2, 2)), color=EDGE, linewidth=0.9, zorder=1)
    ax.text(1, 40.9, "interface", ha="left", va="top", fontsize=rp.FS["small"],
            color=rp.TEXT, style="italic", zorder=3)

    # Hauptpfad: die Zuordnung
    arrow(44, 49, 36.5)
    box(12, 27, 64, 9, FILL_PASS)
    ax.text(44, 32.6, "Topic assignment per publication", ha="center", va="center",
            zorder=3, fontsize=rp.FS["label"], color=rp.TEXT)
    ax.text(44, 29.2, "including the unassigned residual", ha="center", va="center",
            zorder=3, fontsize=rp.FS["small"], color=rp.TEXT_MUTED)

    # Zwei Nebenpfade: die Repraesentation selbst. Sie ueberqueren die
    # Schnittstelle ebenfalls, aber nur fuer je einen Indikator.
    # Die Nebenpfade enden ueber dem Kasten der Indikatoren (Oberkante 19.5), mit Abstand zum Kasten der Zuordnung.
    ax.plot([95.5, 95.5, 84], [76, 24.6, 24.6], color=rp.TEXT_MUTED, linewidth=0.5,
            linestyle=(0, (3, 2)), zorder=1)
    ax.plot([93, 93, 84], [62.5, 21.6, 21.6], color=rp.TEXT_MUTED, linewidth=0.5,
            linestyle=(0, (3, 2)), zorder=1)
    for y in (24.6, 21.6):
        ax.annotate("", xy=(82, y), xytext=(84, y), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=rp.TEXT_MUTED, linewidth=0.5,
                                    shrinkA=0, shrinkB=0, mutation_scale=5))

    def fuer(plaetze):
        """'for EO3 only', 'for EO3 and EO5', 'for EO1, EO3 and EO5': aus dem Indikatorsatz (Pruefbericht Nr. 47)."""
        p = [x for x in plaetze if x in indikatoren.namen()]
        if len(p) == 1:
            return f"for {p[0]} only"
        return "for " + ", ".join(p[:-1]) + " and " + p[-1]

    ax.text(81, 24.6, f"embeddings, {fuer(config.INDICATOR_AUS_EINBETTUNGEN)}", ha="right", va="center", zorder=3,
            fontsize=rp.FS["cell"], color=rp.TEXT_MUTED)
    ax.text(81, 21.6, f"reduced space, {fuer(config.INDICATOR_AUS_REDUZIERTEM_RAUM)}", ha="right", va="center", zorder=3,
            fontsize=rp.FS["cell"], color=rp.TEXT_MUTED)

    # --- was darauf aufbaut --------------------------------------------
    # Kasten 17.5 hoch statt 13: die drei Zeilen stehen 5.3 auseinander, die zwei kleinen Pfeile liegen in den
    # Zwischenraeumen. Vorher lagen sie auf der Schrift (aufgefallen an den Abbildungen des Laufs vom 24.12.2026).
    arrow(44, 27, 19.5)
    box(3, 2.0, 94, 17.5, FILL_OUT)
    n_ind = len(indikatoren.namen())
    zeilen_y = (15.9, 10.6, 5.3)
    ax.text(50, zeilen_y[0], f"{ZAHLWORT.get(n_ind, n_ind)} indicators", ha="center", va="center",
            fontsize=rp.FS["label"], color=rp.TEXT, zorder=3)
    ax.text(50, zeilen_y[1], "Five dimension scores", ha="center", va="center",
            fontsize=rp.FS["label"], color=rp.TEXT, zorder=3)
    ax.text(50, zeilen_y[2], "Four memberships and the margin", ha="center", va="center",
            fontsize=rp.FS["label"], color=rp.TEXT, zorder=3)
    for oben, unten in zip(zeilen_y[:-1], zeilen_y[1:]):
        mitte = (oben + unten) / 2.0
        ax.annotate("", xy=(50, mitte - 0.95), xytext=(50, mitte + 0.95), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=rp.TEXT_MUTED, linewidth=0.5,
                                    shrinkA=0, shrinkB=0, mutation_scale=5))

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    rp.save(fig, "FigS1_model_interface", "mid", OUT_DIR,
            note="Konzeptabbildung, keine Daten")


def hybride_zone(ax) -> None:
    """Die hybride Zone als zwei graue Flaechen: Margin unter 0.05 und von 0.05 bis unter 0.10."""
    ax.axvspan(0, 0.05, color=rp.HYBRID_KERN, lw=0, zorder=0)
    ax.axvspan(0.05, 0.10, color=rp.HYBRID_RAND, lw=0, zorder=0)


def hybride_griffe() -> list:
    """Eintraege der hybriden Zone fuer die Legende, in den Worten des Papers (Abschnitt 3.4: below 0.05, below 0.10)."""
    return [mpatches.Patch(facecolor=rp.HYBRID_KERN, edgecolor="none", label="Hybrid zone, margin below 0.05"),
            mpatches.Patch(facecolor=rp.HYBRID_RAND, edgecolor=rp.HYBRID_KERN, linewidth=0.4, label="Hybrid zone, margin 0.05 to below 0.10")]


MARGIN_FORMEL = "Margin $\\Delta m = m^{(1)} - m^{(2)}$"     # Zeichen und Hochzahlen wie in Abschnitt 3.4 des Papers und in Gleichung S8 des Supplements


def fig2_margin_distribution(data: dict) -> None:
    fen = list(FENSTER)
    eng = len(fen) != 2                                       # schmale Panels (ein Fenster einspaltig, drei nebeneinander): knappere Beschriftung
    breite = "double" if len(fen) > 1 else "single"
    fig, axes = rp.figure(breite, height_mm={1: 70, 2: 62}.get(len(fen), 68), ncols=len(fen), sharey=False)
    axes = np.atleast_1d(axes)
    upper = margin_axis_upper([data[ph]["classified"]["margin"] for ph in fen])
    bins = np.arange(0, upper + 0.005, 0.01)
    hinweise = []
    for ax, ph, letter in zip(axes, fen, "ABC"):
        m = data[ph]["classified"]["margin"]
        n = len(m); n05 = int((m < 0.05).sum()); n10 = int((m < 0.10).sum())
        assert int(np.histogram(m, bins=bins)[0].sum()) == n, "Fig2: Topics ausserhalb der Achse"
        hybride_zone(ax)
        ax.hist(m, bins=bins, color=rp.feld_farbe(phase_feld(ph), "flaeche"), edgecolor="white", linewidth=0.3, zorder=2)
        ax.axvline(m.median(), color=rp.TEXT, ls="--", lw=0.8, zorder=3)
        import matplotlib.transforms as mtransforms
        blend = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        if eng:                                               # Name des Fensters ueber der Achse, Anteile ohne Zaehlwerte, Zonen in der Legende
            ax.text(0.98, 0.97, f"$n$ = {n} topics\nmedian {m.median():.3f}\n"
                    f"below 0.05: {100 * n05 / n:.0f}%\n"
                    f"0.05 to below 0.10: {100 * (n10 - n05) / n:.0f}%\n"
                    f"at least 0.10: {100 * (n - n10) / n:.0f}%",
                    transform=ax.transAxes, ha="right", va="top", fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.3)
            ax.annotate(phase_label(ph), xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 5.0), textcoords="offset points",
                        fontsize=rp.FS["label"], fontweight="bold", ha="left", va="bottom", color=rp.TEXT, annotation_clip=False)
        else:
            hyb = ax.text(0.115, 0.985, "$\\leftarrow$ hybrid zone (below 0.10)", transform=blend, ha="left", va="top",
                          fontsize=rp.FS["small"], color=rp.TEXT_MUTED)
            hinweise.append(hyb)
            ax.text(0.98, 0.97, f"{phase_label(ph)}\n$n$ = {n} topics, median {m.median():.3f}\n"
                    f"below 0.05: {n05} topics ({100 * n05 / n:.0f}%)\n"
                    f"0.05 to below 0.10: {n10 - n05} topics ({100 * (n10 - n05) / n:.0f}%)\n"
                    f"at least 0.10: {n - n10} topics ({100 * (n - n10) / n:.0f}%)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.3)
        ax.set_xlim(0, upper)
        ax.set_xlabel(MARGIN_FORMEL)
        if not eng or ax is axes[0]:
            ax.set_ylabel("Number of topics")   # zwei Panels: beide beschriftet, die y-Skalen sind verschieden (n unterschiedlich)
        ax.xaxis.set_major_locator(MultipleLocator(0.1) if eng else MaxNLocator(6))   # schmale Panels: Teilstriche an den Grenzen der Zonen
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        rp.grid(ax)
        if len(fen) > 1:                                      # eine einzelne Abbildung traegt keinen Buchstaben
            rp.panel(ax, letter, x=-0.015) if eng else rp.panel(ax, letter)
    # right 0.99 -> 0.982 (30.09.): die Achse endet jetzt auf einem Teilstrich (0.60), dessen Beschriftung
    # sonst zur Haelfte ueber den rechten Bildrand ragt.
    if len(fen) == 2:
        fig.subplots_adjust(left=0.06, right=0.982, top=0.90, bottom=0.19, wspace=0.14)
        for hyb, ax in zip(hinweise, axes):                  # schmale Achse, breiter Kasten: der Hinweis nennt dann nur die Zone
            if any(rp.ueberdecken(fig, hyb, t) for t in ax.texts if t is not hyb):
                hyb.set_text("$\\leftarrow$ hybrid zone")
    else:
        if len(fen) == 1:
            fig.subplots_adjust(left=0.125, right=0.965, top=0.775, bottom=0.17)
        else:
            fig.subplots_adjust(left=0.056, right=0.985, top=0.835, bottom=0.175, wspace=0.20)
        from matplotlib.lines import Line2D
        fig.legend(handles=hybride_griffe() + [Line2D([0], [0], color=rp.TEXT, ls="--", lw=0.8, label="Median")],
                   loc="upper center", ncol=3 if len(fen) > 1 else 2, bbox_to_anchor=(0.52, 1.0), columnspacing=1.8)
    print(f"  Fig2: Achse bis {upper:.2f}, groesste Margin {max(float(data[p]['classified']['margin'].max()) for p in fen):.3f}")
    if len(fen) != 2:
        rp.pruefe_layout(fig, "Fig2")
    rp.save(fig, "Fig2_margin_distribution", breite, OUT_DIR)


def fig2_margin_and_noise(data: dict, zufall: dict = None) -> dict:
    """Margin und Rauschen in einem Bild, je Fenster eine Spalte: oben die Verteilung der Margin wie in fig2_margin_distribution, unten
    die Kippwahrscheinlichkeit gegen die Margin wie in fig4_perturbation_flip (Stufe 10 % der Standardabweichung).

    Seit dem Paket A8 (27.12.2026): Das Paper zeigt beide Bilder zusammen, weil das untere den Grund fuer die Grenze der hybriden Zone
    liefert. Beide Zeilen haben dieselbe x-Achse. Unten steht je Zone das Mittel der Kippwahrscheinlichkeit, denn darauf bezieht sich
    der Text (Abschnitt 4.5). Die zwei einzelnen Abbildungen bleiben daneben bestehen. zufall nennt je Fenster den mittleren Anteil der Topics
    mit einer Margin ab 0,10 unter den Nullmodellen (Prozent, kleinster und groesster Wert); er steht als letzte Zeile im oberen Feld.

    Rueckgabe: je Fenster die gezeichneten Zahlen."""
    S = 0.1
    ZONEN = ((0.0, 0.05), (0.05, 0.10), (0.10, np.inf))
    fen = list(FENSTER)
    tabs = {}
    for ph in fen:
        pfad, _ = pert_paths(ph)
        if pfad is None:
            raise FileNotFoundError(f"Fig2 mit Rauschen: perturbation_topics.csv fehlt fuer {phase_label(ph)}")
        t = pd.read_csv(pfad).set_index("topic")
        m = data[ph]["classified"]["margin"]
        # Beide Zeilen einer Spalte muessen dieselben Topics mit derselben Margin zeigen
        assert set(t.index) == set(m.index) and np.allclose(t["baseline_margin"].reindex(m.index).values, m.values, atol=1e-6), \
            f"Fig2 mit Rauschen: {phase_label(ph)}: Topics oder Margin in perturbation_topics.csv passen nicht zu signal_memberships.csv"
        tabs[ph] = t.reindex(m.index)
    einzeln = len(fen) == 1
    breite = "single" if einzeln else "double"
    fig, axes = rp.figure(breite, height_mm=118 if einzeln else 112, nrows=2, ncols=len(fen))
    axes = np.asarray(axes).reshape(2, len(fen))
    upper = margin_axis_upper([data[ph]["classified"]["margin"] for ph in fen])
    bins = np.arange(0, upper + 0.005, 0.01)
    hoechste = max(float(t[f"flip_prob_s{S}"].max()) for t in tabs.values())
    oben = 0.80 if hoechste <= 0.78 else min(1.0, round(0.2 * float(np.ceil((hoechste + 0.02) / 0.2 - 1e-9)), 1))   # wie in Fig5
    kasten = dict(facecolor="white", edgecolor="none", pad=1.2)                          # die Linien des Rasters laufen nicht durch den Text
    prozent = lambda v: "below 0.1%" if v < 0.1 else f"{v:.1f}%"                          # noqa: E731
    werte = {}
    for k, ph in enumerate(fen):
        a, b = axes[0, k], axes[1, k]
        x = data[ph]["classified"]["margin"]
        y = tabs[ph][f"flip_prob_s{S}"]
        n = len(x); n05 = int((x < 0.05).sum()); n10 = int((x < 0.10).sum())
        assert int(np.histogram(x, bins=bins)[0].sum()) == n and float(y.max()) <= oben, "Fig2 mit Rauschen: Topics ausserhalb der Achse"
        hybride_zone(a)
        a.hist(x, bins=bins, color=rp.feld_farbe(phase_feld(ph), "flaeche"), edgecolor="white", linewidth=0.3, zorder=2)
        a.axvline(x.median(), color=rp.TEXT, ls="--", lw=0.8, zorder=3)
        null = ""
        if zufall and ph in zufall:
            u_, o_ = (f"{v:.0f}" for v in zufall[ph])
            null = f"\n(null models: {u_ if u_ == o_ else u_ + ' to ' + o_}%)"
        a.text(0.98, 0.97, f"$n$ = {n} topics\nmedian {x.median():.3f}\nbelow 0.05: {100 * n05 / n:.0f}%\n0.05 to below 0.10: {100 * (n10 - n05) / n:.0f}%\n"
                           f"at least 0.10: {100 * (n - n10) / n:.0f}%{null}", transform=a.transAxes, ha="right", va="top", fontsize=rp.FS["annot"], color=rp.TEXT,
               linespacing=1.3, bbox=kasten, zorder=4)
        a.annotate(phase_label(ph), xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 5.0), textcoords="offset points",
                   fontsize=rp.FS["label"], fontweight="bold", ha="left", va="bottom", color=rp.TEXT, annotation_clip=False)
        a.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        a.tick_params(axis="x", labelbottom=False)
        mittel = []
        for u, o in ZONEN:
            drin = (x >= u) & (x < o)
            mittel.append(100.0 * float(y[drin].mean()) if bool(drin.any()) else None)
        hybride_zone(b)
        b.scatter(x.values, y.values, s=11, marker="o", facecolor=rp.feld_farbe(phase_feld(ph)), edgecolor="white", linewidths=0.4, alpha=0.9, zorder=3)
        b.text(0.98, 0.97, "mean share of replicates\n" + "\n".join(f"{name}: {'no topic' if v is None else prozent(v)}"
                                                                     for name, v in zip(("below 0.05", "0.05 to below 0.10", "at least 0.10"), mittel)),
               transform=b.transAxes, ha="right", va="top", fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.3, bbox=kasten, zorder=4)
        b.set_ylim(-0.02, oben)
        b.yaxis.set_major_locator(FixedLocator([round(0.2 * i, 1) for i in range(int(round(oben / 0.2)) + 1)]))
        b.set_xlabel(MARGIN_FORMEL)
        if k:
            b.tick_params(axis="y", labelleft=False)
        for ax in (a, b):
            ax.set_xlim(-0.006, upper)
            ax.xaxis.set_major_locator(MultipleLocator(0.1))
            rp.grid(ax)
        if not einzeln:
            rp.panel(a, "ABC"[k], x=-0.015)
        werte[phase_label(ph)] = {"topics": n, "median": float(x.median()), "unter_005": n05, "unter_010": n10, "rauschen": mittel, "achse_bis": upper, "kipp_bis": oben,
                                  **({"zufall": list(zufall[ph])} if zufall and ph in zufall else {})}
    axes[0, 0].set_ylabel("Number of topics")
    axes[1, 0].set_ylabel("Share of noise replicates in which\nthe dominant configuration changes")
    if einzeln:
        fig.subplots_adjust(left=0.175, right=0.965, top=0.845, bottom=0.095, hspace=0.12)
    else:
        fig.subplots_adjust(left=0.085, right=0.985, top=0.895, bottom=0.095, wspace=0.17, hspace=0.12)
    fig.align_ylabels(axes[:, 0])
    from matplotlib.lines import Line2D
    fig.legend(handles=hybride_griffe() + [Line2D([0], [0], color=rp.TEXT, ls="--", lw=0.8, label="Median")],
               loc="upper center", ncol=1 if einzeln else 3, bbox_to_anchor=(0.52, 1.0), columnspacing=1.8)
    rp.pruefe_layout(fig, "Fig2")
    rp.save(fig, "Fig2_margin_and_noise", breite, OUT_DIR)
    return werte


def _radar_grenzen(data: dict, fen) -> tuple:
    """Grenzen und Teilstriche der Radarachse in Fig3 aus den Daten; die bisherigen Grenzen (-1.2 und 1.0) sind das Mindestmass.
    Liegt ein Profil ausserhalb, waechst die Achse in Schritten von 0,5, statt das Profil abzuschneiden."""
    lo, hi = 0.0, 0.0
    for ph in fen:
        df = data[ph]["classified"]
        for c in CLS:
            sub = df[df["signal_type"] == c]
            if len(sub):
                v = sub[DIM_NAMES].mean()
                lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
    rmax = max(1.0, float(np.ceil(hi * 2.0 - 1e-9) / 2.0))
    if lo >= -1.2:
        unten, rmin = -1.0, -1.2
    else:
        unten = float(np.floor(lo * 2.0 + 1e-9) / 2.0)
        rmin = unten - 0.2
    return rmin, rmax, [float(t) for t in np.arange(unten, rmax + 0.01, 0.5)]


def fig3_class_profiles(data: dict) -> None:
    fen = list(FENSTER)
    eng = len(fen) != 2                                       # ein Radar einspaltig oder drei nebeneinander: Kuerzel an den Achsen, Namen darunter
    labels = rp.DIM_EN_CODES if eng else RADAR_LABELS
    breite = "double" if len(fen) > 1 else "single"
    fig, axes = rp.figure(breite, height_mm={1: 104, 2: 92}.get(len(fen), 84), ncols=len(fen), polar=True)
    axes = np.atleast_1d(axes)
    rmin, rmax, ticks = _radar_grenzen(data, fen)
    # Beschriftet sind nur die ganzen Werte, als -1, 0 und 1 (27.12.2026): Die Profile liegen dicht um null, bei fuenf Ringwerten kreuzten
    # sie in jedem Radar zwei davon. Die Ringe dazwischen bleiben, sie stehen auf den halben Werten.
    tick_text = [f"{t:.0f}".replace("-", "$-$") if abs(t - round(t)) < 1e-9 else "" for t in ticks]
    tick_text = [x.replace("$-$0", "0") for x in tick_text]
    for ax, ph, letter in zip(axes, fen, "ABC"):
        df = data[ph]["classified"]
        ang = radar_axes(ax, labels, rmin=rmin, rmax=rmax, label_pad=4 if not eng else 2, codes=eng)
        a = closed(ang)
        cnt = counts_by_class(df)
        for c in CLS:
            sub = df[df["signal_type"] == c]
            if not len(sub):
                continue
            vals = sub[DIM_NAMES].mean().tolist()
            ax.plot(a, closed(vals), color=rp.CLASS_COLOR[c], ls=rp.CLASS_LS[c], lw=1.1, marker=rp.CLASS_MARKER[c],
                    markersize=3.2, markerfacecolor=rp.CLASS_COLOR[c], markeredgecolor=rp.CLASS_EDGE[c],
                    markeredgewidth=0.4, zorder=3)
            ax.fill(a, closed(vals), color=rp.CLASS_COLOR[c], alpha=0.05, zorder=2)
        rp.radial_ticks(ax, ticks, tick_text, angle_deg=54)
        # Nullring = Mittel ueber alle Topics. Frueher als Fuenfeck gezeichnet; das sah aus wie
        # eine fuenfte Konfiguration. Jetzt ein echter Kreis, also erkennbar als Bezugslinie.
        circ = np.linspace(0, 2 * np.pi, 240)
        ax.plot(circ, np.zeros_like(circ), color=rp.REF_LINE, lw=0.7, ls="-", zorder=1)
        zahlen = [f"{rp.CLASS_EN[c]} {cnt[c]}" for c in CLS]
        if eng:                                               # Name des Fensters als Kopf, Zaehlwerte in zwei Zeilen darunter
            ax.text(0.5, -0.115, f"$n$ = {len(df)} topics\n" + ", ".join(zahlen[:2]) + "\n" + ", ".join(zahlen[2:]),
                    transform=ax.transAxes, ha="center", va="top", fontsize=rp.FS["annot"], color=rp.TEXT_MUTED, linespacing=1.3)
            if len(fen) > 1:                                  # eine einzelne Abbildung traegt keinen Buchstaben
                rp.panel(ax, letter, polar=True, x=-0.16, y=1.13)
            ax.annotate(phase_label(ph), xy=(-0.16, 1.13), xycoords="axes fraction", xytext=(17.5 if len(fen) > 1 else 0.0, 0.4), textcoords="offset points",
                        fontsize=rp.FS["label"], fontweight="bold", ha="left", va="bottom", color=rp.TEXT, annotation_clip=False)
        else:
            ax.text(0.5, -0.13, f"{phase_label(ph)}, $n$ = {len(df)} topics\n" + ", ".join(zahlen),
                    transform=ax.transAxes, ha="center", va="top", fontsize=rp.FS["annot"], color=rp.TEXT_MUTED, linespacing=1.3)
            rp.panel(ax, letter, polar=True)
    fig.legend(handles=rp.class_handles(kind="line"), loc="lower center", ncol=4 if len(fen) > 1 else 2, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.2, handlelength=2.4)
    if len(fen) == 2:
        fig.subplots_adjust(left=0.11, right=0.89, top=0.93, bottom=0.24, wspace=0.62)
    else:
        namen = [f"{k}: {n[0].lower() + n[1:]}" for k, n in zip(rp.DIM_EN_CODES, rp.DIM_EN_NAMES)]
        if len(fen) == 1:
            fig.subplots_adjust(left=0.20, right=0.80, top=0.875, bottom=0.36)
            fig.text(0.5, 0.096, "      ".join(namen[:2]) + "\n" + "      ".join(namen[2:4]) + "\n" + namen[4], ha="center", va="bottom",
                     fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.25)
        else:
            fig.subplots_adjust(left=0.05, right=0.95, top=0.855, bottom=0.335, wspace=0.34)
            fig.text(0.5, 0.098, "      ".join(namen), ha="center", va="bottom", fontsize=rp.FS["annot"], color=rp.TEXT)
    rp.ringwerte_freistellen(fig, axes, bisher=54.0)          # in allen Panels dieselbe Stelle; bleibt bei 54 Grad, wenn keine frei ist
    if len(fen) != 2:
        rp.pruefe_layout(fig, "Fig3")
    rp.save(fig, "Fig3_class_profiles", breite, OUT_DIR, note="Mittelwert der z-standardisierten Dimensionsscores je Konfiguration")


def wechsel_text(anzahl: int, margins, trenner: str = ", ") -> str:
    """Wie viele Topics unter Rauschen mindestens einmal die Konfiguration wechseln und bis zu welcher Margin."""
    if not anzahl:
        return "no topic changes"
    return f"{anzahl} {'changes' if anzahl == 1 else 'change'} at least once{trenner}up to a margin of {float(np.max(margins)):.3f}"


def fig4_perturbation_flip(data: dict) -> None:
    """Kippwahrscheinlichkeit gegen Baseline-Margin, nur die Berichtsstufe 10 % SD.

    Frueher drei Rauschstufen als Kreis / Quadrat / Dreieck uebereinander. Die Rauschstufe
    ist eine GEORDNETE Groesse; eine Formkodierung ist dafuer die falsche Kanalwahl und
    411 Punkte mal drei Stufen lagen nahe x = 0 uebereinander. Der Stufenvergleich steht
    als Balken in FigA11, hier zaehlt allein der Zusammenhang Margin -> Kipprisiko.
    Die Hybridzone ist wie in Fig2 hinterlegt (visueller Gleichklang), die frueheren
    Textmarken am oberen Rand entfallen und mit ihnen die Kollision.
    """
    import matplotlib.transforms as mtransforms
    S = 0.1
    fen = list(FENSTER)
    eng = len(fen) != 2                                       # ein Fenster einspaltig oder drei nebeneinander: knappere Beschriftung, Zonen in der Legende
    breite = "double" if len(fen) > 1 else "single"
    fig, axes = rp.figure(breite, height_mm={1: 74, 2: 66}.get(len(fen), 70), ncols=len(fen), sharey=True)
    axes = np.atleast_1d(axes)
    ok = True
    tabs = {}
    for ph in fen:
        pt_path, _ = pert_paths(ph)
        if pt_path is None:
            ok = False
            break
        tabs[ph] = pd.read_csv(pt_path)
    upper = margin_axis_upper([t["baseline_margin"] for t in tabs.values()]) if ok else 0.55
    ticks = ([0] if eng else [0, 0.05]) + [round(v, 2) for v in np.arange(0.10, upper + 1e-9, 0.10)]
    # Obere Grenze: 0.80 wie bisher, solange jede Kippwahrscheinlichkeit hineinpasst; sonst waechst die Achse in Schritten von
    # 0.2 (Pruefbericht Nr. 31). Gemeinsam fuer beide Panels (sharey).
    hoechste = max((float(t[f"flip_prob_s{S}"].max()) for t in tabs.values()), default=0.0) if ok else 0.0
    oben = 0.80 if hoechste <= 0.78 else min(1.0, round(0.2 * float(np.ceil((hoechste + 0.02) / 0.2 - 1e-9)), 1))
    for ax, ph, letter in zip(axes, fen, "ABC"):
        if not ok:
            break
        pt = tabs[ph]
        y = pt[f"flip_prob_s{S}"].values
        x = pt["baseline_margin"].values
        hybride_zone(ax)
        ax.scatter(x, y, s=11, marker="o", facecolor=rp.feld_farbe(phase_feld(ph)), edgecolor="white",
                   linewidths=0.4, alpha=0.9, zorder=3)
        blend = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        n = len(pt); n_flip = int((y > 0).sum())
        if eng:                                               # Name des Fensters ueber der Achse, Zonen in der Legende, Text in kurzen Zeilen
            ax.text(0.98, 0.97, f"$n$ = {n} topics\n" + wechsel_text(n_flip, x[y > 0], ",\n"), transform=ax.transAxes, ha="right", va="top",
                    fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.3)
            ax.annotate(phase_label(ph), xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 5.0), textcoords="offset points",
                        fontsize=rp.FS["label"], fontweight="bold", ha="left", va="bottom", color=rp.TEXT, annotation_clip=False)
        else:
            ax.text(0.115, 0.97, "$\\leftarrow$ hybrid zone (below 0.10)", transform=blend, ha="left", va="top",
                    fontsize=rp.FS["small"], color=rp.TEXT_MUTED)
            # 25.12.: 0.90 -> 0.885. Mit der kleineren Achse (top und bottom unten) kam der Block dem Hinweis auf die Hybridzone
            # 0,2 pt naeher (Ueberdeckung der Kaesten 0,26 pt bei einer Schwelle von 0,6); jetzt liegen sie knapp 2 pt auseinander.
            ax.text(0.985, 0.885, f"{phase_label(ph)}\n$n$ = {n} topics\n" + wechsel_text(n_flip, x[y > 0], ",\n"),
                    transform=ax.transAxes, ha="right", va="top", fontsize=rp.FS["annot"],
                    color=rp.TEXT, linespacing=1.35)
        ax.set_xlim(-0.006, upper); ax.set_ylim(-0.02, oben)
        assert float(x.max()) <= upper and float(y.max()) <= oben, "Fig5: Topics ausserhalb der Achse"
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_locator(FixedLocator([round(0.2 * k, 1) for k in range(int(round(oben / 0.2)) + 1)]))
        ax.set_xlabel("Margin in the main analysis")
        rp.grid(ax)
        if len(fen) == 2:
            rp.panel(ax, letter)
        elif len(fen) > 2:
            rp.panel(ax, letter, x=-0.015)
    if not ok:
        plt.close(fig)
        raise FileNotFoundError("Fig5: perturbation_topics.csv nicht gefunden (--perturbation-dir setzen)")
    axes[0].set_ylabel("Share of noise replicates in which\nthe dominant configuration changes")
    # 07.09.: top 0.93 liess die Panel-Kennung um 0,5 pt aus der Figur ragen.
    # 30.09.: right 0.995 -> 0.982, die Beschriftung des letzten Teilstrichs (0.60) ragte sonst ueber den Rand.
    # 25.12.: top 0.92 -> 0.915 und bottom 0.155 -> 0.165, die Panel-Kennung lag 1,3 pt vom oberen und die Beschriftung der
    # x-Achse 1,7 pt vom unteren Rand.
    if len(fen) == 2:
        fig.subplots_adjust(left=0.085, right=0.982, top=0.915, bottom=0.165, wspace=0.07)
    else:
        if len(fen) == 1:
            fig.subplots_adjust(left=0.175, right=0.965, top=0.80, bottom=0.155)
        else:
            fig.subplots_adjust(left=0.085, right=0.985, top=0.835, bottom=0.165, wspace=0.07)
        fig.legend(handles=hybride_griffe(),
                   loc="upper center", ncol=2 if len(fen) > 1 else 1, bbox_to_anchor=(0.52, 1.0), columnspacing=1.8)
        rp.pruefe_layout(fig, "Fig5")
    rp.save(fig, "Fig5_perturbation_flip_vs_margin", breite, OUT_DIR)


def fig5_ws_reference_coherence(data: dict) -> None:
    """Verteilung der Referenzkohaerenz der Weak-Signal-Topics, je Phase eine Zeile.

    Frueher ein Streudiagramm rho gegen m_ws mit Kreis gegen Quadrat. Zwei Gruende fuer die
    neue Form: (1) m_ws und rho sind unkorreliert (Spearman 0.023, p = 0.90 in Phase 1;
    -0.046, p = 0.71 in Phase 2), die x-Achse trug also keine Information und legte einen
    Zusammenhang nahe, den es nicht gibt; (2) die Aussage ist eine Verteilung gegen die
    Korpusbasislinie rho = 1, dafuer ist Box plus Punktstreifen die direkte Form (und sie
    passt zu FigA10). Phasen: gefuellt gegen offen, gleiche Form (nominale Zweiergruppe).
    Erweiterbar auf alle vier Konfigurationen, falls die Ko-Autoren das wollen.

    Seit dem Pruefbericht vom 21.12.2026 (Nr. 4 und 5): Topics ohne Referenzen haben keinen Wert und keinen Punkt; dann
    nennt die Zeile die Zahl der Topics mit Wert. Beschriftet ist in jeder Zeile das Topic mit dem kleinsten rho,
    mit seinem Wert und nur, wenn es unter der Basislinie liegt.
    """
    fen = list(FENSTER)
    # Linker Rand: 0,2 wie bisher, solange kein positiver Wert darunter liegt; sonst der naechste Teilstrich unter dem kleinsten
    # Wert (Pruefbericht Nr. 31: vorher stand ein solcher Punkt am Rand, ohne dass man es sah). Ein Wert von genau 0 hat auf der
    # logarithmischen Achse keinen Platz: Er steht weiter am linken Rand und traegt als kleinster Wert seine Beschriftung.
    positiv = []
    for ph in fen:
        ro_ = pd.read_csv(PHASES[ph]["dir"] / f"reference_overlap_p{phase_nr(ph)}.csv").set_index("topic")["ratio_vs_global"]
        ws_ = data[ph]["classified"]
        werte_ = np.array([float(ro_.get(t, np.nan)) for t in ws_[ws_["signal_type"] == "Weak Signal"].index])
        positiv += [v for v in werte_ if np.isfinite(v) and v > 0]
    kleinster = min(positiv) if positiv else 1.0
    FLOOR = 0.20 if kleinster >= 0.20 else max([t for t in (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001) if t <= kleinster], default=0.001)
    ROW = {ph: float(len(fen) - 1 - i) for i, ph in enumerate(fen)}   # oberste Zeile zuerst; bei zwei Fenstern 1.0 und 0.0 wie bisher
    hoehe = {1: 38.0, 2: 58.0}.get(len(fen), 58.0 + 25.0 * (len(fen) - 2))
    fig, ax = rp.figure("single", height_mm=hoehe)
    rng = np.random.default_rng(20260904)
    punkte, etiketten = [], []                                # fuer die Beschriftung des kleinsten Werts (am Ende, am fertigen Layout)
    ax.axvspan(FLOOR * 0.86, 1.0, color="#efefef", lw=0, zorder=0)
    info = {}
    for ph in fen:
        df = data[ph]["classified"]
        ro = pd.read_csv(PHASES[ph]["dir"] / f"reference_overlap_p{phase_nr(ph)}.csv").set_index("topic")["ratio_vs_global"]
        ws = df[df["signal_type"] == "Weak Signal"]
        raw = np.array([float(ro.get(t, np.nan)) for t in ws.index])
        ids = ws.index[~np.isnan(raw)]
        raw = raw[~np.isnan(raw)]
        info[ph] = {"n": len(ws) if len(raw) == len(ws) else f"{len(raw)} of {len(ws)}",
                    "below": [int(t) for t in ids[raw < 1.0]], "max": float(raw.max()) if len(raw) else 0.0}
        if not len(raw):
            print(f"    Fig4: {phase_label(ph)}: kein Weak-Signal-Topic mit Referenzen, Zeile bleibt leer")
            continue
        xv = np.clip(raw, FLOOR, None)
        yb = ROW[ph]
        bp = ax.boxplot([xv], positions=[yb], vert=False, widths=0.52, showfliers=False,
                        whis=(5, 95), manage_ticks=False, zorder=2)
        for k in ("boxes", "whiskers", "caps"):
            for art in bp[k]:
                art.set(color="#8a8a8a", linewidth=0.7)
        for art in bp["medians"]:
            art.set(color=rp.CLASS_EDGE["Weak Signal"], linewidth=1.4)
        yv = yb + rng.uniform(-0.17, 0.17, len(xv))
        # Einheitlicher Marker: die Phase steht schon an der Achse. Gefuellt gegen offen
        # kodierte nichts und warf beim Lesen die Frage auf, was der Unterschied bedeutet.
        # Offene Kreise, weil sich bei 68 ueberlappenden Punkten so die Dichte lesen laesst.
        ax.scatter(xv, yv, s=12, marker="o", facecolor="white", edgecolor=rp.TEXT,
                   linewidths=0.6, zorder=3)
        med = float(np.nanmedian(raw))
        ax.text(med * 1.13, yb + 0.30, f"median {med:.1f}", ha="left", va="bottom",
                fontsize=rp.FS["small"], color=rp.CLASS_EDGE["Weak Signal"])
        j = int(np.argmin(raw))
        # Bis zum 24.12.2026 nur in der unteren Zeile (im berichteten Lauf lag nur dort ein Topic unter der Basislinie).
        # Im Lauf H-20261222 liegt in beiden grossen Fenstern von QC eines darunter; beschriftet wird es in jeder Zeile.
        punkte.append(np.column_stack([xv, yv]))
        if raw[j] < 1.0:                                      # der Wert steht links vom Punkt, in der grauen Flaeche (bis 27.12.2026: Kennung und Zeichen, die das Paper nicht nennt)
            etiketten.append((f"{raw[j]:.2f}", (xv[j], yv[j])))
    ax.plot([1.0, 1.0], [-0.26, len(fen) - 1 + 0.72], color=rp.REF_LINE, ls="--", lw=0.8, zorder=1)   # endet ueber dem Hinweis am unteren Rand
    ax.text(0.93, len(fen) - 1 + 0.52, "baseline of 1", ha="right", va="center",
            fontsize=rp.FS["small"], color=rp.TEXT_MUTED)
    ax.text(FLOOR * 0.875, -0.40, "$\\leftarrow$ fewer shared references than the phase average", ha="left", va="center",
            fontsize=rp.FS["small"], color=rp.TEXT_MUTED)
    ax.set_xscale("log")
    hoch = max(z["max"] for z in info.values())
    ax.set_xlim(FLOOR * 0.83, 140 if hoch < 140 else 1.3 * hoch)       # kein Punkt jenseits des Rands
    ax.set_ylim(-0.48, len(fen) - 1 + 0.72)
    ticks = [t for t in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1) if t >= FLOOR] + [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100] + [t for t in (200, 500, 1000) if t <= hoch]
    if len(ticks) > 11:                                       # weite Achse: nur die Einser und Fuenfer, sonst stossen die Zahlen aneinander
        ticks = [t for t in ticks if f"{t:g}"[-1] != "2" or t == FLOOR]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([ROW[ph] for ph in fen])
    ax.set_yticklabels([phase_label_n(ph, info[ph]['n']) for ph in fen],
                       fontsize=rp.FS["tick"], multialignment="left", linespacing=1.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Reference coherence (log scale)")
    ax.grid(True, axis="x", color=rp.GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    if len(fen) == 2:
        fig.subplots_adjust(left=0.26, right=0.985, top=0.97, bottom=0.20)
    else:                                                     # Raender in mm wie bei zwei Zeilen (58 mm hoch: 0.97 und 0.20)
        fig.subplots_adjust(left=0.26, right=0.985, top=1.0 - 1.74 / hoehe, bottom=11.6 / hoehe)
    # Beschriftung des kleinsten Werts unter der Basislinie: links vom Punkt, solange sie dort keinen Punkt, keinen anderen Text, nicht
    # die Basislinie und nicht den Rand der Achse beruehrt; sonst darunter, darueber oder rechts. Gemessen wird am fertigen Layout.
    if etiketten:
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        px = ax.transData.transform(np.vstack(punkte))
        radius = (np.sqrt(12.0) / 2.0 + 0.9) * fig.dpi / 72.0
        linie, rand = ax.transData.transform([(1.0, 0.0)])[0][0], ax.get_window_extent(rend)
        for text, (x0, y0) in etiketten:
            eigen = ax.transData.transform([(x0, y0)])[0]
            beste = None
            for dx, dy, ha, va in ((-4.5, 0, "right", "center"), (-3, -5, "right", "top"), (-3, 5, "right", "bottom"), (4.5, 0, "left", "center")):
                an = ax.annotate(text, (x0, y0), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=rp.FS["small"], color=rp.TEXT, zorder=5)
                bb = an.get_window_extent(rend)
                treffer = int(sum(1 for qx, qy in px if (abs(qx - eigen[0]) > 0.5 or abs(qy - eigen[1]) > 0.5)
                                  and bb.x0 - radius <= qx <= bb.x1 + radius and bb.y0 - radius <= qy <= bb.y1 + radius))
                treffer += sum(1 for t in ax.texts if t is not an and t.get_text().strip() and t.get_window_extent(rend).overlaps(bb))
                treffer += int(bb.x0 < linie < bb.x1) + int(bb.x0 < rand.x0 or bb.x1 > rand.x1)
                an.remove()
                if beste is None or treffer < beste[0]:
                    beste = (treffer, dx, dy, ha, va)
            ax.annotate(text, (x0, y0), textcoords="offset points", xytext=beste[1:3], ha=beste[3], va=beste[4], fontsize=rp.FS["small"], color=rp.TEXT, zorder=5)
    rp.save(fig, "Fig4_ws_reference_coherence", "single", OUT_DIR)
    print("    Fig4: unterhalb der Basislinie " + ", ".join(f"{phase_label(ph)} {info[ph]['below']}" for ph in fen))


def fmt2(v: float, lead: bool = True) -> str:
    """Zwei Nachkommastellen, echtes Minuszeichen, KEINE negative Null (-0.00 ist ein Rundungsartefakt)."""
    t = f"{v:.2f}"
    if t in ("-0.00", "0.00", "-0.0", "0.0"):
        t = "0.00"
    if not lead:
        t = t.replace("0.", ".").replace("-.", "$-$.") if t.startswith(("0.", "-0.")) else t
    return t.replace("-", "$-$") if not t.startswith("$") else t


def _indicator_groups():
    """The indicators by dimension, in the order of the figures. An indicator without a dimension (IP3 under rule 2.8) forms a group of
    its own at the end; its name is None."""
    return [(d, INDICATOR_DIMENSIONS[d]) for d in DIM_NAMES] + [(None, [p]) for p in config.INDICATORS_WITHOUT_DIMENSION]


def _zeilen_der_ladungen(phasen_k) -> list:
    """Eine gemeinsame Liste der Indikatoren fuer alle gezeigten Fenster, in der festen Reihenfolge der Dimensionen. Ein Indikator, den
    ein Fenster nicht hat, bleibt dort als leere Zeile stehen. So stehen Ladungen nie neben falschen Namen, auch wenn nur das
    erste Fenster die Namen traegt."""
    da = set()
    for ph, k in phasen_k:
        da |= set(pd.read_csv(PHASES[ph]["dir"] / f"efa_pattern_{k}f.csv", index_col=0).index)
    return [i for _, inds in _indicator_groups() for i in inds if i in da]


def _loading_panel(ax, ph: int, k: int, show_ylabels: bool = True, order=None, dim_x: float = -0.62):
    d = PHASES[ph]["dir"]
    pat = pd.read_csv(d / f"efa_pattern_{k}f.csv", index_col=0)
    if order is None:
        order = [i for _, inds in _indicator_groups() for i in inds if i in pat.index]
    pat = pat.reindex(order)
    werte, cmap = pat.values, rp.CMAP_DIV
    if np.isnan(werte).any():                                 # Zeilen ohne Werte: grau, mit Vermerk
        cmap = rp.CMAP_DIV.copy()
        cmap.set_bad("#eeeeee")
        werte = np.ma.masked_invalid(werte)
    # Skala bis +-1.0: die Ladungen reichen bis 1.00 / -0.99, bei +-0.8 sah 0.81 aus wie 1.00.
    im = rp.flaeche(ax, werte, cmap, -1.0, 1.0, aspect="auto")
    for i in range(pat.shape[0]):
        for j in range(pat.shape[1]):
            v = pat.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=rp.FS["tick"], color=rp.TEXT_MUTED)
                continue
            ax.text(j, i, fmt2(v), ha="center", va="center", fontsize=rp.FS["tick"],
                    color=rp.ink(rp.CMAP_DIV((v + 1.0) / 2.0)))
    ax.set_xticks(range(pat.shape[1])); ax.set_xticklabels(pat.columns)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o.replace("_", " ") for o in order] if show_ylabels else [""] * len(order))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cum = 0
    for dim, inds in _indicator_groups():
        present = [i for i in inds if i in order]
        if cum > 0:
            ax.axhline(cum - 0.5, color=rp.TEXT, lw=0.6)
        if show_ylabels and dim is not None:
            ax.text(dim_x, cum + len(present) / 2 - 0.5, rp.DIM_EN[dim][1], transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=rp.FS["label"], fontweight="bold", color=rp.TEXT)
        cum += len(present)
    return im


def fig6_efa_loadings() -> None:
    mit = phasen_mit_ladungen("Fig6")
    if not mit:
        return
    ks = [referenz_faktoren(ph) for ph in mit]                # Referenzloesung der EFA je Fenster
    order = _zeilen_der_ladungen(list(zip(mit, ks)))
    if len(mit) == 1:                                         # nur ein Fenster mit Faktoren: ein Feld, mittlere Breite
        ph, k = mit[0], ks[0]
        fig, ax = rp.figure("mid", height_mm=105)
        im = _loading_panel(ax, ph, k, True, order)
        ax.set_xlabel(f"{phase_label(ph)}: {ZAHLWORT_KLEIN.get(k, k)} factors")
        fig.subplots_adjust(left=0.36, right=0.80, top=0.97, bottom=0.08)
        cax = fig.add_axes([0.85, 0.20, 0.018, 0.60])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Pattern loading"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5)
        cb.outline.set_linewidth(0.5)
        rp.save(fig, "Fig6_efa_pattern_loadings", "mid", OUT_DIR)
        return
    eng = len(mit) >= 3
    frei = eng or bool(phase_feld(mit[0]))                    # neue Felder: Raender nach der Laenge der Zeilennamen; berichteter Lauf: feste Raender
    fig, axes = rp.figure("double", height_mm=109 if eng else 105, ncols=len(mit), gridspec_kw={"width_ratios": ks})
    if frei:                                                  # Raender zuerst: die Abstaende links haengen von der Breite des ersten Blocks ab
        B = rp.WIDTH_MM["double"]
        etikett = 1.25 * max(len(o.replace("_", " ")) for o in order) + 1.0      # Breite der Zeilennamen in mm (7 pt)
        # 25.12.: bottom 0.105 -> 0.115 fuer drei Fenster: Die zweizeiligen Namen unter den Feldern lagen je nach Fassung von
        # matplotlib nur 1,0 bis 2,2 pt vom unteren Rand.
        fig.subplots_adjust(left=(etikett + 22.5) / B, right=0.862, top=0.925, bottom=0.115 if eng else 0.08, wspace=0.07 if eng else 0.06)
        b0 = axes[0].get_position().width * B
        im = _loading_panel(axes[0], mit[0], ks[0], True, order, dim_x=-(etikett + 5.5) / b0)
    else:
        im = _loading_panel(axes[0], mit[0], ks[0], True, order)
    for ax, ph, k in zip(axes[1:], mit[1:], ks[1:]):
        _loading_panel(ax, ph, k, False, order)
    for ax, ph, k in zip(axes, mit, ks):
        ax.set_xlabel(f"{phase_label(ph)}\n{ZAHLWORT_KLEIN.get(k, k)} factors" if eng else f"{phase_label(ph)}: {ZAHLWORT_KLEIN.get(k, k)} factors")
    if frei:
        rp.panel(axes[0], "A", x=-(etikett + 14.0) / b0)
        for ax, letter in zip(axes[1:], "BC"):
            rp.panel(ax, letter, x=-0.4 / (ax.get_position().width * B))
        cax = fig.add_axes([0.893, 0.20, 0.013, 0.60])
    else:
        rp.panel(axes[0], "A", x=-0.55); rp.panel(axes[1], "B", x=-0.06)   # je linke Kante des eigenen Blocks (A hat die Zeilenbeschriftung davor)
        fig.subplots_adjust(left=0.26, right=0.855, top=0.925, bottom=0.08, wspace=0.06)
        cax = fig.add_axes([0.888, 0.20, 0.013, 0.60])   # Platz fuer die gedrehte Beschriftung rechts
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Pattern loading"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5)
    cb.outline.set_linewidth(0.5)
    if frei:
        rp.pruefe_layout(fig, "Fig6")
    rp.save(fig, "Fig6_efa_pattern_loadings", "double", OUT_DIR)


# ================================================================ ANHANG
def figA1_temporal_evolution(data: dict) -> None:
    fig, axes = rp.figure("double", height_mm=110, nrows=2, ncols=2)
    order = CLS   # gleiche Reihenfolge wie in allen anderen Abbildungen (rp.CLASS_ORDER)
    letters = iter("ABCD")
    for r, ph in enumerate((1, 2)):
        p = PHASES[ph]["dir"] / "topic_assignments.csv"
        if not p.exists():
            plt.close(fig)
            raise FileNotFoundError(f"FigA1: topic_assignments.csv nicht vorhanden ({phase_label(ph)})")
        classified = data[ph]["classified"]
        assign = pd.read_csv(p, usecols=["Year", "topic"])
        assign = assign[assign["topic"] >= 0]
        assign["signal_type"] = assign["topic"].map(classified["signal_type"])
        counts = assign.groupby(["Year", "signal_type"]).size().unstack(fill_value=0).reindex(columns=order, fill_value=0)
        props = counts.div(counts.sum(axis=1), axis=0)
        ax1, ax2 = axes[r]
        base = pd.Series(0.0, index=props.index)
        for st in order:
            new = base + props[st]
            ax1.fill_between(props.index, base, new, color=rp.CLASS_COLOR[st], alpha=0.85, lw=0,
                             hatch=rp.CLASS_HATCH[st], edgecolor="white")
            base = new
        ax1.set_xlim(props.index.min(), props.index.max()); ax1.set_ylim(0, 1)
        ax1.set_ylabel("Share of publications")
        ax1.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        bottom = np.zeros(len(counts))
        for st in order:
            ax2.bar(counts.index, counts[st], bottom=bottom, color=rp.CLASS_COLOR[st], width=0.8, lw=0,
                    hatch=rp.CLASS_HATCH[st], edgecolor="white")
            bottom = bottom + counts[st].values
        ax2.set_ylabel("Number of publications")
        ax2.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        for ax in (ax1, ax2):
            ax.set_xlabel("Year" if r == 1 else "")
            rp.grid(ax)
            # Freistellung statt schwarzem Kasten: Schwarz ist fuer Phase 1 reserviert und
            # stand vorher auch im Phase-2-Panel; ausserdem verdeckte der Kasten Daten.
            ax.text(0.02, 0.96, phase_label(ph), transform=ax.transAxes, ha="left", va="top",
                    fontsize=rp.FS["annot"], color=rp.TEXT, zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
            rp.panel(ax, next(letters))
    fig.legend(handles=rp.class_handles(order, kind="patch"), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handler_map={mpatches.Patch: rp.MusterZeichner()})
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.15, hspace=0.35, wspace=0.22)
    rp.save(fig, "FigA1_temporal_evolution", "double", OUT_DIR, note="nutzt topic_assignments.csv (nur lokal)")


def figA2_extended_tem(data: dict) -> None:
    fen = list(FENSTER)
    breite = "double" if len(fen) > 1 else "mid"
    fig, axes = rp.figure(breite, height_mm=80 if len(fen) > 1 else 88, ncols=len(fen), sharey=True)
    axes = np.atleast_1d(axes)
    # Gemeinsame x-Grenzen: die y-Achse ist geteilt, das Layout legt also einen direkten
    # Vergleich nahe. Vorher hatte Panel A 572 px pro Dekade, Panel B 505.
    xs = []
    for ph in fen:
        t = pd.read_csv(PHASES[ph]["dir"] / "tem_metrics.csv")["avg_proportion"]
        xs += [float(t.min()), float(t.max())]
    xlim = (min(xs) * 0.75, max(xs) * 1.35)
    for ax, ph, letter in zip(axes, fen, "ABC"):
        df = data[ph]["classified"]
        tem = pd.read_csv(PHASES[ph]["dir"] / "tem_metrics.csv").set_index("topic")
        mg = tem.join(df[["signal_type", "Epistemische Offenheit", "margin"]], how="inner")
        ax.axhline(0, color=rp.REF_LINE, ls="--", lw=0.6, zorder=1)
        ax.axvline(mg["avg_proportion"].median(), color=rp.REF_LINE, ls="--", lw=0.6, zorder=1)
        for c in CLS:
            sub = mg[mg["signal_type"] == c]
            clear = sub["margin"] >= 0.10   # Groessenkodierung (epistemische Offenheit) entfernt:
            #  drei Kanaele (Form, Fuellung, Groesse) waren eine zu viel; EO steht in FigA6.
            ax.scatter(sub["avg_proportion"][clear], sub["growth_rate"][clear], s=15, marker=rp.CLASS_MARKER[c],
                       facecolor=rp.CLASS_COLOR[c], edgecolor=rp.CLASS_EDGE[c], linewidths=0.4, alpha=0.9, zorder=3)
            ax.scatter(sub["avg_proportion"][~clear], sub["growth_rate"][~clear], s=15, marker=rp.CLASS_MARKER[c],
                       facecolor="white", edgecolor=rp.CLASS_COLOR[c], linewidths=0.7, alpha=0.9, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        # Dezimalticks statt 10^-3: die Exponenten wurden mit 4.9 pt gesetzt, klar unter der
        # 7-pt-Grenze, und tragen gerade die Groessenordnung.
        teil = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05] + [t for t in (0.1, 0.2, 0.5) if t <= xlim[1]]
        if len(fen) > 2:                                      # schmale Panels: nur die Dekaden und ihre Fuenfer, sonst stossen die Zahlen aneinander
            teil = [t for t in teil if t not in (0.002, 0.02, 0.2)]
        ax.xaxis.set_major_locator(FixedLocator(teil))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticklabels([f"{t:g}" for t in teil])
        ax.set_xlabel("Average topic proportion $\\bar{p}$ (log scale)")
        ax.text(0.98, 0.97, f"{phase_label(ph)}\n$n$ = {len(mg)} topics", transform=ax.transAxes, ha="right", va="top",
                fontsize=rp.FS["annot"], color=rp.TEXT)
        rp.grid(ax, "both")
        if len(fen) > 1:
            rp.panel(ax, letter)
    axes[0].set_ylabel("Annualised growth rate $g$")
    from matplotlib.lines import Line2D
    extra = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="#555555", markersize=5,
                    label="filled: margin at least 0.10"),
             Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#555555", markersize=5,
                    label="open: margin below 0.10")]
    fig.legend(handles=rp.class_handles(kind="marker") + extra, loc="lower center", ncol=6 if len(fen) > 1 else 3, bbox_to_anchor=(0.5, 0.0),
               columnspacing=0.9, handletextpad=0.35)
    if len(fen) > 1:
        fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.27, wspace=0.08)
    else:
        fig.subplots_adjust(left=0.115, right=0.985, top=0.975, bottom=0.30)
    rp.save(fig, "FigA2_extended_tem", breite, OUT_DIR)


def figA3_scree() -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    mit = phasen_mit_ladungen("FigA3")
    if not mit:
        return
    if len(mit) >= 2:
        breite, (fig, axes) = "double", rp.figure("double", height_mm=58, ncols=len(mit), sharey=True)
    else:
        breite, (fig, ax) = "single", rp.figure("single", height_mm=62)
        axes = [ax]
    zahlen = [json.loads((PHASES[ph]["dir"] / "efa_summary.json").read_text()) for ph in mit]
    zwei_zahlen = any(int(z.get("n_reference", z["n_parallel"])) != int(z["n_parallel"]) for z in zahlen)
    for ax, ph, letter in zip(axes, mit, "ABC"):
        s = json.loads((PHASES[ph]["dir"] / "efa_summary.json").read_text())
        ev = np.array(s["eigenvalues"], dtype=float); pa = np.array(s["pa_thresholds_mean"], dtype=float)
        n_keep = int(s["n_parallel"]); x = np.arange(1, len(ev) + 1)
        # Balken markieren nur "behalten/nicht behalten": ein heller Ton des Felds. Die Vergleichslinien (Parallelanalyse, Kaiser)
        # bleiben grau.
        k_ref = int(s.get("n_reference", n_keep))             # Referenzloesung (Fig6, FigA4): mindestens drei Faktoren
        ax.bar(x[:n_keep], ev[:n_keep], width=0.6, color=rp.feld_farbe(phase_feld(ph), "hell"), zorder=1, label="Retained by parallel analysis" if zwei_zahlen else "Retained factors")
        if zwei_zahlen:                                       # beide Zahlen zeigen, sobald sie sich in einem Fenster unterscheiden (Pruefbericht Nr. 24)
            ax.bar(x[:k_ref], ev[:k_ref], width=0.6, facecolor="none", edgecolor=rp.TEXT, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2,
                   label="Reference solution")
        ax.plot(x, ev, "o-", color=rp.feld_farbe(phase_feld(ph)), lw=1.1, markersize=3, label="Observed eigenvalues", zorder=3)
        # frueher blaues Quadrat gestrichelt: exakt die Kodierung von "Emerging concept".
        ax.plot(x[:len(pa)], pa, color=rp.REF_LINE, ls="--", marker="x", lw=0.9, markersize=3.2,
                markeredgewidth=0.8, label="Parallel analysis (mean)", zorder=2)
        ax.axhline(1.0, color=rp.REF_LINE, ls=":", lw=0.7, label="Kaiser criterion ($\\lambda$ = 1)", zorder=1)
        ax.set_xticks(x); ax.set_xlabel("Factor number")
        ax.text(0.98, 0.97, phase_label(ph) + (f"\nparallel analysis {n_keep}, reference solution {k_ref}" if zwei_zahlen else ""), transform=ax.transAxes,
                ha="right", va="top", fontsize=rp.FS["annot"], linespacing=1.3)
        rp.grid(ax)
        if len(mit) >= 2:
            rp.panel(ax, letter)
        if len(mit) > 2:                                      # schmale Panels: jede zweite Faktornummer
            ax.set_xticks(x[::2])
    axes[0].set_ylabel("Eigenvalue")
    felder = [phase_feld(ph) for ph in mit]
    je = {"Observed": lambda f: Line2D([0], [0], color=rp.feld_farbe(f), lw=1.1, marker="o", markersize=3),
          "Retained": lambda f: Patch(facecolor=rp.feld_farbe(f, "hell"), edgecolor="none")}
    eintraege = [(rp.je_feld(felder, je[name.split()[0]]) if name.split()[0] in je else griff, name) for griff, name in zip(*axes[0].get_legend_handles_labels())]
    rp.legende(axes[0], eintraege, loc="upper right", bbox_to_anchor=(0.98, 0.88 if not zwei_zahlen else 0.80), **rp.LEGENDE_WEISS)
    if len(mit) >= 2:
        fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.20, wspace=0.08)
    else:
        fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.17)
    rp.save(fig, "FigA3_scree_parallel_analysis", breite, OUT_DIR)


def figA4_factor_correlations() -> None:
    mit = phasen_mit_ladungen("FigA4")
    if not mit:
        return
    ks = tuple(referenz_faktoren(ph) for ph in mit)           # Referenzloesung der EFA je Phase
    if len(mit) >= 2:
        breite, (fig, axes) = "double", rp.figure("double", height_mm=62, ncols=len(mit),
                                                  gridspec_kw={"width_ratios": [k - 1 for k in ks]})
    else:
        breite, (fig, ax) = "single", rp.figure("single", height_mm=62)
        axes = [ax]
    # EINE Skala fuer beide Panels: es gibt nur eine Farbleiste, panelweise Grenzen waeren falsch.
    lim = 0.1
    for ph, k in zip(mit, ks):
        v = pd.read_csv(PHASES[ph]["dir"] / f"efa_phi_{k}f.csv", index_col=0).values.astype(float)
        off = v[~np.triu(np.ones_like(v, dtype=bool))]
        lim = max(lim, float(np.nanmax(np.abs(off))))
    lim = float(np.ceil(lim * 10) / 10)
    for ax, ph, k, letter in zip(axes, mit, ks, "ABC"):
        phi = pd.read_csv(PHASES[ph]["dir"] / f"efa_phi_{k}f.csv", index_col=0)
        # Unteres Dreieck ohne Diagonale, wie FigA5: die obere Haelfte druckte jeden Wert doppelt,
        # und die Diagonale (1.00) spannte allein die Skala auf, sodass alle echten Werte weiss blieben.
        vals = np.array(phi.values, dtype=float)
        mask = np.triu(np.ones_like(vals, dtype=bool))
        shown = np.where(mask, np.nan, vals)
        im = rp.flaeche(ax, shown, rp.CMAP_DIV, -lim, lim)
        for i in range(phi.shape[0]):
            for j in range(phi.shape[1]):
                if mask[i, j]:
                    continue
                v = vals[i, j]
                ax.text(j, i, fmt2(v), ha="center", va="center", fontsize=rp.FS["tick"],
                        color=rp.ink(rp.CMAP_DIV((v / lim + 1.0) / 2.0)))
        # letzte Spalte und erste Zeile bleiben im unteren Dreieck leer, deshalb ohne Beschriftung
        ax.set_xticks(range(phi.shape[1] - 1)); ax.set_xticklabels(list(phi.columns)[:-1])
        ax.set_yticks(range(1, phi.shape[0])); ax.set_yticklabels(list(phi.index)[1:])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(f"{phase_label(ph)}, {k} factors" if len(mit) < 3 else f"{phase_label(ph)}\n{k} factors")
        if len(mit) >= 2:
            rp.panel(ax, letter, x=-0.10)
    if len(mit) >= 2:
        cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.03, aspect=25)
    else:
        fig.subplots_adjust(left=0.09, right=0.76, top=0.97, bottom=0.19)
        cb = fig.colorbar(im, cax=fig.add_axes([0.80, 0.26, 0.026, 0.64]))
    cb.set_label("Factor correlation $\\varphi$"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5); cb.outline.set_linewidth(0.5)
    if len(mit) >= 2:
        fig.subplots_adjust(left=0.06, right=0.88, top=0.90, bottom=0.16 if len(mit) == 2 else 0.20, wspace=0.25)
    rp.save(fig, "FigA4_factor_correlations", breite, OUT_DIR)


def figA5_indicator_correlations(ph: int) -> None:
    ind = indikatoren.lade(PHASES[ph]["dir"])
    order = [i for _, inds in _indicator_groups() for i in inds if i in ind.columns]
    corr = ind[order].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    # 128 statt 152 mm hoch: die Matrix bleibt gleich gross, unter den Beschriftungen blieb bisher ein Fuenftel leer.
    fig, ax = rp.figure("double", height_mm=128)
    im = rp.flaeche(ax, np.ma.masked_array(corr.values, mask=mask), rp.CMAP_DIV, -1, 1)
    # Name des Fensters im leeren oberen Dreieck (bisher stand das Fenster nur im Dateinamen).
    ax.text(len(order) - 0.6, -0.15, f"{phase_label(ph)}\n$n$ = {len(ind)} topics", ha="right", va="top",
            fontsize=rp.FS["label"], color=rp.TEXT, linespacing=1.3)
    for i in range(len(order)):
        for j in range(i + 1):
            v = corr.values[i, j]
            ax.text(j, i, fmt2(v, lead=False), ha="center", va="center",
                    fontsize=rp.FS["cell"], color=rp.ink(rp.CMAP_DIV((v + 1.0) / 2.0)))
    labs = [o.replace("_", " ") for o in order]
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labs, rotation=90)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(labs)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cum = 0
    for dim, inds in _indicator_groups():
        n = len([i for i in inds if i in order])
        if cum > 0:
            ax.plot([-0.5, cum - 0.5], [cum - 0.5, cum - 0.5], color=rp.TEXT, lw=0.5)
            ax.plot([cum - 0.5, cum - 0.5], [cum - 0.5, len(order) - 0.5], color=rp.TEXT, lw=0.5)
        if dim is not None:
            ax.text(len(order) - 0.3, cum + n / 2 - 0.5, rp.DIM_EN[dim][1], ha="left", va="center", fontsize=rp.FS["label"],
                    fontweight="bold", color=rp.TEXT)
        cum += n
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.10, aspect=30)
    cb.set_label("Pearson $r$"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5); cb.outline.set_linewidth(0.5)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.set_ticklabels(["$-$1", "$-$.5", "0", ".5", "1"])   # gleiche Schreibweise wie die Zellen (ohne fuehrende Null)
    fig.subplots_adjust(left=0.185, right=0.90, top=0.982, bottom=0.092)
    rp.save(fig, f"FigA5{'abc'[ph - 1]}_indicator_correlations_phase{phase_nr(ph)}", "double", OUT_DIR,
            note="Zellwerte 6.5 pt ohne fuehrende Null; Zahlen zusaetzlich als CSV im Supplement")


def _a6_bauen(data: dict, verhaeltnis):
    """FigA6 mit gegebenem Breitenverhaeltnis der zwei Panels; gibt die Abbildung und je Panel die Koepfe der Gruppen zurueck."""
    fen = list(FENSTER)
    fig, axes = rp.figure("double" if len(fen) > 1 else "mid", height_mm=86, ncols=len(fen), gridspec_kw={"width_ratios": list(verhaeltnis)})
    axes = np.atleast_1d(axes)
    order = CLS   # gleiche Reihenfolge wie ueberall (rp.CLASS_ORDER)
    koepfe = []
    for ax, ph, letter in zip(axes, fen, "ABC"):
        df = data[ph]["classified"].copy()
        df["o"] = df["signal_type"].map({c: i for i, c in enumerate(order)})
        df = df.sort_values(["o", "ws_distance"])
        im = rp.flaeche(ax, df[DIM_NAMES].values.T, rp.CMAP_DIV, -2, 2, aspect="auto")
        # Panel A nennt Name UND Kurzcode, damit das Kuerzelsystem der uebrigen Abbildungen
        # (Fig6, FigA5, FigA8) mindestens einmal im Abbildungssatz aufgeloest wird.
        ax.set_yticks(range(len(DIM_NAMES)))
        ax.set_yticklabels([f"{rp.DIM_EN[d][0]} ({rp.DIM_EN[d][1]})" for d in DIM_NAMES] if ph == fen[0]
                           else rp.DIM_EN_CODES)
        ax.set_xticks([])
        start = 0
        reihe = []
        for c in order:
            n = int((df["signal_type"] == c).sum())
            if n == 0:
                continue
            if start > 0:
                ax.axvline(start - 0.5, color=rp.TEXT, lw=0.8)
            reihe.append(ax.text(start + n / 2 - 0.5, -0.65, f"{rp.CLASS_EN[c].replace(' ', chr(10))}\n$n$ = {n}",
                                 ha="center", va="bottom", fontsize=rp.FS["small"], color=rp.TEXT, linespacing=1.25))
            start += n
        koepfe.append(reihe)
        ax.set_xlabel(f"{phase_label(ph)}: topics sorted by\nconfiguration and Weak Signal distance" if len(fen) < 3
                      else f"{phase_label(ph)}: topics\nsorted by configuration\nand Weak Signal distance")
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(length=0)
        if len(fen) > 1:
            rp.panel(ax, letter, y=1.34)   # ueber den Gruppenbeschriftungen, sonst stoesst (B) an "Latent" von Panel A
    if len(fen) > 1:
        fig.subplots_adjust(left=0.20, right=0.985, top=0.775, bottom=0.32 if len(fen) == 2 else 0.36, wspace=0.075 if len(fen) == 2 else 0.11)
    else:
        fig.subplots_adjust(left=0.27, right=0.985, top=0.80, bottom=0.32)
    cax = fig.add_axes([0.35, 0.12, 0.40, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Dimension score (mean of z-standardised indicators)"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5); cb.outline.set_linewidth(0.5)
    return fig, koepfe


def figA6_dimension_heatmap(data: dict) -> None:
    """Die Panels sind so breit wie ihre Zahl der Topics. In einem Fenster mit wenigen Topics stehen die Koepfe der vier
    Gruppen dann uebereinander (Pruefbericht Nr. 31; aufgefallen an den Paaren mit den kleinen Fenstern des Laufs
    H-20261222). In dem Fall waechst das schmale Panel schrittweise, hoechstens bis beide gleich breit sind; wo sich Koepfe
    auch dann noch beruehren, steht der rechte eine Stufe hoeher."""
    n = [float(len(data[ph]["classified"])) for ph in FENSTER]

    def enge(fig, koepfe):                                    # Panels, in denen sich zwei Koepfe naeher als 4 Punkte kommen: sonst lesen sich zwei Namen wie einer
        return [i for i, reihe in enumerate(koepfe) if any(rp.ueberdecken(fig, a, b, rand_pt=-4.0) for a, b in zip(reihe[:-1], reihe[1:]))]

    verhaeltnis = list(n)
    fig, koepfe = _a6_bauen(data, verhaeltnis)
    for _ in range(60):                                       # je Schritt wachsen die engen Panels um 15 Prozent, hoechstens bis zum breitesten
        wachsen = [i for i in enge(fig, koepfe) if verhaeltnis[i] < max(verhaeltnis) - 1e-9]
        if not wachsen:
            break
        plt.close(fig)
        grenze = max(verhaeltnis)
        for i in wachsen:
            verhaeltnis[i] = min(grenze, verhaeltnis[i] * 1.15)
        fig, koepfe = _a6_bauen(data, verhaeltnis)
    if verhaeltnis != n:
        print("  FigA6: Panelbreiten " + " zu ".join(f"{v / sum(verhaeltnis):.2f}" for v in verhaeltnis) + " statt "
              + " zu ".join(f"{v / sum(n):.2f}" for v in n) + " (Koepfe der Gruppen)")
    for reihe in koepfe:                                      # letzte Stufe: der rechte Kopf steht hoeher
        for a, b in zip(reihe[:-1], reihe[1:]):
            if rp.ueberdecken(fig, a, b):
                r = fig.canvas.get_renderer()
                hoehe = a.get_window_extent(r).height / max(1e-9, abs(b.axes.transData.transform((0, 1))[1] - b.axes.transData.transform((0, 0))[1]))
                b.set_y(a.get_position()[1] - hoehe - 0.06)
                print("  FigA6: ein Gruppenkopf steht eine Stufe hoeher")
    rp.save(fig, "FigA6_dimension_heatmap", "double" if len(FENSTER) > 1 else "mid", OUT_DIR, note="ohne Topic-Beschriftung; Werte im Supplement-CSV")


def figA7_membership_heatmap(data: dict) -> None:
    fen = list(FENSTER)
    breite = "double" if len(fen) > 1 else "mid"
    # Panels so breit wie ihre Zahl der Topics, aber keines schmaler als ein Fuenftel des breitesten: sonst passen die Namen nicht darunter
    anzahl = [float(len(data[ph]["classified"])) for ph in fen]
    fig, axes = rp.figure(breite, height_mm=72, ncols=len(fen),
                          gridspec_kw={"width_ratios": anzahl if len(fen) < 3 else [max(a_, 0.45 * max(anzahl)) for a_ in anzahl]})
    axes = np.atleast_1d(axes)
    schwellen = []
    for ax, ph, letter in zip(axes, fen, "ABC"):
        df = data[ph]["classified"].sort_values("margin", ascending=False)
        cols = ["m_ws", "m_ec", "m_trend", "m_latent"]
        im = rp.flaeche(ax, df[cols].values.T, rp.CMAP_SEQ, 0, 1, aspect="auto")
        ax.set_yticks(range(4)); ax.set_yticklabels([rp.CLASS_EN[MEMB_LABEL[c]] for c in cols] if ph == fen[0] else ["", "", "", ""])
        n = len(df); n05 = int((df["margin"] < 0.05).sum()); n10 = int((df["margin"] < 0.10).sum())
        marken = []
        for k, lab in ((n - n10, "0.10"), (n - n05, "0.05")):    # Schwellen der Margin, nach der die Topics geordnet sind
            ax.axvline(k - 0.5, color=rp.TEXT, lw=0.7, ls="--")
            marken.append(ax.text(k - 0.5, -0.7, lab, ha="center", va="bottom", fontsize=rp.FS["small"], color=rp.TEXT))
        schwellen.append(marken)
        ax.set_xticks([0, n - 1]); ax.set_xticklabels(["1", str(n)])
        ax.set_xlabel(f"{phase_label(ph)}: topics ranked by margin (high to low)" if len(fen) < 3
                      else f"{phase_label(ph)}: topics\nranked by margin (high to low)")
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(length=0)
        if len(fen) > 1:
            rp.panel(ax, letter, y=1.12, x=-0.012)
    if len(fen) > 1:
        fig.subplots_adjust(left=0.12, right=0.978, top=0.86, bottom=0.38 if len(fen) == 2 else 0.42, wspace=0.075)
    else:
        fig.subplots_adjust(left=0.16, right=0.975, top=0.88, bottom=0.38)
    cax = fig.add_axes([0.35, 0.16, 0.40, 0.04])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Membership value"); cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5); cb.outline.set_linewidth(0.5)
    for links, rechts in schwellen:                           # beruehren sich die zwei Beschriftungen, ruecken sie nach aussen
        if rp.ueberdecken(fig, links, rechts):
            links.set_ha("right"); rechts.set_ha("left")
            links.set_x(links.get_position()[0] + 0.25); rechts.set_x(rechts.get_position()[0] - 0.25)
    fig.canvas.draw()                                         # liegt eine Schwelle dicht am rechten Bildrand, steht ihre Beschriftung links von der Linie
    r_ = fig.canvas.get_renderer()
    for links, rechts in schwellen:
        for t in (links, rechts):
            if t.get_window_extent(r_).x1 > fig.bbox.x1 - 1.0:
                t.set_ha("right")
        if rp.ueberdecken(fig, links, rechts):                # beide stehen links ihrer Linien: die linke Beschriftung rueckt eine Zeile hoeher
            links.set_y(links.get_position()[1] - 0.55)
    rp.save(fig, "FigA7_membership_heatmap", breite, OUT_DIR)


def a8_skala(data: dict, n_top: int = 6):
    """Skala und Ringe der Detailradare (FigA8a und FigA8b werden als Paar gelesen, deshalb fuer beide Phasen gleich).

    Fest wie im berichteten Lauf (RADAR_A8_RANGE), solange die gezeigten Topics beider Phasen hineinpassen. Liegt ein
    Wert ausserhalb, wird die Skala fuer beide Phasen gemeinsam in Schritten von 1.5 erweitert.
    """
    rmax, rmin = RADAR_A8_RANGE
    werte = []
    for ph in FENSTER:
        df = data[ph]["classified"]
        top = df[df["signal_type"] == MEMB_LABEL["m_ws"]].sort_values("ws_distance").head(n_top)
        if len(top):
            werte.append(top[DIM_NAMES].values.astype(float))
    if werte:
        hoch = max(float(np.nanmax(w)) for w in werte)
        tief = min(float(np.nanmin(w)) for w in werte)
        if hoch > rmax or tief < rmin:
            rmax = max(rmax, 1.5 * float(np.ceil(hoch / 1.5)))
            rmin = min(rmin, 1.5 * float(np.floor(tief / 1.5)))
            print(f"  FigA8: Skala auf {rmin:g} bis {rmax:g} erweitert (gezeigte Werte von {tief:.2f} bis {hoch:.2f})")
    schritt = 1.5 if rmax - rmin <= 6.0 else 3.0
    ringe = [schritt * k for k in range(int(np.ceil(rmin / schritt - 1e-9)), int(np.floor(rmax / schritt + 1e-9)) + 1)]
    return rmax, rmin, ringe, [f"{v:.1f}".replace("-", "$-$") for v in ringe]


def figA8_ws_detail_radars(data: dict, ph: int, n_top: int = 6) -> None:
    df, kw = data[ph]["classified"], data[ph]["kw"]
    ws = df[df["signal_type"] == "Weak Signal"].sort_values("ws_distance")
    top = ws.head(n_top)
    if top.empty:
        raise ValueError("FigA8: keine Weak-Signal-Topics in der Phase")
    fig, axes = rp.figure("double", height_mm=118, nrows=2, ncols=3, polar=True)
    axes = axes.flatten()
    med = ws[DIM_NAMES].median().tolist()
    # Fuer beide Phasen gleiche Skala: FigA8a und FigA8b werden als Paar gelesen. Fest wie im berichteten Lauf, solange
    # die gezeigten Topics hineinpassen, sonst gemeinsam erweitert (a8_skala).
    rmax, rmin, ringe, ringnamen = a8_skala(data, n_top)
    for i, (idx, row) in enumerate(top.iterrows()):
        ax = axes[i]
        ang = radar_axes(ax, rp.DIM_EN_CODES, rmin=rmin, rmax=rmax, label_pad=1, codes=True)
        a = closed(ang)
        ax.plot(a, closed(med), color=rp.REF_LINE, ls="--", lw=0.7, zorder=2)
        ax.plot(a, closed(row[DIM_NAMES].tolist()), color=rp.CLASS_COLOR["Weak Signal"], lw=1.0, marker="o", markersize=2.5,
                markeredgecolor=rp.CLASS_EDGE["Weak Signal"], markeredgewidth=0.4, zorder=3)
        ax.fill(a, closed(row[DIM_NAMES].tolist()), color=rp.CLASS_COLOR["Weak Signal"], alpha=0.10, zorder=2)
        rp.radial_ticks(ax, ringe, ringnamen, angle_deg=36)
        kws = lead_terms([w for w, _ in kw.get(idx, [])])
        other = max(row["m_trend"], row["m_ec"], row["m_latent"])
        # pad 6 war zu wenig: die Beschriftung der Achse am oberen Rand des Radars lag auf der
        # zweiten Titelzeile und hat den m_ws-Wert ueberdeckt.
        ax.set_title(f"T{idx}: {kws}\n$m_{{\\mathrm{{ws}}}}$ = {row['m_ws']:.2f}, margin {row['m_ws'] - other:.2f}",
                     fontsize=rp.FS["annot"], pad=17, color=rp.TEXT, linespacing=1.3)
        rp.panel(ax, "ABCDEF"[i], polar=True)
    for ax in axes[len(top):]:                 # weniger Weak-Signal-Topics als Felder: die uebrigen bleiben leer
        ax.set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], color=rp.CLASS_COLOR["Weak Signal"], marker="o", markersize=3, lw=1.0, label="Topic profile"),
                        Line2D([0], [0], color=rp.REF_LINE, ls="--", lw=0.7,
                               label="Median of all Weak Signal topics" if phase_feld(ph) else "Weak Signal median of the phase")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.05, right=0.95, top=0.84, bottom=0.10, hspace=0.72, wspace=0.35)
    rp.ringwerte_freistellen(fig, axes[:len(top)], bisher=36.0)
    if phase_feld(ph):                                        # Name des Fensters (bisher nur im Dateinamen)
        fig.text(0.985, 0.985, phase_label(ph), ha="right", va="top", fontsize=rp.FS["label"], fontweight="bold", color=rp.TEXT)
    rp.save(fig, f"FigA8{'abc'[ph - 1]}_ws_detail_radars_phase{phase_nr(ph)}", "double", OUT_DIR)


def a9_grenzen(werte) -> tuple:
    """Grenzen und Ringe der Radarachse in FigA9 aus den gezeigten Werten. Die bisherigen Grenzen (-0.4 und 1.0, Ringe alle
    0.4) sind das Mindestmass; liegt ein Wert ausserhalb, waechst die Achse um ganze Ringe, statt das Profil abzuschneiden
    (Pruefbericht Nr. 31; im Lauf H-20261222 liegt das 90. Perzentil einer Dimension im Fenster 2003 bis 2007 bei 1,07)."""
    werte = [float(v) for v in werte if np.isfinite(v)]
    hoch, tief = (max(werte), min(werte)) if werte else (0.0, 0.0)
    rmax = 1.0 if hoch <= 1.0 else round(0.4 * float(np.ceil(hoch / 0.4 - 1e-9)) + 0.2, 10)
    rmin = -0.4 if tief >= -0.4 else round(0.4 * float(np.floor(tief / 0.4 + 1e-9)), 10)
    ringe = [round(0.4 * k, 10) for k in range(int(round(rmin / 0.4)), int(np.floor(rmax / 0.4 + 1e-9)) + 1)]
    return rmin, rmax, ringe, [f"{v:.1f}".replace("-", "$-$") for v in ringe]


def figA9_structure_compare(data: dict, q: float = 0.90) -> None:
    labels = RADAR_LABELS
    fen = list(FENSTER)
    if len(fen) > 2:
        print("  FigA9 uebersprungen: drei Fenster uebereinander sind in einem Radar nicht lesbar (je Feld zeichnen)")
        return
    fig, ax = rp.figure("mid", height_mm=110, polar=True)

    def prof(df, fn):
        return closed([fn(df[d].dropna()) for d in DIM_NAMES])
    gezeigt = [prof(data[ph]["classified"], fn)[:-1] for ph in fen for fn in (lambda s: s.quantile(q), lambda s: s.median())]
    rmin, rmax, ringe, ringnamen = a9_grenzen([v for p in gezeigt for v in p])
    if (rmin, rmax) != (-0.4, 1.0):
        print(f"  FigA9: Achse auf {rmin:g} bis {rmax:g} erweitert (gezeigte Werte von {min(v for p in gezeigt for v in p):.2f} "
              f"bis {max(v for p in gezeigt for v in p):.2f})")
    ang = radar_axes(ax, labels, rmin=rmin, rmax=rmax, label_pad=4)
    a = closed(ang)
    # Phase 2 breit und zuerst, Phase 1 schmal darueber: an drei von fuenf Ecken liegen die
    # Werte fast aufeinander, vorher war Phase 1 dort vollstaendig verdeckt.
    for ph, lw_p, ms in ((2, 2.2, 5.0), (1, 1.0, 2.8)):
        if ph not in fen:
            continue
        df = data[ph]["classified"]
        ax.plot(a, prof(df, lambda s: s.quantile(q)), color=rp.PHASE_COLOR[ph], ls="-", lw=lw_p,
                marker=rp.PHASE_MARKER[ph], markersize=ms, zorder=3 + (ph == 1))
        ax.plot(a, prof(df, lambda s: s.median()), color=rp.PHASE_COLOR[ph], ls=":", lw=max(0.9, lw_p - 0.9),
                marker=rp.PHASE_MARKER[ph], markersize=max(2.2, ms - 1.6), markerfacecolor="white",
                zorder=3 + (ph == 1))
    rp.radial_ticks(ax, ringe, ringnamen, angle_deg=100)
    # Legende in zwei Bloecken: Phase (Farbe und Marker) und Statistik (Linientyp). Vorher stand
    # die Phasenbezeichnung viermal in voller Laenge.
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], color=rp.PHASE_COLOR[1], lw=1.0, marker="o", markersize=2.8,
                 label=f"{phase_label(1)}, $n$ = {len(data[1]['classified'])}")]
    if 2 in fen:
        hs.append(Line2D([0], [0], color=rp.PHASE_COLOR[2], lw=2.2, marker="s", markersize=5.0,
                         label=f"{phase_label(2)}, $n$ = {len(data[2]['classified'])}"))
    hs += [Line2D([0], [0], color=rp.TEXT_MUTED, lw=1.2, ls="-", label="90th percentile"),
          Line2D([0], [0], color=rp.TEXT_MUTED, lw=1.0, ls=":", marker="o", markersize=2.4,
                 markerfacecolor="white", label="Median")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2 if 2 in fen else 3, columnspacing=1.0)
    fig.subplots_adjust(left=0.22, right=0.78, top=0.90, bottom=0.24)
    rp.ringwerte_freistellen(fig, [ax], bisher=100.0)
    rp.save(fig, "FigA9_structure_compare_phases", "mid", OUT_DIR)


def figA10_topic_quality() -> None:
    fen = list(FENSTER)
    guete = {ph: pd.read_csv(PHASES[ph]["dir"] / "topic_quality_per_topic.csv") for ph in fen}
    specs = [("c_v", "Coherence per topic, $C_{\\mathrm{v}}$ (top-10)"),
             ("c_npmi", "Coherence per topic, $C_{\\mathrm{NPMI}}$ (top-10)")]
    fig, axes = rp.figure("double", height_mm=58, ncols=2)
    for ax, (col, lab), letter in zip(axes, specs, "AB"):
        dat = [guete[ph][col].dropna().values for ph in fen]
        kasten = ax.boxplot(dat, tick_labels=[phase_label_n(ph, len(guete[ph])) for ph in fen], widths=0.45,
                            patch_artist=True, showmeans=True,
                            medianprops=dict(color=rp.TEXT, lw=1.0),
                            meanprops=dict(marker="D", markersize=3.5),
                            flierprops=dict(marker="o", markerfacecolor="none", markersize=2.5, markeredgewidth=0.5),
                            boxprops=dict(lw=0.8), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
        for i, ph in enumerate(fen):                          # Kasten, Antennen, Mittel und Ausreisser in der Farbe des Felds, Median schwarz
            farbe = rp.feld_farbe(phase_feld(ph))
            kasten["boxes"][i].set(facecolor=rp.feld_farbe(phase_feld(ph), "hell"), edgecolor=farbe)
            for teil in kasten["whiskers"][2 * i:2 * i + 2] + kasten["caps"][2 * i:2 * i + 2]:
                teil.set_color(farbe)
            kasten["means"][i].set(markerfacecolor=farbe, markeredgecolor=farbe)
            kasten["fliers"][i].set_markeredgecolor(farbe)
        ax.set_ylabel(lab)
        if col == "c_npmi":       # nur hier liegt die Null im Wertebereich; in Panel A war sie eine zweite Grundlinie
            ax.axhline(0, color=rp.REF_LINE, ls="--", lw=0.5)
        rp.grid(ax); rp.panel(ax, letter)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.26, wspace=0.30)
    rp.save(fig, "FigA10_topic_quality_boxplots", "double", OUT_DIR)


def figA11_perturbation_by_class() -> None:
    fen = list(FENSTER)
    breite = "double" if len(fen) > 1 else "single"
    hoehe = 62.0 if len(fen) > 1 else 70.0                    # 4 mm mehr als bis zum 27.12.2026: die Achse nennt jetzt die Margin
    fig, axes = rp.figure(breite, height_mm=hoehe, ncols=len(fen), sharey=True)
    axes = np.atleast_1d(axes)
    classes = ["<0.05", "0.05-0.10", ">=0.10"]; labs = ["below 0.05", "0.05 to below 0.10", "at least 0.10"]
    if len(fen) != 2:                                         # schmale Panels: die mittlere Klasse in zwei Zeilen
        labs = ["below 0.05", "0.05 to\nbelow 0.10", "at least 0.10"]
    tabellen = {}
    for ph in fen:
        _, sp = pert_paths(ph)
        if sp is None:
            plt.close(fig)
            raise FileNotFoundError("FigA11: perturbation_summary.csv nicht gefunden (--perturbation-dir setzen)")
        tabellen[ph] = pd.read_csv(sp)
    # Obere Grenze: 45 % wie bisher, solange jeder Balken mit seiner Zahl hineinpasst; sonst waechst die Achse in Schritten
    # von 5 Punkten (Pruefbericht Nr. 31). Gemeinsam fuer beide Panels (sharey).
    hoechster = max(100 * float(t[np.isclose(t.noise_sd_share, s_)].iloc[0][f"flip_rate_{c}"]) for t in tabellen.values() for s_ in NOISE for c in classes)
    oben = 45.0 if hoechster <= 41.0 else min(104.0, 5.0 * float(np.ceil((hoechster + 4.0) / 5.0)))
    for ax, ph, letter in zip(axes, fen, "ABC"):
        summ = tabellen[ph]
        x = np.arange(3); w = 0.26
        for i, (s, stufe) in enumerate(zip(NOISE, rp.feld_stufen(phase_feld(ph)))):
            row = summ[np.isclose(summ.noise_sd_share, s)].iloc[0]
            vals = [100 * row[f"flip_rate_{c}"] for c in classes]
            bars = rp.schraffierte_balken(ax, x + (i - 1) * w, vals, w - 0.03, stufe, NOISE_HATCH[s])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, "0" if v == 0 else ("<1" if v < 1 else f"{v:.0f}"),
                        ha="center", va="bottom", fontsize=rp.FS["small"], color=rp.TEXT)
        ax.set_xticks(x); ax.set_xticklabels([f"{l}\n($n$ = {int(summ.iloc[0][f'n_{c}'])})" for c, l in zip(classes, labs)])
        ax.set_xlabel("Margin")
        ax.set_ylim(0, oben)
        ax.text(0.98, 0.97, phase_label(ph), transform=ax.transAxes, ha="right", va="top", fontsize=rp.FS["annot"])
        rp.grid(ax)
        if len(fen) > 1:
            rp.panel(ax, letter)
    axes[0].set_ylabel("Replicates with a changed\nconfiguration (%)")
    felder = [phase_feld(ph) for ph in fen]
    zwei_farben = len({rp.feld_farbe(f) for f in felder}) > 1           # zwei Kaestchen je Zeile: jedes breit genug fuer sein Muster
    rp.legende(axes[0], [(rp.je_feld(felder, lambda f, i=i, s=s: rp.muster_griff(rp.feld_stufen(f)[i], NOISE_HATCH[s])),
                          f"Noise of {int(s * 100)}% of SD") for i, s in enumerate(NOISE)], loc="upper right", bbox_to_anchor=(0.98, 0.88),
               handlelength=3.4 if zwei_farben else 1.7, **rp.LEGENDE_WEISS)
    if len(fen) == 2:
        fig.subplots_adjust(left=0.08, right=0.99, top=1.0 - 5.8 / hoehe, bottom=17.9 / hoehe, wspace=0.08)
    elif len(fen) == 1:
        fig.subplots_adjust(left=0.165, right=0.975, top=1.0 - 2.0 / hoehe, bottom=20.5 / hoehe)
    else:
        fig.subplots_adjust(left=0.08, right=0.99, top=1.0 - 5.8 / hoehe, bottom=19.7 / hoehe, wspace=0.08)
    rp.save(fig, "FigA11_perturbation_flip_by_margin_class", breite, OUT_DIR)


# ================================================================ PARKPLATZ (Option B)
def load_cross(data: dict) -> dict:
    matches = pd.read_csv(CROSS_DIR / "topic_matches_mutual.csv")
    return {"p1": data[1], "p2": data[2], "matches": matches}


def _ribbon(x0, y0t, y0b, x1, y1t, y1b, c=0.5):
    cx0 = x0 + c * (x1 - x0); cx1 = x1 - c * (x1 - x0)
    verts = [(x0, y0t), (cx0, y0t), (cx1, y1t), (x1, y1t), (x1, y1b), (cx1, y1b), (cx0, y0b), (x0, y0b), (x0, y0t)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    return MPath(verts, codes)


def figP1_migration_sankey(cross: dict) -> None:
    m = cross["matches"].copy()
    c1, c2 = cross["p1"]["classified"], cross["p2"]["classified"]
    m["p1_class"] = m["phase1_topic"].map(c1["signal_type"]); m["p2_class"] = m["phase2_topic"].map(c2["signal_type"])
    m = m.dropna(subset=["p1_class", "p2_class"])
    cell = m.groupby(["p1_class", "p2_class"]).size().reset_index(name="count")
    idx = {c: i for i, c in enumerate(CLS)}
    cell["i"] = cell["p1_class"].map(idx); cell["j"] = cell["p2_class"].map(idx)
    t1 = m.groupby("p1_class").size().reindex(CLS, fill_value=0); t2 = m.groupby("p2_class").size().reindex(CLS, fill_value=0)
    total = max(int(t1.sum()), int(t2.sum()), 1)
    gap = 0.035; usable = 1.0 - gap * (len(CLS) - 1); unit = usable / total

    def stack(tot):
        out, cur = [], 1.0
        for h in (tot / total).values * usable:
            out.append((cur, cur - h)); cur -= h + gap
        return out
    s1, s2 = stack(t1), stack(t2)
    src, cur = {}, [t for t, _ in s1]
    for _, r in cell.sort_values(["i", "j"]).iterrows():
        h = r["count"] * unit; src[(r["i"], r["j"])] = (cur[r["i"]], cur[r["i"]] - h); cur[r["i"]] -= h
    tgt, cur = {}, [t for t, _ in s2]
    for _, r in cell.sort_values(["j", "i"]).iterrows():
        h = r["count"] * unit; tgt[(r["i"], r["j"])] = (cur[r["j"]], cur[r["j"]] - h); cur[r["j"]] -= h
    fig, ax = rp.figure("double", height_mm=92)
    xl, xr, bw = 0.17, 0.83, 0.025
    for _, r in cell.sort_values("count", ascending=False).iterrows():
        k = (r["i"], r["j"]); y0t, y0b = src[k]; y1t, y1b = tgt[k]
        # Schraffur je Quellklasse: ohne sie war die Farbe alleiniger Traeger und die
        # Graustufenfassung nicht mehr auflesbar (alle Baender lagen zwischen Grauwert 140 und 200).
        ax.add_patch(mpatches.PathPatch(_ribbon(xl, y0t, y0b, xr, y1t, y1b), facecolor=rp.CLASS_COLOR[r["p1_class"]],
                                        alpha=0.55, edgecolor="white", linewidth=0.4,
                                        hatch=rp.CLASS_HATCH[r["p1_class"]], zorder=2))
    zahlen = {"links": [], "rechts": []}
    # Eine Zahl traegt jedes Band ab drei Paaren (wie bisher) und jedes, das mindestens so hoch ist wie die Zahl selbst: bei
    # wenigen Paaren (kleine Fenster) ist schon das Band eines einzelnen Paars hoch genug und blieb bisher ohne Zahl.
    zahl_hoehe = 1.15 * rp.FS["small"] / 72.0 * 25.4 / (92.0 * 0.99) * 1.11        # Hoehe der Zahl in Einheiten der Achse
    for _, r in cell.iterrows():
        if r["count"] >= 3 or r["count"] * unit >= zahl_hoehe:
            k = (r["i"], r["j"])
            zahlen["links"].append(ax.text(xl + 0.008, sum(src[k]) / 2, str(int(r["count"])), ha="left", va="center",
                                           fontsize=rp.FS["small"], color=rp.TEXT, zorder=4))
            zahlen["rechts"].append(ax.text(xr - 0.008, sum(tgt[k]) / 2, str(int(r["count"])), ha="right", va="center",
                                            fontsize=rp.FS["small"], color=rp.TEXT, zorder=4))
    knoten = []
    for st, tot, x, ha, dx in ((s1, t1, xl - bw, "right", -0.010), (s2, t2, xr, "left", bw + 0.010)):
        seite = []
        for k, (top, bot) in enumerate(st):
            ax.add_patch(mpatches.Rectangle((x, bot), bw, top - bot, facecolor=rp.CLASS_COLOR[CLS[k]], edgecolor=rp.CLASS_EDGE[CLS[k]],
                                            linewidth=0.4, zorder=3))
            seite.append(ax.text(x + dx, (top + bot) / 2, f"{rp.CLASS_EN[CLS[k]]}\n$n$ = {int(tot.iloc[k])}", ha=ha, va="center",
                                 fontsize=rp.FS["annot"], color=rp.TEXT, linespacing=1.2))
        knoten.append(seite)
    ax.text(xl - bw / 2, 1.03, phase_label(1), ha="center", va="bottom", fontsize=rp.FS["label"], fontweight="bold")
    ax.text(xr + bw / 2, 1.03, phase_label(2), ha="center", va="bottom", fontsize=rp.FS["label"], fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(-0.01, 1.10); ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    # Namen duenner oder leerer Knoten ruecken auseinander, bis sie einander nicht mehr beruehren: erst von oben nach unten,
    # dann, falls der unterste den Rand erreicht, von unten nach oben. Gemessen am fertigen Layout.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    je_einheit = ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1]      # Pixel je Einheit der Hochachse
    luft = 1.5 * fig.dpi / 72.0
    for seite in knoten:
        hoehe = [t.get_window_extent(rend).height for t in seite]
        mitte = [ax.transData.transform(t.get_position())[1] for t in seite]
        mitte[0] = min(mitte[0], ax.transData.transform((0, 1.02))[1] - hoehe[0] / 2 - luft)    # unter dem Namen des Fensters bleiben
        for i in range(1, len(seite)):                         # nach unten schieben
            mitte[i] = min(mitte[i], mitte[i - 1] - (hoehe[i - 1] + hoehe[i]) / 2 - luft)
        boden = ax.transData.transform((0, -0.005))[1] + hoehe[-1] / 2
        if mitte[-1] < boden:                                  # unten kein Platz: von unten nach oben
            mitte[-1] = boden
            for i in range(len(seite) - 2, -1, -1):
                mitte[i] = max(mitte[i], mitte[i + 1] + (hoehe[i + 1] + hoehe[i]) / 2 + luft)
        for t, y_px in zip(seite, mitte):
            alt_px = ax.transData.transform(t.get_position())[1]
            if abs(y_px - alt_px) > 0.5:
                t.set_y(t.get_position()[1] + (y_px - alt_px) / je_einheit)
    for seite, schritt in (("links", 0.022), ("rechts", -0.022)):   # zwei Zahlen an benachbarten duennen Baendern: die untere rueckt ein
        reihe = sorted(zahlen[seite], key=lambda t: -t.get_position()[1])
        for oben, unten in zip(reihe[:-1], reihe[1:]):
            if rp.ueberdecken(fig, oben, unten):
                unten.set_x(unten.get_position()[0] + schritt)
    rp.save(fig, "FigP1_migration_sankey", "double", OUT_DIR, note=f"{len(m)} mutual-best pairs")


def skala_figP2(mean, n, vmax: float) -> tuple:
    """Teilstriche, ihre Beschriftung und die Spitzen des Farbbalkens von FigP2: (Liste der Werte, Liste der Texte, extend).

    Die Teilstriche liegen innerhalb der Skala (-vmax bis vmax), in Schritten von 0,1 und unter einer Grenze von 0,2 in Schritten
    von 0,05. Bis zum 25.12.2026 standen sie fest bis 0,30: Lag die Grenze darunter (fruehestes Paar des Laufs H-20261222: 0,10),
    weiteten sie die Achse des Balkens, und er blieb ausserhalb der Skala weiss. Zellen mit weniger als drei Paaren tragen die
    Endfarbe, wenn ihr Wert ueber die Grenze hinausgeht; eine Spitze am Balken zeigt das an (extend: "min", "max" oder "both",
    sonst "neither")."""
    schritt = 0.1 if vmax >= 0.2 - 1e-9 else 0.05
    k = int(np.floor(vmax / schritt + 1e-9))
    ticks = [round(schritt * q, 2) for q in range(-k, k + 1)]
    marken = [("0.00" if t == 0 else f"{t:+.2f}").replace("-", "$-$") for t in ticks]
    wenige = (np.asarray(n) > 0) & (np.asarray(n) < 3) & np.isfinite(np.asarray(mean, dtype=float))
    werte = np.asarray(mean, dtype=float)[wenige]
    unten, oben = bool((werte < -vmax - 1e-12).any()), bool((werte > vmax + 1e-12).any())
    spitzen = "both" if unten and oben else "min" if unten else "max" if oben else "neither"
    return ticks, marken, spitzen


def figP2_membership_shift(cross: dict) -> None:
    m = cross["matches"].copy(); c1, c2 = cross["p1"]["classified"], cross["p2"]["classified"]
    m["p1_class"] = m["phase1_topic"].map(c1["signal_type"]); m["p2_class"] = m["phase2_topic"].map(c2["signal_type"])
    m["delta"] = m["phase2_topic"].map(c2["m_ws"]) - m["phase1_topic"].map(c1["m_ws"])
    m = m.dropna(subset=["p1_class", "p2_class", "delta"])
    mean = np.full((4, 4), np.nan); n = np.zeros((4, 4), dtype=int)
    for i, a in enumerate(CLS):
        for j, b in enumerate(CLS):
            sub = m[(m["p1_class"] == a) & (m["p2_class"] == b)]; n[i, j] = len(sub)
            if len(sub):
                mean[i, j] = sub["delta"].mean()
    robust = np.abs(mean[(n >= 3) & np.isfinite(mean)]); vmax = max(float(robust.max()) if robust.size else 0.1, 0.1)
    fig, ax = rp.figure("single", height_mm=78)
    norm = plt.Normalize(-vmax, vmax)
    for i in range(4):
        for j in range(4):
            if n[i, j] == 0:
                fc, tc, txt = "white", "#bbbbbb", ""
            elif n[i, j] < 3:
                # frueher flach grau: die beiden groessten Positivwerte sahen dadurch aus wie Null.
                # Jetzt normale Farbe plus Schraffur als Vorbehalt "zu wenige Paare".
                fc = rp.CMAP_DIV(norm(np.clip(mean[i, j], -vmax, vmax))); tc = rp.TEXT
                txt = f"{mean[i, j]:+.2f}\n($n$ = {n[i, j]})"
            else:
                fc = rp.CMAP_DIV(norm(mean[i, j])); tc = "white" if abs(mean[i, j]) > 0.55 * vmax else rp.TEXT
                txt = f"{mean[i, j]:+.2f}\n($n$ = {n[i, j]})"
            hat = "///" if 0 < n[i, j] < 3 else ""
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=fc, edgecolor="white", linewidth=1.2,
                                       hatch=hat))
            if txt:
                bb = dict(facecolor="white", edgecolor="none", pad=0.8) if hat else None
                ax.text(j, i, txt.replace("-", "$-$"), ha="center", va="center", fontsize=rp.FS["tick"],
                        color=tc, bbox=bb, zorder=4)
            elif n[i, j] == 0:
                ax.text(j, i, "$n$ = 0", ha="center", va="center", fontsize=rp.FS["tick"], color="#aaaaaa", zorder=4)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(3.5, -0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([rp.CLASS_EN[c].replace(" ", "\n") for c in CLS])
    ax.set_yticks(range(4)); ax.set_yticklabels([rp.CLASS_EN[c].replace(" ", "\n") for c in CLS])
    if phase_feld(1):
        ax.set_xlabel(f"Configuration in {phase_kurz(2)}"); ax.set_ylabel(f"Configuration in {phase_kurz(1)}")
    else:
        ax.set_xlabel(f"Phase {phase_nr(2)} configuration"); ax.set_ylabel(f"Phase {phase_nr(1)} configuration")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ticks, marken, spitzen = skala_figP2(mean, n, vmax)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=rp.CMAP_DIV), ax=ax, fraction=0.045, pad=0.04, extend=spitzen)
    cb.set_label(f"Mean $\\Delta m_{{\\mathrm{{ws}}}}$ ({phase_kurz(2)} $-$ {phase_kurz(1)})")
    cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5); cb.outline.set_linewidth(0.5)
    cb.set_ticks(ticks)
    cb.set_ticklabels(marken)                                # Vorzeichen wie in den Zellen
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="#999999", hatch="///", linewidth=0.5,
                             label="fewer than three matched pairs")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, handler_map={Patch: rp.MusterZeichner()})
    # 25.12.: right 0.845 -> 0.82. Mit den Jahren im Namen der Fenster lag die Beschriftung der Farbskala 0,5 pt vom rechten Rand
    # und ragte mit Arial darueber hinaus.
    fig.subplots_adjust(left=0.24, right=0.82, top=0.97, bottom=0.28)
    rp.save(fig, "FigP2_membership_shift_heatmap", "single", OUT_DIR)


def figP3_signature_scatter(cross: dict) -> None:
    m = cross["matches"].copy(); kw2 = cross["p2"]["kw"]
    x = m["cosine"].values; y = m["jaccard"].values
    x_lo, x_hi = np.quantile(x, [1 / 3, 2 / 3]); y_lo, y_hi = np.quantile(y, [1 / 3, 2 / 3])
    stable = (x >= x_hi) & (y >= y_hi); drift = (x >= x_hi) & (y < y_lo); ec_pre = x < x_lo
    other = ~(stable | drift | ec_pre)
    fig, ax = rp.figure("mid", height_mm=88)
    x_min, x_max = x.min() - 0.02, x.max() + 0.012; y_min, y_max = -0.03, y.max() + 0.06
    # Zonen in drei unterscheidbaren Grautoenen statt in Klassen-Pastelltoenen: die alten
    # Toene lagen im Graustufendruck 3 von 255 auseinander und liehen sich Klassenfarben aus.
    ax.add_patch(plt.Rectangle((x_hi, y_hi), x_max - x_hi, y_max - y_hi, facecolor="#e6e6e6", lw=0, zorder=0))
    ax.add_patch(plt.Rectangle((x_hi, y_min), x_max - x_hi, y_lo - y_min, facecolor="#f0f0f0", lw=0, zorder=0))
    ax.add_patch(plt.Rectangle((x_min, y_min), x_lo - x_min, y_max - y_min, facecolor="#f7f7f7", lw=0, zorder=0))
    for v in (x_lo, x_hi):
        ax.axvline(v, color=rp.REF_LINE, ls=":", lw=0.6, zorder=1)
    for v in (y_lo, y_hi):
        ax.axhline(v, color=rp.REF_LINE, ls=":", lw=0.6, zorder=1)
    ax.scatter(x[stable], y[stable], s=14, marker="s", facecolor=rp.TEXT, edgecolor=rp.TEXT, linewidths=0.4, zorder=3,
               label=f"Stable core and vocabulary ($n$ = {stable.sum()})")
    ax.scatter(x[ec_pre], y[ec_pre], s=14, marker="v", facecolor="white", edgecolor=rp.TEXT, linewidths=0.7, zorder=3,
               label=f"Semantically unstable ($n$ = {ec_pre.sum()})")
    ax.scatter(x[drift], y[drift], s=30, marker="*", facecolor=rp.TEXT, edgecolor=rp.TEXT, linewidths=0.4, zorder=4,
               label=f"Concept drift ($n$ = {drift.sum()})")
    ax.scatter(x[other], y[other], s=9, marker=".", facecolor="#9a9a9a", edgecolor="none", zorder=2,
               label=f"Outside signature zones ($n$ = {other.sum()})")   # Restklasse zuletzt, wie ueberall
    order = sorted(np.where(drift)[0], key=lambda i: (-y[i], -x[i]))
    # feste, paarweise verschiedene Versaetze: die vier Punkte liegen als zwei Paare fast
    # aufeinander, mit nur zwei Versaetzen ueberdeckten sich Ziffer 2 und 3.
    # Bezugslinie, weil die vier Punkte als zwei fast deckungsgleiche Paare liegen und
    # eine blosse Ziffer daneben nicht sagt, zu welchem Stern sie gehoert.
    offs = [(17, 12), (-20, 12), (17, -14), (-20, -14)]
    for rank, i in enumerate(order):
        ax.annotate(str(rank + 1), (x[i], y[i]), textcoords="offset points", xytext=offs[rank % 4],
                    fontsize=rp.FS["annot"], color=rp.TEXT, zorder=6, ha="center", va="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8),
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=rp.TEXT_MUTED, shrinkA=2, shrinkB=3))
        t2 = int(m.iloc[i]["phase2_topic"]); print(f"    drift ({rank + 1}) P2#{t2}: {', '.join(w for w, _ in kw2.get(t2, [])[:2])}")
    zp = dict(fontsize=rp.FS["annot"], color=rp.TEXT_MUTED, zorder=2)
    ax.text(0.985, 0.975, "trend precondition", transform=ax.transAxes, ha="right", va="top", **zp)
    ax.text(0.985, 0.02, "concept drift", transform=ax.transAxes, ha="right", va="bottom", **zp)
    # „phase" ist im Paper fuer die beiden Korpusphasen belegt, deshalb hier ausgeschrieben.
    ax.text(0.015, 0.02, "emergent precondition", transform=ax.transAxes, ha="left", va="bottom", **zp)
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Semantic similarity $\\sigma_{\\mathrm{sem}}$ (SBERT centroid cosine)")
    ax.set_ylabel("Lexical similarity $\\sigma_{\\mathrm{lex}}$ (Jaccard, top-15 keywords)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.93))
    rp.grid(ax, "both")
    # 25.12.: right 0.98 -> 0.975, die Beschriftung des letzten Teilstrichs lag 1,2 pt vom rechten Rand.
    fig.subplots_adjust(left=0.10, right=0.975, top=0.97, bottom=0.14)
    rp.save(fig, "FigP3_signature_scatter", "mid", OUT_DIR)


# ================================================================ main
def main() -> None:
    global OUT_DIR, PERT_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="kommagetrennte Praefixe, z. B. Fig2,FigA3")
    ap.add_argument("--perturbation-dir", default=None, help="Ordner mit phase1/ und phase2/ (perturbation_*.csv), falls nicht im Output")
    ap.add_argument("--out", default=None, help="Zielordner (Standard figures_rp/ im Pipeline-Ordner)")
    ap.add_argument("--layout", default="melden", choices=("aus", "melden", "streng"),
                    help="Pruefung des Layouts beim Speichern: Befunde melden (Standard), abbrechen oder nicht pruefen")
    ap.add_argument("--run-dir", default=None,
                    help="Laufordner mit output_phase1/2 und output_cross_phase (Standard: Pipeline-Ordner)")
    ap.add_argument("--lauf", default=None, help="Laufkennung fuer die Spalte lauf im Manifest (nur bei Fenstern mit Kurznamen des Felds)")
    a = ap.parse_args()
    global LAUF
    if a.lauf:
        LAUF = a.lauf
    if a.run_dir:
        set_run_dir(Path(a.run_dir))
    if a.out:
        OUT_DIR = Path(a.out).resolve()
    if a.perturbation_dir:
        PERT_DIR = Path(a.perturbation_dir).resolve()
    only = [s.strip() for s in a.only.split(",")] if a.only else None
    rp.LAYOUT = a.layout

    def want(name):
        return only is None or any(name.startswith(o) for o in only)

    print(f"Schrift: {rp.active_font()} | Daten: {P1_DIR.parent} | Ziel: {OUT_DIR}")
    data = {1: load_phase(1), 2: load_phase(2)}
    jobs = [
        ("FigS1", lambda: figS1_model_interface()),
        ("Fig1", lambda: fig1_configuration_profiles()),
        ("Fig2", lambda: fig2_margin_distribution(data)),
        ("Fig3", lambda: fig3_class_profiles(data)),
        # 30.09.: Schluessel = Praefix des Dateinamens. fig4_perturbation_flip speichert seit dem
        # 06.09. "Fig5_...", fig5_ws_reference_coherence "Fig4_..."; vorher waren die Schluessel vertauscht.
        ("Fig4", lambda: fig5_ws_reference_coherence(data)),
        ("Fig5", lambda: fig4_perturbation_flip(data)),
        ("Fig6", lambda: fig6_efa_loadings()),
        ("FigA1", lambda: figA1_temporal_evolution(data)),
        ("FigA2", lambda: figA2_extended_tem(data)),
        ("FigA3", lambda: figA3_scree()),
        ("FigA4", lambda: figA4_factor_correlations()),
        ("FigA5a", lambda: figA5_indicator_correlations(1)),
        ("FigA5b", lambda: figA5_indicator_correlations(2)),
        ("FigA6", lambda: figA6_dimension_heatmap(data)),
        ("FigA7", lambda: figA7_membership_heatmap(data)),
        ("FigA8a", lambda: figA8_ws_detail_radars(data, 1)),
        ("FigA8b", lambda: figA8_ws_detail_radars(data, 2)),
        ("FigA9", lambda: figA9_structure_compare(data)),
        ("FigA10", lambda: figA10_topic_quality()),
        ("FigA11", lambda: figA11_perturbation_by_class()),
    ]
    cross = None
    gescheitert = []

    def entferne_fruehere(name, behalten=()):
        """Fruehere Fassungen einer Abbildung aus dem Zielordner nehmen: Wird sie nicht neu gezeichnet, bleibt kein altes Bild
        liegen (Pruefbericht Nr. 32). behalten: Namen der Abbildungen, die eben gespeichert wurden; ihre vier Dateien bleiben.
        Alles andere unter dem Praefix verschwindet, auch Kopien, die ein Abgleich mit einer Cloud daneben gelegt hat (Name
        mit Leerzeichen und Zahl, etwa "Fig2_margin_distribution 2.png")."""
        if " " not in name and OUT_DIR.is_dir():
            bleibt = {g + e for g in behalten for e in (".pdf", ".tif", ".png", "_greyscale.png")}
            for alt in OUT_DIR.glob(f"{name}_*"):
                if alt.is_file() and alt.name not in bleibt:
                    alt.unlink()

    def versuche(name, fn):
        """Eine Abbildung, die scheitert (etwa in einer Phase mit sehr wenigen Topics), haelt die uebrigen nicht auf. Ihre
        fruehere Fassung verschwindet erst nach dem Versuch und nur, soweit sie nicht eben neu gespeichert wurde: Bestehende
        Dateien werden ueberschrieben, nicht geloescht und neu angelegt. (25.12.2026: Nach Loeschen und Neuanlegen legte ein
        Abgleich mit einer Cloud die alten Fassungen von 255 Dateien als Kopien neben die neuen.)"""
        vor = len(rp._MANIFEST)
        try:
            ergebnis = fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            plt.close("all")
            gescheitert.append(name)
            print(f"GESCHEITERT {name}: {type(e).__name__}")
            ergebnis = None
        entferne_fruehere(name, {z["file"] for z in rp._MANIFEST[vor:]})
        return ergebnis

    for name, fn in jobs:
        if want(name):
            versuche(name, fn)
    paar_gewollt = [n for n in ("FigP1", "FigP2", "FigP3") if want(n)]
    if paar_gewollt and not (CROSS_DIR / "topic_matches_mutual.csv").exists():   # fehlende Eingabe: kein stilles Auslassen (Pruefbericht Nr. 32)
        for n in paar_gewollt:
            entferne_fruehere(n)
        gescheitert.extend(paar_gewollt)
        print(f"GESCHEITERT {', '.join(paar_gewollt)}: FileNotFoundError (topic_matches_mutual.csv nicht vorhanden in {CROSS_DIR.name})")
    elif paar_gewollt:
        cross = versuche("Paardaten fuer FigP1 bis FigP3", lambda: load_cross(data))
        if cross is not None:
            if want("FigP1"):
                versuche("FigP1", lambda: figP1_migration_sankey(cross))
            if want("FigP2"):
                versuche("FigP2", lambda: figP2_membership_shift(cross))
            if want("FigP3"):
                versuche("FigP3", lambda: figP3_signature_scatter(cross))
    if phase_feld(1):                                         # neue Felder: das Manifest nennt je Abbildung Fenster und Lauf (Pruefbericht Nr. 32)
        for zeile in rp._MANIFEST:
            zeile["fenster"] = fenster_der_abbildung(zeile["file"])
            zeile["lauf"] = LAUF or ""
    rp.write_manifest(OUT_DIR)
    if rp.LAYOUT != "aus":
        mit = {n: len(b) for n, b in rp.LAYOUT_BEFUNDE.items() if b}
        print(f"Layout: {len(rp.LAYOUT_BEFUNDE)} Abbildungen geprueft, {len(mit)} mit Befunden"
              + (": " + ", ".join(f"{n.split('_')[0]} ({k})" for n, k in mit.items()) if mit else ""))
    if gescheitert:
        print("gescheitert:", ", ".join(gescheitert), "| die uebrigen Abbildungen liegen in", OUT_DIR)
        raise SystemExit(1)
    print("fertig:", OUT_DIR)


if __name__ == "__main__":
    main()
