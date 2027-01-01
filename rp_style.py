"""rp_style.py

Abbildungsstil fuer die Einreichung bei Research Policy (Elsevier).
Alle Groessen sind auf die Endbreite im Satz ausgelegt, damit nichts skaliert
werden muss (Elsevier Artwork sizing: 90 / 140 / 190 mm; Schrift im Druck
mindestens 7 pt, Indizes 6 pt; Linien 0.10 bis 1.5 pt; Farbe RGB, Druck in
Graustufen; Titel gehoeren in die Caption, nicht ins Bild).

Verwendung:
    import rp_style as rp
    fig, axes = rp.figure("double", height_mm=70, ncols=2)
    ...
    rp.panel(axes[0], "A"); rp.panel(axes[1], "B")
    rp.save(fig, "Fig2_margin_distribution", width="double")

Palette (validiert mit dem dataviz-Validator, alle Paare, Weissflaeche):
    Weak Signal      #bb4717  (Vermillion, OKLCH L 0.55)
    Emergent         #07519d  (Blau, L 0.44)
    Trend            #d6a20a  (Gold, L 0.74; Kontrast auf Weiss 2.3:1, deshalb
                              immer mit dunklem Rand oder Linientyp)
    Settled          #808080  (Grau; vierte Konfiguration, bis 7.12.2026 "Latent", bis 29.12.2026 "Complement")
    Schlechtestes CVD-Paar (protan/deutan) Delta E 11.8, Normalsicht >= 16.8;
    Graustufenwerte 100 / 68 / 160 / 128 (0 bis 255), also auch im Druck trennbar.
Zweitkodierung ist Pflicht: Marker o / s / ^ / D, Linientypen -, --, -., :,
Schraffuren fuer Flaechen. Zwei Phasen in derselben Achse laufen monochrom (Schwarz gegen Grau).
Felder (seit 26.12.2026, FIELD_COLOR): Reihen ohne Konfiguration tragen die Farbe ihres Felds.
    Quantum Computing (QC)   #006c5b  (Gruen, L 0.48; Graustufenwert 74)
    PIC                      #6c2b6f  (Violett, L 0.41; Graustufenwert 70)
    Schlechtestes Paar aller sechs Farben: Normalsicht 15.3, protan 8.3, deutan 8.4.
Im PDF steht kein Rasterbild: Matrizen zeichnet flaeche(), save() haelt die Farbbalken als Vektor und meldet ein Bild
aus imshow als Befund.
"""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib.text as _mtext
import matplotlib.collections as _mcoll
import matplotlib.colors as _mcolors
from matplotlib.legend_handler import HandlerPatch as _HandlerPatch
from matplotlib.patches import Patch as _Patch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# ------------------------------------------------------------ Zielbreiten (mm)
WIDTH_MM = {"single": 90.0, "mid": 140.0, "double": 190.0}
MAX_HEIGHT_MM = 230.0          # Sicherheitsgrenze fuer eine Satzseite mit Caption
MM = 1.0 / 25.4

# ------------------------------------------------------------------ Schrift
FS = {"base": 8.0, "label": 8.0, "tick": 7.0, "legend": 7.0, "panel": 9.0,
      "annot": 7.0, "small": 7.0, "cell": 6.5}   # Elsevier: gedruckt >= 7 pt; 6.5 nur fuer Zellwerte in Matrizen
_FONT_STACK = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]


def active_font() -> str:
    """Name der tatsaechlich verwendeten Schrift (Arial auf dem Mac, sonst Liberation Sans)."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for f in _FONT_STACK:
        if f in available:
            return f
    return "DejaVu Sans"


# Die Abbildungen entstehen mit Arial. Wo Arial fehlt (Liberation Sans in der Sitzung), sitzen Texte um bis zu etwa einen Punkt
# anders: Die Laufweiten der zwei Schriften sind gleich, die Umrisse der Zeichen und der Formelsatz nicht. Am 25.12.2026 lag die
# Beschriftung der Farbskala von FigP2 mit Liberation Sans 0,54 pt innerhalb des Rands und ragte mit Arial darueber hinaus. Mit
# einer Ersatzschrift zaehlt deshalb schon ein Text als Befund, der naeher als diese Reserve am Rand liegt.
ZIELSCHRIFT = "Arial"
RESERVE_ERSATZ_PT = 1.5


def rand_reserve() -> float:
    """Abstand in Punkt, den ein Text vom Rand der Abbildung halten muss: 0 mit der Zielschrift, sonst RESERVE_ERSATZ_PT."""
    return 0.0 if active_font() == ZIELSCHRIFT else RESERVE_ERSATZ_PT


RC = {
    "font.family": "sans-serif",
    "font.sans-serif": _FONT_STACK,
    "font.size": FS["base"],
    "axes.titlesize": FS["base"],
    "axes.labelsize": FS["label"],
    "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
    "legend.fontsize": FS["legend"], "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.labelspacing": 0.35,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "lines.linewidth": 1.0, "lines.markersize": 4.0,
    "patch.linewidth": 0.6, "hatch.linewidth": 0.35, "hatch.color": "white",
    "grid.linewidth": 0.4, "grid.color": "#d9d9d9", "grid.alpha": 1.0,
    "axes.edgecolor": "#333333", "axes.labelcolor": "#111111",
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "figure.dpi": 100,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # Schrift einbetten
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold", "mathtext.cal": "sans", "mathtext.sf": "sans", "mathtext.tt": "monospace",
    "mathtext.default": "it",   # Variablen kursiv (n, m, rho, p, C); Delta bleibt aufrecht. Wortindizes mit \mathrm{} setzen.
}
matplotlib.rcParams.update(RC)

# Farbe hat in allen Abbildungen eine feste Bedeutung (Entscheidung vom 26.12.2026). Sie nennt die Konfiguration (CLASS_COLOR), das Feld
# (FIELD_COLOR) oder das Vorzeichen eines Werts (CMAP_DIV). Eine Reihe ohne Konfiguration traegt die Farbe ihres Felds: Quantum Computing
# Gruen, PIC Violett. Schwarz steht fuer den Hauptlauf und fuer angepasste Modelle, Grau fuer das, womit verglichen wird (Nullmodelle,
# Zufall, Zonen, Bezugslinien). Vorher trugen Reihen ohne Konfiguration teils ein neutrales Blau, das im Farbton beim Blau von
# Emergent lag, teils Schwarz und Grau.
# Die zwei Feldfarben sind so gewaehlt, dass alle 15 Paare der sechs Farben unterscheidbar bleiben: Abstand in OKLab (mal 100)
# mindestens 15 bei Normalsicht und mindestens 8 bei Protanopie und Deuteranopie (Modell von Machado et al. 2009). Test L24 rechnet
# das nach. Gedruckt wird moeglicherweise in Graustufen; deshalb tragen Reihen in derselben Achse zusaetzlich Marke, Linie oder Muster.
FIELD_COLOR = {"QC": "#006c5b", "PIC": "#6c2b6f"}            # Schluessel: Kurznamen der Felder aus der Phasentabelle
# Ohne Feld (der berichtete Lauf vom Mai, ein Feld ohne eigene Farbe) gelten Graustufen. NEUTRAL_MARK ist dunkler als das Grau von
# Complement (#808080), damit eine neutrale Reihe neben den Konfigurationen nicht wie Complement aussieht.
NEUTRAL_FILL = "#6b6b6b"
NEUTRAL_MARK = "#333333"
NEUTRAL_LIGHT = "#bdbdbd"
NEUTRAL_HELL = "#e2e2e2"
STEP_GREY = ["#d0d0d0", "#8f8f8f", "#4a4a4a"]
# Rollen einer Reihe: Anteil Weiss in der Farbe des Felds und der neutrale Ton
ROLLEN = {"marke": (0.0, NEUTRAL_MARK),                       # Marken und Linien
          "flaeche": (0.18, NEUTRAL_FILL),                    # Balken eines Histogramms
          "spanne": (0.58, NEUTRAL_LIGHT),                    # Spannen und Baender hinter einer Marke derselben Farbe
          "hell": (0.80, NEUTRAL_HELL)}                       # Kaesten, zweite Spanne, unterlegte Balken
STUFEN_WEISS = (0.70, 0.36, 0.0)                              # drei geordnete Stufen, hell nach dunkel


def aufhellen(farbe: str, weiss: float) -> str:
    """Farbe mit Weiss gemischt (Anteil 0 bis 1). Deckend statt durchscheinend: Gitterlinien darunter scheinen nicht durch."""
    assert 0.0 <= weiss <= 1.0, weiss
    return "#" + "".join(f"{round(c + (255 - c) * weiss):02x}" for c in (int(farbe[i:i + 2], 16) for i in (1, 3, 5)))


def feld_farbe(feld, rolle: str = "marke") -> str:
    """Farbe einer Reihe ohne Konfiguration, nach dem Kurznamen ihres Felds (QC, PIC) und ihrer Rolle (ROLLEN)."""
    weiss, neutral = ROLLEN[rolle]
    return aufhellen(FIELD_COLOR[feld], weiss) if feld in FIELD_COLOR else neutral


def feld_stufen(feld) -> list:
    """Drei geordnete Stufen in der Farbe des Felds, hell nach dunkel (etwa drei Staerken des Rauschens)."""
    return [aufhellen(FIELD_COLOR[feld], w) for w in STUFEN_WEISS] if feld in FIELD_COLOR else list(STEP_GREY)


TEXT = "#111111"
TEXT_MUTED = "#555555"
GRID = "#d9d9d9"
REF_LINE = "#7a7a7a"
# Hybride Zone in Fig2 und Fig5: Margin unter 0.05 (Kern) und von 0.05 bis unter 0.10 (Rand). Bis zum 27.12.2026 lagen die Toene mit
# #e8e8e8 und #f1f1f1 so dicht beieinander, dass man sie weder in der Achse noch in der Legende unterschied.
HYBRID_KERN = "#cdcdcd"
HYBRID_RAND = "#ebebeb"

# --------------------------------------------------------------- Klassen
# Namen der vier Konfigurationen, zugleich Schluessel. Ben schreibt sie durchgehend gross (Entscheidung 06.09.).
# Die zweite heisst seit 12.10.2026 "Emergent", die vierte seit 7.12.2026 "Complement" (sie kehrt alle fuenf
# Dimensionen um). Seit der Festlegung vom 17.12.2026 gelten diese Namen ueberall, auch als Schluessel; die
# Spalten der Datendateien heissen weiter m_ec und m_latent (MEMBERSHIP_COL).
# Die Schluessel kommen aus config.SIGNAL_NAMES (eine Stelle fuer die ganze Pipeline).
import config as _config
_WS, _EM, _TR, _CO = (_config.SIGNAL_NAMES[c] for c in ("m_ws", "m_ec", "m_trend", "m_latent"))
CLASS_ORDER = [_WS, _EM, _TR, _CO]
# Anzeige in den Abbildungen. Die vierte heisst im Paper seit dem 29.12.2026 "Settled"; ihr Schluessel in den Ergebnisdateien und im Code bleibt "Complement".
CLASS_EN = {_WS: "Weak Signal", _EM: "Emergent", _TR: "Trend", _CO: "Settled"}
CLASS_COLOR = {_WS: "#bb4717", _EM: "#07519d", _TR: "#d6a20a", _CO: "#808080"}
CLASS_EDGE = {_WS: "#6e2a0d", _EM: "#032f5e", _TR: "#6b5000", _CO: "#4d4d4d"}   # dunkler Rand (Relief fuer Gold)
CLASS_MARKER = {_WS: "o", _EM: "s", _TR: "^", _CO: "D"}
CLASS_LS = {_WS: "-", _EM: "--", _TR: "-.", _CO: ":"}
CLASS_HATCH = {_WS: "", _EM: "//", _TR: "..", _CO: "x"}
MEMBERSHIP_COL = {_WS: "m_ws", _EM: "m_ec", _TR: "m_trend", _CO: "m_latent"}

# --------------------------------------------------------------- Phasen (monochrom)
PHASE_COLOR = {1: "#111111", 2: "#8a8a8a"}
PHASE_MARKER = {1: "o", 2: "s"}
PHASE_LS = {1: "-", 2: "--"}
PHASE_LABEL = {1: "Phase 1 (2000 to 2015)", 2: "Phase 2 (2016 to 2025)"}

# --------------------------------------------------------------- Dimensionen (EN provisorisch)
# Order in all figures, the same as in the tables of the paper: first the four dimensions of the label, then epistemic openness, which
# the label leaves out since rule 2.8 (config.LABEL_RULE). Until V2.7 openness stood before impact potential. The result files keep
# the order of config.DIM_NAMES.
DIM_DE = ["Wahrnehmbarkeit", "Diffusion", "Entwicklungsphase", "Wirkungspotenzial", "Epistemische Offenheit"]
# WICHTIG (04.09., beim Konsistenzaudit geprueft): Alle fuenf Dimensionen sind in der
# WEAK-SIGNAL-RICHTUNG gebaut, ein hoher Score heisst also nicht immer "viel davon":
#   Wahrnehmbarkeit  = relative_proportion_inv + noise_ratio + journal_specificity
#                      -> hoher Wert = GERINGE Wahrnehmbarkeit
#   Entwicklungsphase = temporal_novelty + terminological_instability + review_absence
#                      -> hoher Wert = FRUEHE Phase
#   Diffusion        = vier Konzentrationsmasse; step02_indicators.py sagt es selbst:
#                      "Diffusion (invertiert: hoher Wert = geringe Diffusion)"
# Empirisch bestaetigt: Spearman(m_ws, Dimension) ist fuer alle fuenf positiv
# (P1 +0.60/+0.47/+0.54/+0.05/+0.40, P2 +0.63/+0.42/+0.55/-0.00/+0.36).
# Deshalb tragen die Achsen die Richtung im Namen; die neutralen Rahmenbegriffe stehen
# in DIM_EN_NEUTRAL und gehoeren in den Fliesstext. Endgueltige Wortwahl am 09.10.
DIM_EN = {  # deutsch -> (Achsenname mit Richtung, Kurzcode)
    "Epistemische Offenheit": ("Epistemic openness", "EO"),
    "Wahrnehmbarkeit":        ("Low perceptibility", "PE"),
    "Entwicklungsphase":      ("Early developmental stage", "DS"),   # „stage" statt „phase": „Phase" ist im Paper fuer die zwei Korpusphasen belegt
    "Diffusion":              ("Low diffusion", "DI"),
    "Wirkungspotenzial":      ("Impact potential", "IP"),
}
DIM_EN_NEUTRAL = {  # Rahmenbegriffe ohne Richtung, fuer Fliesstext und Tabellen
    "Epistemische Offenheit": "Epistemic openness",
    "Wahrnehmbarkeit":        "Perceptibility",
    "Entwicklungsphase":      "Developmental stage",
    "Diffusion":              "Diffusion",
    "Wirkungspotenzial":      "Impact potential",
}
DIM_DIRECTION_NOTE = ("All dimensions are scored in the weak-signal direction: a higher value means greater "
                      "epistemic openness, lower perceptibility, an earlier developmental stage, lower diffusion "
                      "and higher impact potential.")
DIM_EN_NAMES = [DIM_EN[d][0] for d in DIM_DE]
DIM_EN_CODES = [DIM_EN[d][1] for d in DIM_DE]

# --------------------------------------------------------------- Farbkarten
# sequentiell: Graustufen, hell nach dunkel (bis 26.12.2026 Blau, das im Farbton beim Blau von Emergent lag)
SEQ_STUFEN = ["#f7f7f7", "#d9d9d9", "#a6a6a6", "#6b6b6b", "#2b2b2b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("rp_greys", SEQ_STUFEN)
# divergierend: Blau, Weiss, Vermillion (Vorzeichen zusaetzlich als Zahl in die Zelle schreiben)
CMAP_DIV = LinearSegmentedColormap.from_list("rp_div", ["#07519d", "#7fa5cf", "#f4f4f4", "#e39a7a", "#bb4717"])


# ------------------------------------------------------------------ Helfer
def figure(width: str = "double", height_mm: float = 70.0, nrows: int = 1, ncols: int = 1,
           polar: bool = False, **kw):
    """Erzeugt eine Abbildung mit exakter Endbreite. Rueckgabe wie plt.subplots."""
    w = WIDTH_MM[width]
    assert height_mm <= MAX_HEIGHT_MM, f"Hoehe {height_mm} mm ueberschreitet {MAX_HEIGHT_MM} mm"
    subplot_kw = kw.pop("subplot_kw", {})
    if polar:
        subplot_kw["polar"] = True
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * MM, height_mm * MM),
                             subplot_kw=subplot_kw, **kw)
    return fig, axes


def panel(ax, letter: str, x: float | None = None, y: float | None = None,
          polar: bool = False, pad_pt: float = 5.0) -> None:
    """Panel-Kennung (A), (B) ... links oberhalb der Achse, fett, 9 pt.

    Der vertikale Abstand ist in PUNKTEN gesetzt, nicht als Anteil der
    Achsenhoehe. Grund (gemessen am 07.09.2026): das fruehere y = 1.02 sind
    zwei Prozent der Achsenhoehe, und bei den flachen Achsen dieses Projekts
    waren das nur 2,1 bis 2,9 pt, also unter einem Millimeter. Die Kennung
    stiess dadurch an die Grafik. Betroffen waren acht Abbildungen: FigA10
    (2,1 pt), FigA11 (2,2), FigA1 und FigA3 (2,3), Fig2 (2,5), FigA4 (2,6),
    Fig5 (2,9) und FigA2 (3,0). Mit pad_pt bleibt der Abstand gleich, egal wie
    hoch die Achse ist.

    y kann weiterhin explizit gesetzt werden; dann gilt die alte, relative
    Logik. Das brauchen die beiden Abbildungen, deren Kennung ueber
    Gruppenbeschriftungen stehen muss (FigA6 mit y = 1.34, FigA7 mit y = 1.12).
    Polare Achsen bleiben ebenfalls bei der relativen Logik, weil dort die
    Achsenoberkante nicht die Oberkante der Zeichnung ist.
    """
    if polar:
        if x is None:
            x = -0.12
        if y is None:
            y = 1.05
        ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FS["panel"],
                fontweight="bold", ha="left", va="bottom", color=TEXT)
        return
    if x is None:
        x = -0.02
    if y is not None:
        ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FS["panel"],
                fontweight="bold", ha="right", va="bottom", color=TEXT)
        return
    ax.annotate(f"({letter})", xy=(x, 1.0), xycoords="axes fraction",
                xytext=(0, pad_pt), textcoords="offset points",
                fontsize=FS["panel"], fontweight="bold", ha="right", va="bottom",
                color=TEXT, annotation_clip=False)

def labels_on_top(ax, pad: float = 1.8) -> None:
    """Stellt Achsenbeschriftungen frei und legt sie ueber Gitter, Rahmen und Daten.

    Noetig bei Polarplots: dort liegen die Beschriftungen auf dem aeusseren Kreis und
    werden sonst von Rahmen und Gitterlinien durchschnitten. Die Freistellflaeche ist
    weiss und damit auf der Zeichenflaeche unsichtbar; nur die Linie darunter verschwindet.
    """
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        if not lab.get_text():
            continue
        lab.set_zorder(20)
        lab.set_bbox(dict(facecolor="white", edgecolor="none", pad=pad))


def radial_ticks(ax, values, labels=None, angle_deg: float = 54.0, fontsize=None, pad: float = 1.2, zorder: float = 1.6) -> None:
    """Radiuswerte als EIGENE Textebene: ueber dem Gitter, unter den Daten.

    set_yticklabels reicht nicht: die Ticklabels gehoeren zum Achsenartist, und der wird
    komplett vor oder nach den Linien gezeichnet. Ein zorder am Text aendert daran nichts.
    Deshalb werden die Werte hier abgeschaltet und als Text mit weisser Freistellflaeche neu gesetzt.

    Bis zum 24.12.2026 lagen die Werte ueber den Daten (zorder 25). Die Freistellflaeche hat dabei Stuecke der Profile
    verdeckt, in FigA8 bei kleinen Profilen eine ganze Ecke mit ihren zwei Kanten. Jetzt stellt die Flaeche den Wert nur
    noch gegen das Gitter frei, Linien und Flaechen der Daten liegen darueber: ein Profil ist immer ganz zu sehen, ein
    Ringwert kann von einer Linie gekreuzt sein. ringwerte_freistellen sucht nach dem Layout eine Stelle, an der das nicht
    geschieht.
    """
    import numpy as _np
    labels = labels if labels is not None else [f"{v:g}" for v in values]
    ax.set_yticks(list(values))
    ax.set_yticklabels([""] * len(values))
    th = _np.deg2rad(angle_deg)
    for v, lab in zip(values, labels):
        if not lab:
            continue
        t = ax.text(th, v, lab, ha="center", va="center", fontsize=fontsize or FS["small"],
                    color=TEXT_MUTED, zorder=zorder, clip_on=False,
                    bbox=dict(facecolor="white", edgecolor="none", pad=pad))
        t._ringwert = True                                    # fuer ringwerte_freistellen


def ringwerte_freistellen(fig, achsen, bisher: float, schritt: float = 2.0, abstand_achse: float = 14.0, rand_pt: float = 1.5) -> float:
    """Setzt die Ringwerte eines oder mehrerer Radare (radial_ticks) an den Winkel, an dem die wenigsten von ihnen von einer
    Linie oder einem Marker der Daten gekreuzt werden. Gibt den Winkel in Grad zurueck.

    Gemessen wird am fertigen Layout in Bildpunkten, deshalb erst nach subplots_adjust aufrufen. Je Winkel zaehlt zuerst, wie
    viele Ringwerte gekreuzt werden (ihr Kasten gegen jede Strecke jeder Datenlinie und gegen die Marker ihrer Ecken), dann,
    wie viele nur beruehrt werden (derselbe Kasten, um rand_pt Punkte vergroessert), dann die Entfernung vom bisherigen Winkel.
    Der bisherige Winkel gewinnt also jeden Gleichstand: die Ringwerte ruecken nur, wenn das etwas verbessert (dichte Radare
    behalten die gewohnte Stelle; die Daten liegen ohnehin ueber den Werten). Winkel, an denen sich Ringwerte untereinander
    ueberdecken, und Winkel naeher als abstand_achse Grad an einer Achse scheiden aus. Alle uebergebenen Radare bekommen
    denselben Winkel, damit die Ringwerte in jedem Panel an derselben Stelle stehen. Linien mit mehr als 50 Punkten gelten
    als Bezugslinien (Nullring), nicht als Daten.
    """
    import numpy as _np
    achsen = [ax for ax in _np.atleast_1d(_np.asarray(achsen, dtype=object)).ravel() if ax.get_visible() and ax.name == "polar"]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    panels = []
    for ax in achsen:
        werte = [t for t in ax.texts if getattr(t, "_ringwert", False)]
        if not werte:
            continue
        groessen = []
        for t in werte:
            bb = t.get_window_extent(r)
            groessen.append((t, float(t.get_position()[1]), bb.width / 2.0, bb.height / 2.0))
        strecken, marker = [], []
        for linie in ax.lines:
            xy = _np.asarray(linie.get_xydata(), dtype=float)
            if not linie.get_visible() or len(xy) > 50 or len(xy) < 2 or not _np.isfinite(xy).all():
                continue
            pkt = ax.transData.transform(xy)
            strecken += [(pkt[i], pkt[i + 1]) for i in range(len(pkt) - 1)]
            if linie.get_marker() not in (None, "None", "", " "):
                marker += [(q, 0.5 * float(linie.get_markersize()) * px) for q in pkt]
        panels.append((ax, groessen, strecken, marker))
    if not panels:
        return float(bisher)
    speichen = [float(_np.rad2deg(w)) % 360.0 for w in achsen[0].get_xticks()]

    def schneidet(p, q, kasten) -> bool:                     # Strecke gegen Rechteck (Liang und Barsky)
        x0, y0, x1, y1 = kasten
        dx, dy = q[0] - p[0], q[1] - p[1]
        t0, t1 = 0.0, 1.0
        for k, d in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
            if abs(k) < 1e-12:
                if d < 0:
                    return False
            else:
                t = d / k
                if k < 0:
                    t0 = max(t0, t)
                else:
                    t1 = min(t1, t)
                if t0 > t1:
                    return False
        return True

    def trifft(kasten, strecken, marker) -> bool:
        if any(schneidet(p, q, kasten) for p, q in strecken):
            return True
        for q, radius in marker:
            dx = max(kasten[0] - q[0], 0.0, q[0] - kasten[2]); dy = max(kasten[1] - q[1], 0.0, q[1] - kasten[3])
            if dx * dx + dy * dy < radius * radius:
                return True
        return False

    def zaehle(w_grad: float):
        """(gekreuzt, beruehrt) ueber alle Panels; None, wenn sich Ringwerte untereinander ueberdecken."""
        th = _np.deg2rad(w_grad)
        gekreuzt = beruehrt = 0
        z = rand_pt * px
        for ax, groessen, strecken, marker in panels:
            mitten = [ax.transData.transform((th, rr)) for _, rr, _, _ in groessen]
            eng = [(c[0] - hb, c[1] - hh, c[0] + hb, c[1] + hh) for c, (_, _, hb, hh) in zip(mitten, groessen)]
            for i in range(len(eng)):                         # Schwelle wie in layout_befunde
                for j in range(i + 1, len(eng)):
                    if min(eng[i][2], eng[j][2]) - max(eng[i][0], eng[j][0]) > 0.6 * px and min(eng[i][3], eng[j][3]) - max(eng[i][1], eng[j][1]) > 0.6 * px:
                        return None
            for x0, y0, x1, y1 in eng:
                if trifft((x0, y0, x1, y1), strecken, marker):
                    gekreuzt += 1
                elif trifft((x0 - z, y0 - z, x1 + z, y1 + z), strecken, marker):
                    beruehrt += 1
        return gekreuzt, beruehrt

    def ferne(w):
        d = abs(w - bisher) % 360.0
        return min(d, 360.0 - d)

    stand = zaehle(bisher)
    beste = ((stand if stand is not None else (10 ** 9, 0)) + (0.0,), float(bisher))
    if stand != (0, 0):
        for w in _np.arange(0.0, 360.0, schritt):
            w = float(w)
            if min(min(abs(w - x), 360.0 - abs(w - x)) for x in speichen) < abstand_achse:
                continue
            z_ = zaehle(w)
            if z_ is not None and z_ + (ferne(w),) < beste[0]:
                beste = (z_ + (ferne(w),), w)
    for _, groessen, _, _ in panels:
        for t, rr, _, _ in groessen:
            t.set_position((float(_np.deg2rad(beste[1])), rr))
    return beste[1]


def je_feld(felder, bau):
    """Griff einer Legende fuer eine Reihe, die in mehreren Feldern vorkommt. bau(feld) liefert den Griff in der Farbe eines Felds.
    Tragen die Felder verschiedene Farben, kommen die Griffe als Tupel zurueck; legende() stellt sie nebeneinander."""
    je = {}
    for f in felder:
        je.setdefault(feld_farbe(f), f)
    griffe = tuple(bau(f) for f in je.values())
    return griffe[0] if len(griffe) == 1 else griffe


# Legende innerhalb einer Achse: weisser Grund ohne Rahmen, damit Gitterlinien nicht durch die Namen laufen
LEGENDE_WEISS = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.15)


def legende(ziel, eintraege, **kw):
    """Legende aus Paaren (Griff, Name) an einer Abbildung oder einer Achse; ein Griff darf ein Tupel aus je_feld sein. Kaestchen
    mit Schraffur zeichnet MusterZeichner."""
    from matplotlib.legend_handler import HandlerTuple
    griffe, namen = zip(*eintraege)
    return ziel.legend(handles=list(griffe), labels=list(namen), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35), _Patch: MusterZeichner()}, **kw)


# --------------------------------------------------------------- Schraffur
# matplotlib legt eine Schraffur als Raster ueber die ganze Seite, mit sechs Linien je 72 pt und Zeichen ("//" also alle 6 pt, "x" alle
# 12 pt). Ein kleines Kaestchen der Legende faellt dann manchmal zwischen zwei Linien und zeigt kein Muster: In FigA11 hatte die mittlere
# Stufe in Gruen keine Linie, in Violett eine (Ben am 27.12.2026). Kaestchen bekommen ihre Linien deshalb gezeichnet, durch ihre Mitte
# und im Abstand der Schraffur. Die Farbe der Linien steht hier ausdruecklich: Ohne Angabe nimmt matplotlib 3.10 die Farbe des Rahmens,
# 3.11 die Vorgabe hatch.color.
MUSTER_DICHTE = 6


def muster_linien(muster: str, breite: float, hoehe: float) -> list:
    """Linien einer Schraffur in einem Kaestchen (Masse in Punkt), als Strecken (x0, y0, x1, y1) von seiner Ecke unten links gemessen."""
    strecken = []
    for zeichen, steigung in (("/", 1.0), ("\\", -1.0)):
        n = muster.count(zeichen) + muster.count("x")
        if not n:
            continue
        abstand = 72.0 / (MUSTER_DICHTE * n)
        k_max = int((breite + hoehe) / (2.0 * abstand))
        for k in range(-k_max, k_max + 1):
            mitte = breite / 2.0 + k * abstand
            xa, xb = max(0.0, mitte - hoehe / 2.0), min(breite, mitte + hoehe / 2.0)
            if xb - xa >= 1.0:                                  # kuerzere Stuecke in den Ecken saehen aus wie Punkte
                strecken.append((xa, hoehe / 2.0 + steigung * (xa - mitte), xb, hoehe / 2.0 + steigung * (xb - mitte)))
    return strecken


class MusterZeichner(_HandlerPatch):
    """Zeichnet ein Kaestchen der Legende; eine Schraffur bekommt es als Linien durch seine Mitte (Zeichen: /, \\, x und der Punkt)."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        from matplotlib.lines import Line2D
        teile = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
        muster = orig_handle.get_hatch() or ""
        if not muster:
            return teile
        assert set(muster) <= set("/\\x."), f"Schraffur {muster!r} in einer Legende: nur /, \\, x und der Punkt sind vorgesehen"
        teile[0].set_hatch(None)
        farbe = getattr(orig_handle, "rp_linien", None) or orig_handle.get_edgecolor()
        for xa, ya, xb, yb in muster_linien(muster, width, height):
            teile.append(Line2D([xa - xdescent, xb - xdescent], [ya - ydescent, yb - ydescent], color=farbe, lw=plt.rcParams["hatch.linewidth"],
                                solid_capstyle="butt", transform=trans))
        if "." in muster:                                       # drei versetzte Punkte im halben Abstand des Musters
            ab = 36.0 / (MUSTER_DICHTE * muster.count("."))
            teile.append(Line2D([width / 2.0 + k * ab - xdescent for k in (-1, 0, 1)], [height * (0.5 + 0.22 * (-1) ** k) - ydescent for k in (-1, 0, 1)],
                                color="none", marker="o", markersize=1.2, markerfacecolor=farbe, markeredgecolor="none", transform=trans))
        rahmen = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)[0]
        rahmen.set_hatch(None)
        rahmen.set_facecolor("none")                            # der Rahmen liegt ueber den Linien, wie bei den Balken
        return teile + [rahmen]


def muster_griff(flaeche_, muster: str = "", rand=TEXT, linien=None, breite: float = 0.4, **kw):
    """Kaestchen einer Legende zu schraffierte_balken: Farbe der Flaeche, Muster, Rahmen in Schriftfarbe. linien: Farbe der Schraffur,
    ohne Angabe Weiss auf dunklen und Schriftfarbe auf hellen Flaechen (ink)."""
    p = _Patch(facecolor=flaeche_, edgecolor=rand, linewidth=breite, hatch=muster or None, **kw)
    p.rp_linien = linien or ink(flaeche_)
    return p


def schraffierte_balken(ax, x, hoehen, breite, farbe, muster: str = ""):
    """Balken mit Rahmen in Schriftfarbe und einer Schraffur, die sich von der Flaeche abhebt. matplotlib zeichnet die Schraffur in der
    Farbe des Rahmens (3.10) oder der Vorgabe (3.11); der Rahmen kommt deshalb als zweiter Balken ohne Fuellung darueber."""
    balken = ax.bar(x, hoehen, width=breite, color=farbe, edgecolor=ink(farbe), linewidth=0.0, hatch=muster or None)
    for b in balken:
        if hasattr(b, "set_hatchcolor"):
            b.set_hatchcolor(ink(farbe))
    ax.bar(x, hoehen, width=breite, color="none", edgecolor=TEXT, linewidth=0.4)
    return balken


def muster_befunde(fig) -> list:
    """Kaestchen einer Legende, deren Schraffur aus dem Raster der Seite kaeme und die deshalb ohne Linie bleiben koennen.
    Jeder Eintrag ist ("muster", Text)."""
    legenden = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    return [("muster", f"Legende: Kaestchen mit der Schraffur {p.get_hatch()!r} aus dem Raster der Seite; mit MusterZeichner zeichnen")
            for leg in legenden for p in leg.findobj(_Patch) if p.get_hatch()]


UEBERSTAND_PT = 1.0              # so weit reicht die Zelle einer Matrix unter ihre Nachbarn rechts und unten


def _zellen(nz: int, ns: int, leer, u_x: float = 0.0, u_y: float = 0.0) -> list:
    """Ecken der Zellen einer Matrix, zeilenweise von oben links. Mit u_x und u_y (Anteile der Zelle) reicht jede Zelle unter die
    naechste rechts und unten; am Rand der Matrix und neben einer leeren Zelle endet sie an ihrer Grenze."""
    ecken = []
    for i in range(nz):
        for j in range(ns):
            rechts = j + 0.5 + (u_x if j + 1 < ns and not leer[i, j + 1] else 0.0)
            unten = i + 0.5 + (u_y if i + 1 < nz and not leer[i + 1, j] else 0.0)
            ecken.append([(j - 0.5, i - 0.5), (rechts, i - 0.5), (rechts, i + 0.5), (j + 0.5, i + 0.5), (j + 0.5, unten), (j - 0.5, unten)])
    return ecken


def flaeche(ax, werte, cmap, vmin: float, vmax: float, aspect="equal"):
    """Farbflaeche einer Matrix als Vektorgrafik: eine Flaeche je Wert. Lage und Achsen wie bei ax.imshow (Mitte der Zellen auf
    ganzen Zahlen, erste Zeile oben, Ebene 0), damit Beschriftungen und Linien an ihren Stellen bleiben. Ein Bild aus imshow steht
    im PDF als Rasterbild in der Aufloesung der Abbildung; am 26.12.2026 lagen solche Bilder bis 0,67 pt neben ihrem Rahmen.
    Zellen ohne Wert (maskiert oder NaN) tragen die Farbe, die die Farbkarte fuer fehlende Werte nennt (sonst bleiben sie leer).
    Vor dem Speichern laesst als_vektor() jede Zelle um UEBERSTAND_PT unter die naechste rechts und unten reichen, die darueber liegt:
    So bleibt keine Fuge, durch die manche Betrachter von PDF das Weiss der Seite zeigen."""
    w = np.ma.masked_invalid(np.ma.asarray(werte, dtype=float))
    nz, ns = w.shape
    leer = np.ma.getmaskarray(w) & (cmap.get_bad()[3] == 0)
    netz = _mcoll.PolyCollection(_zellen(nz, ns, leer), cmap=cmap, norm=_mcolors.Normalize(vmin, vmax), edgecolors="none", linewidths=0, zorder=0)
    netz.set_array(w.ravel())
    netz.rp_matrix = (nz, ns, leer)
    ax.add_collection(netz, autolim=False)
    ax.set_xlim(-0.5, ns - 0.5)
    ax.set_ylim(nz - 0.5, -0.5)
    ax.set_aspect(aspect)
    return netz


def stufen_ueberlappend(ax, netz) -> "_mcoll.PolyCollection":
    """Zeichnet den Verlauf eines Farbbalkens aus Stufen, die sich ueberlappen: Jede reicht von ihrem Anfang bis zum Ende des Balkens,
    die naechste liegt darueber. So gibt es zwischen zwei Stufen keine Fuge. Mit Flaechen nebeneinander und einem Rand von 0,2 pt
    zeigten poppler (bis zu 32) und mupdf (bis zu 86) bei manchen Massstaeben feine helle Linien im Balken (Messung vom 26.12.2026)."""
    netz.update_scalarmappable()
    k = np.asarray(netz.get_coordinates(), dtype=float)       # (Zeilen + 1, Spalten + 1, 2)
    farben = np.asarray(netz.get_facecolor())
    if k.shape[1] == 2:                                       # senkrecht: eine Spalte, viele Stufen
        unten, oben = k[:, 0], k[:, 1]
    else:                                                     # waagrecht: eine Zeile
        assert k.shape[0] == 2, f"kein Farbbalken: {k.shape}"
        unten, oben = k[0], k[1]
    n = len(unten) - 1
    assert len(farben) == n, f"Farbbalken: {n} Stufen, {len(farben)} Farben"
    stufen = _mcoll.PolyCollection([[unten[i], unten[-1], oben[-1], oben[i]] for i in range(n)], facecolors=farben, edgecolors="none",
                                   linewidths=0, zorder=netz.get_zorder())
    netz.remove()
    ax.add_collection(stufen, autolim=False)
    return stufen


def als_vektor(fig) -> None:
    """Haelt Farbbalken und Farbflaechen im PDF als Vektorgrafik. matplotlib rastert den Verlauf eines Farbbalkens ab 50 Stufen in
    der Aufloesung der Abbildung; als Bild mit 100 dpi lag er bis 0,67 pt neben seinem Rahmen (Befund vom 26.12.2026). save() ruft
    dies vor dem Speichern auf, wenn die Groesse der Zellen feststeht."""
    for ax in fig.axes:
        for c in list(ax.collections):
            if isinstance(c, _mcoll.QuadMesh):                # Farbbalken; Matrizen zeichnet flaeche() ohne QuadMesh
                stufen_ueberlappend(ax, c)
            elif hasattr(c, "rp_matrix"):
                ax.apply_aspect()
                (x0, y0), (x1, y1) = ax.transData.transform([(0.0, 0.0), (1.0, 1.0)])
                pt = 72.0 / fig.dpi
                c.set_verts(_zellen(*c.rp_matrix, min(0.5, UEBERSTAND_PT / (abs(x1 - x0) * pt)), min(0.5, UEBERSTAND_PT / (abs(y1 - y0) * pt))))


def raster_befunde(fig) -> list:
    """Teile der Abbildung, die im PDF als Rasterbild stuenden: Bilder aus imshow und alles, was gerastert gezeichnet wird.
    Jeder Eintrag ist ("raster", Text). Im PDF der Abbildungen soll kein Rasterbild stehen."""
    befunde = []
    for i, ax in enumerate(fig.axes):
        for b in ax.images:
            befunde.append(("raster", f"Feld {i + 1}: Bild mit {b.get_array().shape[1]} mal {b.get_array().shape[0]} Zellen (imshow); als Vektor mit flaeche() zeichnen"))
        for k in ax.get_children():
            if k not in ax.images and getattr(k, "get_rasterized", lambda: False)():
                befunde.append(("raster", f"Feld {i + 1}: {type(k).__name__} wird gerastert gezeichnet"))
    return befunde


def rasterbilder_im_pdf(pfad) -> int:
    """Zahl der Bildobjekte in einem PDF von matplotlib (/Subtype /Image). Ein Rasterbild mit durchsichtigen Stellen zaehlt
    doppelt (Bild und Maske); null heisst: reine Vektorgrafik."""
    return Path(pfad).read_bytes().count(b"/Subtype /Image")


def ink(color) -> str:
    """Schwarz oder Weiss, je nach Helligkeit der Flaeche (statt nach dem Betrag des Werts)."""
    import matplotlib.colors as _mc
    r, g, b = _mc.to_rgb(color)[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.45 else TEXT


def grid(ax, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def class_handles(classes=None, kind: str = "line", counts: dict | None = None):
    """Legendeneintraege mit Farbe UND Marker/Linientyp (Zweitkodierung)."""
    from matplotlib.lines import Line2D
    classes = classes or CLASS_ORDER
    hs = []
    for c in classes:
        lab = CLASS_EN[c] + (f" ($n$ = {counts[c]})" if counts and c in counts else "")
        if kind == "line":
            hs.append(Line2D([0], [0], color=CLASS_COLOR[c], ls=CLASS_LS[c], marker=CLASS_MARKER[c],
                             markerfacecolor=CLASS_COLOR[c], markeredgecolor=CLASS_EDGE[c],
                             markeredgewidth=0.5, lw=1.2, markersize=4, label=lab))
        elif kind == "marker":
            hs.append(Line2D([0], [0], color="none", marker=CLASS_MARKER[c], markerfacecolor=CLASS_COLOR[c],
                             markeredgecolor=CLASS_EDGE[c], markeredgewidth=0.5, markersize=4.5, label=lab))
        else:
            hs.append(muster_griff(CLASS_COLOR[c], CLASS_HATCH[c], rand=CLASS_EDGE[c], linien="white", breite=0.5, label=lab))   # Linien weiss wie in den Flaechen
    return hs


_MANIFEST: list = []
# Pruefung des Layouts beim Speichern: "aus" (wie bisher), "melden" (Befunde in der Ausgabe und im Manifest) oder
# "streng" (ein Befund bricht die Abbildung ab). Der Aufrufer setzt den Wert (paper_figures_rp.py: --layout).
LAYOUT = "aus"
# Abbildungen, deren Texte Begriffe von Topics enthalten: die Meldung nennt dort nur die Zahl der Befunde.
LAYOUT_OHNE_TEXTE = ("FigA8",)
LAYOUT_BEFUNDE: dict = {}


def save(fig, name: str, width: str, out_dir: Path | str = "figures_rp", tiff_dpi: int = 600,
         png_dpi: int = 300, greyscale_check: bool = True, note: str = "") -> dict:
    """Speichert PDF (Vektor, exakte Breite), TIFF (RGB, LZW), PNG (Sichtprobe) und eine Graustufenprobe.

    Kein bbox_inches='tight': die physische Breite bleibt die Zielbreite. Layout vorher
    mit constrained_layout oder subplots_adjust setzen.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    als_vektor(fig)                                              # Farbbalken und Farbflaechen bleiben Vektorgrafik
    befunde = abstand = ueber = None
    if LAYOUT in ("melden", "streng"):
        mess = _textkaesten(fig)                                 # einmal messen: Befunde, Abstand vom Rand und Ueberdeckung aus denselben Kaesten
        befunde = layout_befunde(fig, kaesten=mess) + raster_befunde(fig) + muster_befunde(fig)
        abstand = rand_abstand(fig, kaesten=mess)[0]
        ueber = text_ueberdeckung(fig, kaesten=mess)[0]
        LAYOUT_BEFUNDE[name] = befunde
        if befunde:
            arten = [b[0] for b in befunde]
            print(f"  LAYOUT {name}: {len(befunde)} Befunde ({arten.count('rand')} Rand, {arten.count('ueberdeckung')} Ueberdeckung, "
                  f"{arten.count('daten')} Daten" + (f", {arten.count('raster')} Raster" if "raster" in arten else "")
                  + (f", {arten.count('muster')} Muster" if "muster" in arten else "") + ")")
            ohne = name.startswith(LAYOUT_OHNE_TEXTE)           # dort nur die Befunde zu Daten, Raster und Muster: sie nennen keine Texte der Abbildung
            for art, text in [b for b in befunde if b[0] in ("daten", "raster", "muster") or not ohne][:12]:
                print(f"    LAYOUT-Text {name}: {text}")
            if LAYOUT == "streng":
                plt.close(fig)
                raise AssertionError(f"{name}: {len(befunde)} Befunde im Layout")
    w_in, h_in = fig.get_size_inches()
    meta = {"Title": name, "Author": "", "Creator": "matplotlib", "Subject": ""}   # keine Autorenhinweise (Doppelblind)
    # dpi wirkt im PDF nur auf gerasterte Teile. Es soll keine geben (als_vektor, flaeche); entstuende doch einer, laege er mit 600 dpi
    # hoechstens 0,06 pt neben seinem Rahmen.
    fig.savefig(out / f"{name}.pdf", format="pdf", metadata=meta, dpi=tiff_dpi)
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=tiff_dpi)                 # Raster in Zielaufloesung
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    bg = Image.new("RGB", im.size, "white")
    bg.paste(im, mask=im.split()[3])                             # RGB ohne Alphakanal (Elsevier: RGB)
    bg.save(out / f"{name}.tif", format="TIFF", compression="tiff_lzw", dpi=(tiff_dpi, tiff_dpi))
    fig.savefig(out / f"{name}.png", format="png", dpi=png_dpi)
    if greyscale_check:
        Image.open(out / f"{name}.png").convert("L").save(out / f"{name}_greyscale.png")
    plt.close(fig)
    rec = {"file": name, "width_class": width, "width_mm": round(w_in * 25.4, 1),
           "height_mm": round(h_in * 25.4, 1), "tiff_dpi": tiff_dpi, "font": active_font(), "note": note}
    if befunde is not None:
        rec["layout"] = len(befunde)                             # Zahl der Befunde; die Spalte fehlt, wenn nicht geprueft wurde
        rec["rand_pt"] = "" if abstand is None else round(abstand, 2)   # kleinster Abstand eines Texts vom Rand in Punkt
        rec["ueber_pt"] = "" if ueber is None else round(ueber, 2)     # groesste Ueberdeckung zweier Texte in Punkt (Befund ueber 0.6)
    _MANIFEST.append(rec)
    print(f"  {name}: {rec['width_mm']} x {rec['height_mm']} mm, {width}")
    return rec


def daten_befunde(fig) -> list:
    """Daten, die ausserhalb ihrer Achse liegen und deshalb abgeschnitten oder gar nicht gezeichnet werden, als Liste von
    Paaren ("daten", Text). Geprueft werden zwei Faelle, in denen das nie gewollt ist: eine Linie in einem Radar, deren Wert
    ueber die Radialachse hinausgeht (das Profil laeuft dann aus dem Kreis), und Punkte einer Punktwolke ausserhalb der
    Achsengrenzen. Der Text nennt nur Zahlen."""
    import numpy as _np
    befunde = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        if ax.name == "polar":
            lo, hi = sorted(ax.get_ylim())
            tol = 1e-9 * max(1.0, hi - lo)
            for linie in ax.lines:
                if not linie.get_visible() or not linie.get_transform().contains_branch(ax.transData):
                    continue
                y = _np.asarray(linie.get_ydata(), dtype=float)
                y = y[_np.isfinite(y)]
                if y.size and (y.max() > hi + tol or y.min() < lo - tol):
                    befunde.append(("daten", f"Linie ragt ueber die Radarachse hinaus: Werte von {y.min():.3g} bis {y.max():.3g}, "
                                             f"Achse von {lo:.3g} bis {hi:.3g}"))
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        tx, ty = 1e-9 * max(1.0, x1 - x0), 1e-9 * max(1.0, y1 - y0)
        for wolke in ax.collections:
            if not isinstance(wolke, _mcoll.PathCollection) or not wolke.get_visible():
                continue
            if not wolke.get_offset_transform().contains_branch(ax.transData):
                continue
            xy = _np.ma.filled(_np.ma.asarray(wolke.get_offsets(), dtype=float), _np.nan)
            if xy.ndim != 2 or not len(xy):
                continue
            xy = xy[_np.isfinite(xy).all(axis=1)]
            aussen = int(((xy[:, 0] < x0 - tx) | (xy[:, 0] > x1 + tx) | (xy[:, 1] < y0 - ty) | (xy[:, 1] > y1 + ty)).sum()) if ax.name != "polar" \
                else int(((xy[:, 1] < y0 - ty) | (xy[:, 1] > y1 + ty)).sum())
            if aussen:
                befunde.append(("daten", f"{aussen} von {len(xy)} Punkten liegen ausserhalb der Achse"))
    return befunde


def _textkaesten(fig) -> tuple:
    """Die sichtbaren Texte der Abbildung mit ihrem Kasten, wie gezeichnet: (Bildpunkte je Punkt, Kasten der Abbildung,
    Liste von Paaren (Text, Kasten)). Beschriftungen von Teilstrichen ausserhalb der Achse zeichnet matplotlib nicht; sie
    zaehlen nicht mit."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    verborgen = set()
    for ax in fig.axes:
        for achse in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(achse.get_view_interval())
            tol = 1e-9 * max(1.0, abs(hi - lo))
            for tick in list(achse.get_major_ticks()) + list(achse.get_minor_ticks()):
                if not (lo - tol <= tick.get_loc() <= hi + tol):
                    verborgen.update((id(tick.label1), id(tick.label2)))
    kaesten = []
    for t in fig.findobj(_mtext.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in verborgen:
            continue
        bb = t.get_window_extent(r)
        if bb.width <= 0 or bb.height <= 0:
            continue
        kaesten.append((t.get_text(), bb))
    return fig.dpi / 72.0, fig.bbox, kaesten


def _abstand_vom_rand(bb, fb, px: float) -> float:
    """Abstand eines Kastens vom naechsten Rand der Abbildung in Punkt; negativ, wenn er darueber hinausragt."""
    return min(bb.x0 - fb.x0, fb.x1 - bb.x1, bb.y0 - fb.y0, fb.y1 - bb.y1) / px


def rand_abstand(fig, kaesten=None) -> tuple:
    """Kleinster Abstand eines Texts vom Rand der Abbildung in Punkt (negativ: der Text ragt darueber hinaus) und dieser
    Text; (None, "") fuer eine Abbildung ohne Text. Die Zahl steht als Spalte rand_pt im Manifest: Sie zeigt, wie viel Raum
    eine andere Schrift hat, bevor ein Text den Rand erreicht. kaesten: die Messung von _textkaesten, wenn sie schon vorliegt."""
    px, fb, kaesten = kaesten if kaesten is not None else _textkaesten(fig)
    if not kaesten:
        return None, ""
    return min((_abstand_vom_rand(bb, fb, px), text) for text, bb in kaesten)


UEBERDECKUNG_PT = 0.6           # ab dieser Ueberdeckung zweier Textkaesten (in Punkt) meldet layout_befunde einen Befund


def _ueberdeckung(a, b, px: float) -> float:
    """Ueberdeckung zweier Kaesten in Punkt: die kleinere Seite ihres Schnitts. Negativ, wenn sie sich nicht schneiden; der
    Betrag ist dann ihr Abstand in der Richtung, in der sie am weitesten getrennt sind."""
    return min(min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)) / px


def text_ueberdeckung(fig, kaesten=None) -> tuple:
    """Groesste Ueberdeckung zweier Texte der Abbildung in Punkt und diese zwei Texte; (None, "", "") mit weniger als zwei
    Texten. Es ist das Mass, das layout_befunde gegen UEBERDECKUNG_PT prueft (darueber ein Befund); negativ, wenn sich keine
    zwei Texte ueberdecken. Die Zahl steht als Spalte ueber_pt im Manifest: Sie zeigt, wie viel Raum eine andere Schrift oder
    eine andere Fassung von matplotlib hat, bevor zwei Texte als ueberdeckt gelten. kaesten: wie bei rand_abstand."""
    px, _, kaesten = kaesten if kaesten is not None else _textkaesten(fig)
    groesste = (None, "", "")
    for i in range(len(kaesten)):
        for j in range(i + 1, len(kaesten)):
            u = _ueberdeckung(kaesten[i][1], kaesten[j][1], px)
            if groesste[0] is None or u > groesste[0]:
                groesste = (u, kaesten[i][0], kaesten[j][0])
    return groesste


def layout_befunde(fig, rand_pt: float = 0.3, reserve_pt: float | None = None, kaesten=None) -> list:
    """Befunde im Layout als Liste von Paaren (Art, Text): Art "rand", wenn ein Text ueber den Rand der Abbildung ragt
    oder ihm mit einer Ersatzschrift zu nahe kommt, Art "ueberdeckung", wenn zwei Texte einander ueberdecken, Art "daten",
    wenn Daten ausserhalb ihrer Achse liegen (daten_befunde). Leer, wenn nichts auffaellt.

    Die Abbildungen haben eine feste Endbreite und werden ohne bbox_inches='tight' gespeichert; ein zu knapper Rand
    schneidet deshalb Beschriftungen ab, ohne dass ein Fehler entsteht.

    rand_pt: so weit darf der Kasten eines Texts ueber den Rand ragen (Rundung beim Zeichnen). reserve_pt: so weit muss er
    vom Rand entfernt bleiben; ohne Angabe 0 mit der Zielschrift und RESERVE_ERSATZ_PT mit einer Ersatzschrift
    (rand_reserve). kaesten: die Messung von _textkaesten, wenn sie schon vorliegt (save misst nur einmal)."""
    reserve = rand_reserve() if reserve_pt is None else float(reserve_pt)
    px, fb, kaesten = kaesten if kaesten is not None else _textkaesten(fig)
    befunde = []
    for text, bb in kaesten:
        d = _abstand_vom_rand(bb, fb, px)
        if d < -rand_pt:
            befunde.append(("rand", f"Text ragt ueber den Rand: {text!r}"))
        elif reserve > 0 and d < reserve:
            befunde.append(("rand", f"Text liegt {d:.2f} pt vom Rand, mit {active_font()} statt {ZIELSCHRIFT} sind mindestens "
                                    f"{reserve:g} pt verlangt: {text!r}"))
    for i in range(len(kaesten)):
        for j in range(i + 1, len(kaesten)):
            a, b = kaesten[i][1], kaesten[j][1]
            breite = min(a.x1, b.x1) - max(a.x0, b.x0)
            hoehe = min(a.y1, b.y1) - max(a.y0, b.y0)
            if breite > UEBERDECKUNG_PT * px and hoehe > UEBERDECKUNG_PT * px:
                befunde.append(("ueberdeckung", f"Texte ueberdecken einander: {kaesten[i][0]!r} und {kaesten[j][0]!r}"))
    return befunde + daten_befunde(fig)


def ueberdecken(fig, a, b, rand_pt: float = 0.6) -> bool:
    """Ueberdecken zwei bestimmte Texte einander? Dieselbe Schwelle wie in layout_befunde."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    x, y = a.get_window_extent(r), b.get_window_extent(r)
    return bool(min(x.x1, y.x1) - max(x.x0, y.x0) > rand_pt * px and min(x.y1, y.y1) - max(x.y0, y.y0) > rand_pt * px)


def pruefe_layout(fig, name: str, rand_pt: float = 0.3, reserve_pt: float = 0.0) -> None:
    """Bricht ab, wenn ein Text ueber den Rand der Abbildung ragt oder zwei Texte einander ueberdecken. Die Reserve fuer
    Ersatzschriften gilt hier nicht (reserve_pt 0): Ein Text nahe am Rand ist ein Befund im Manifest (save), kein Grund,
    die Abbildung nicht zu zeichnen."""
    befunde = layout_befunde(fig, rand_pt, reserve_pt)
    assert not befunde, f"{name}: " + "; ".join(text for _, text in befunde)


def write_manifest(out_dir: Path | str = "figures_rp") -> None:
    import csv
    out = Path(out_dir)
    if not _MANIFEST:
        return
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        spalten = list(_MANIFEST[0].keys()) + sorted({k for r in _MANIFEST for k in r} - set(_MANIFEST[0].keys()))
        w = csv.DictWriter(f, fieldnames=spalten, restval="")
        w.writeheader()
        w.writerows(_MANIFEST)
    (out / "palette.json").write_text(json.dumps({
        "classes": {CLASS_EN[c]: CLASS_COLOR[c] for c in CLASS_ORDER},
        "markers": {CLASS_EN[c]: CLASS_MARKER[c] for c in CLASS_ORDER},
        "linestyles": {CLASS_EN[c]: CLASS_LS[c] for c in CLASS_ORDER},
        "phases": {str(k): v for k, v in PHASE_COLOR.items()},
        "sequential": SEQ_STUFEN,
        "fields": FIELD_COLOR,
        "neutral": {"fill": NEUTRAL_FILL, "mark": NEUTRAL_MARK, "light": NEUTRAL_LIGHT, "pale": NEUTRAL_HELL},
        "diverging": ["#07519d", "#7fa5cf", "#f4f4f4", "#e39a7a", "#bb4717"],
        "font": active_font(), "font_sizes_pt": FS, "widths_mm": WIDTH_MM}, indent=2))
