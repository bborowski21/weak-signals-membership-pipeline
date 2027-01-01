#!/usr/bin/env python3
"""Test zum Layout der Abbildungen je Paar (paper_figures_rp.py, rp_style.py). Synthetisch, liest keine Daten des Projekts.

  L1  layout_befunde und ueberdecken: ein Text ueber dem Rand und zwei Texte uebereinander fallen auf, eine saubere Abbildung nicht.
  L2  save mit der Pruefung: "melden" traegt die Zahl der Befunde ins Manifest ein und nennt sie in der Ausgabe, bei Abbildungen mit
      Begriffen von Topics (FigA8) ohne deren Texte; "streng" bricht ab; "aus" laesst das Manifest wie bisher.
  L3  FigA6: in einem Fenster mit wenigen Topics ueberdecken sich die Koepfe der Gruppen nicht mehr (das schmale Panel waechst);
      bei zwei grossen Fenstern bleiben die Panelbreiten bei der Zahl der Topics.
  L4  FigA7: die Beschriftungen der zwei Schwellen ueberdecken sich nicht, auch wenn die Linien dicht beieinander stehen.
  L5  Fig2 mit zwei Fenstern: der Hinweis auf die hybride Zone wird genau dort gekuerzt, wo er den Kasten mit den Zahlen beruehrt.
  L6  Fig4: in jeder Zeile traegt das Topic mit dem kleinsten Wert eine Beschriftung, wenn es unter der Basislinie liegt; sonst keine.
  L7  FigS1: der Satz zu Einbettungen und reduziertem Raum folgt dem Indikatorsatz (Pruefbericht Nr. 47); die zwei kleinen Pfeile im
      untersten Kasten liegen zwischen den Zeilen, auf keiner Schrift.
  L8  FigA5: 128 mm hoch, Name des Fensters steht in der Abbildung, unter der Matrix bleibt kein leeres Fuenftel.
  L9  FigP1: Zahlen an benachbarten duennen Baendern ueberdecken sich nicht; die Namen leerer Knoten ruecken auseinander.
  L10 FigA2: Teilstriche reichen bis zum groessten Anteil.
  L11 Alle hier gezeichneten Abbildungen sind nach den Korrekturen ohne Befund im Layout.
  L12 Ringwerte der Radare: sie liegen unter den Daten (kein Profil ist verdeckt); ringwerte_freistellen setzt sie an den
      Winkel mit den wenigsten gekreuzten, dann den wenigsten beruehrten Ringwerten, bei Gleichstand bleibt der bisherige;
      alle Panels einer Abbildung bekommen denselben Winkel; in Fig1 wird kein Ringwert gekreuzt. Fig3 beschriftet nur die ganzen Werte.
  L13 Daten ausserhalb der Achse: eine Radarlinie ueber der Radialachse und Punkte ausserhalb der Grenzen fallen als Befund der
      Art daten auf. Die Achsen von FigA9, Fig5 und FigA11 wachsen mit den Werten (Pruefbericht Nr. 31) und behalten sonst
      die bisherigen Grenzen.
  L14 FigA8: Name des Fensters in der Abbildung, Legende ohne das Wort phase, wenn ein Kurzname des Felds gesetzt ist.
  L15 Aufruf (main): eine fruehere Fassung einer Abbildung verschwindet, auch wenn die neue scheitert; eine fehlende Eingabe
      laesst die Abbildung scheitern und den Aufruf mit 1 enden; das Manifest nennt je Abbildung Fenster und Lauf, ohne
      Kurznamen des Felds bleibt es bei den bisherigen Spalten (Pruefbericht Nr. 32).
  L16 FigA3 nennt die Zahl der Parallelanalyse und die der Referenzloesung, sobald sie sich unterscheiden (Pruefbericht Nr. 24);
      Fig4: liegt ein positiver Wert unter 0,2, waechst die Achse nach links, ein Wert von 0 aendert sie nicht.
  L17 Fig4: Der kleinste Wert unter der Basislinie steht links von seinem Punkt; liegt der Punkt dicht am linken Rand der Achse,
      steht der Wert rechts davon. Die Basislinie endet ueber dem Hinweis am unteren Rand.
  L18 Reserve am Rand: Mit einer Ersatzschrift zaehlt ein Text als Befund, der naeher als RESERVE_ERSATZ_PT am Rand liegt; mit
      der Zielschrift (Arial) erst einer, der darueber hinausragt. rand_abstand nennt den kleinsten Abstand, das Manifest
      fuehrt ihn als Spalte rand_pt.
  L19 FigP2: Die Beschriftung der Farbskala nennt beide Fenster mit ihren Jahren und haelt Abstand vom rechten Rand; Fig5
      fuer zwei Fenster haelt oben und unten Abstand (Lauf A2-20261225: FigP2 ragte mit Arial ueber den Rand); Fig6 fuer
      drei Fenster haelt unten Abstand (je nach Fassung von matplotlib lagen die Namen 1,0 bis 2,2 pt vom Rand).
      Die Schwellen in Punkt gelten nur mit einer Ersatzschrift; mit Arial zaehlt, dass es keinen Befund gibt.
      Fig5 fuer zwei Fenster: Der Hinweis auf die Hybridzone und der Block mit den Zahlen des Fensters halten Abstand.
  L20 text_ueberdeckung nennt die groesste Ueberdeckung zweier Texte in Punkt (negativ: der Abstand); ein Befund entsteht erst
      ueber UEBERDECKUNG_PT. Das Manifest fuehrt den Wert als Spalte ueber_pt.
  L21 FigP2, Farbskala: Die Teilstriche liegen innerhalb der Skala, der Balken ist auf ganzer Laenge gefaerbt, auch wenn die
      Grenze unter 0,30 liegt (Lauf A3-20261225: beim fruehesten Paar war er nur zwischen -0,10 und +0,10 gefaerbt). Zellen mit
      weniger als drei Paaren ueber der Grenze zeigt eine Spitze am Balken an.
  L22 Aufruf (main): Eine neu gezeichnete Abbildung ueberschreibt ihre vier Dateien und legt sie nicht neu an; was sonst unter ihrem
      Praefix liegt (eine fruehere Abbildung, eine Kopie mit Leerzeichen und Zahl im Namen), ist danach weg.
  L23 Vektor statt Raster: flaeche() legt die Zellen einer Matrix wie imshow (Grenzen, Farben, Ebene), als Flaechen statt als Bild;
      ein Bild aus imshow faellt als Befund der Art raster auf; nach save() steht im PDF kein Rasterbild, auch der Farbbalken
      nicht (Befund vom 26.12.2026: Farbbalken und Flaechen lagen als Bild mit 100 dpi bis 0,67 pt neben ihrem Rahmen). Zwischen
      Zellen und zwischen den Stufen des Balkens bleibt keine Fuge: Jede reicht unter ihre Nachbarn, neben einer leeren Zelle
      endet sie an der Grenze (Befund vom 26.12.2026: manche Betrachter zeigten feine helle Linien).
  L24 Farben: Alle 15 Paare der vier Konfigurationen und der zwei Felder bleiben unterscheidbar (Abstand in OKLab bei Normalsicht,
      Protanopie und Deuteranopie, hier unabhaengig nachgerechnet); Reihen ohne Feld und die sequentielle Farbkarte sind grau; im
      Code der Abbildungen steht kein neutrales Blau mehr; Rollen und Stufen eines Felds ordnen sich auch in Graustufen; eine
      Legende zeigt eine Reihe aus zwei Feldern in beiden Farben mit einem Namen. Die zwei Grautoene der hybriden Zone sind
      deutlich verschieden, voneinander und vom Weiss.
  L26 Schraffur in Legenden: Jedes Kaestchen von FigA11 zeigt sein Muster, in beiden Farben gleich dicht, mit denselben Farben der
      Linien wie die Balken (Weiss auf dunklen, Schriftfarbe auf hellen Flaechen, unabhaengig von der Fassung von matplotlib). Ein
      Kaestchen mit der Schraffur aus dem Raster der Seite bleibt an manchen Stellen ohne Linie; save() meldet es als Befund.
  L27 Reihenfolge der Dimensionen: Fig1, Fig3, FigA5, FigA6, FigA8a und FigA9 zeigen PE, DI, DS, EO, IP wie die Tabellen des Papers,
      und jeder Wert steht bei seinem Namen (Beschriftung aus der Abbildung gelesen, Wert aus den Dateien nachgerechnet).
  L25 Worte: In keiner hier gezeichneten Abbildung steht ein Ausdruck, den das Paper nicht verwendet; Fig5 nennt die Zahl der
      Topics, die unter Rauschen wechseln, in einem Satz, der auch fuer eines und fuer keines stimmt.

Aufruf (im Pipelineordner, braucht numpy, pandas, matplotlib, Pillow):  python3 -I -B test_paper_figures_rp_layout.py
"""
import contextlib
import csv
import io
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []
# dieselbe Suche wie in test_paper_figures_felder.py (F15)
FREMD = re.compile(r"UMAP|(?<![a-z])re-emerg|Weak Signals|flip|corpus|T0 |Baseline margin|\b(?:main|control) run\b|\bComplement\b|\$\\Delta(?! m)|\d %", re.I)
alle_texte = {}
KLASSEN = ["m_ws", "m_ec", "m_trend", "m_latent"]          # Reihenfolge wie in den Abbildungen: Weak Signal, Emergent, Trend, Complement


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def erfundenes_fenster(ordner: Path, besetzung, nr: int, rng, rho_klein=None, anteil_gross=None, knapp=0.5, kipp_max=0.6, rate_max=0.36,
                       dim_plus=0.0, faktoren=None) -> dict:
    """Ergebnisdateien eines Fensters, soweit Fig2, Fig4, FigA2, FigA5, FigA6 und FigA7 sie lesen. besetzung: Topics je Konfiguration
    in der Reihenfolge Weak Signal, Emergent, Trend, Complement. rho_klein: Wert des Weak Signals mit der kleinsten Referenzkohaerenz."""
    import config
    ordner.mkdir(parents=True, exist_ok=True)
    n = int(sum(besetzung))
    klasse = np.repeat(np.arange(4), besetzung)
    m = rng.uniform(0.05, 0.35, size=(n, 4))
    margin = np.where(rng.uniform(size=n) < knapp, rng.uniform(0.005, 0.09, size=n), rng.uniform(0.11, 0.45, size=n))
    for i in range(n):
        m[i, klasse[i]] = m[i].max() + margin[i]
    mem = pd.DataFrame(m[:, [0, 2, 1, 3]], columns=["m_ws", "m_trend", "m_ec", "m_latent"])   # Spalten wie in signal_memberships.csv
    oben = np.sort(mem.values, axis=1)
    mem.insert(0, "topic", range(n))
    mem["margin"] = oben[:, -1] - oben[:, -2]
    mem.to_csv(ordner / "signal_memberships.csv", index=False)
    dim = pd.DataFrame(rng.normal(0, 0.5, size=(n, len(config.DIM_NAMES))), columns=config.DIM_NAMES)
    dim[config.DIM_NAMES[3]] += dim_plus                     # eine Dimension nach oben verschoben: 90. Perzentil ueber 1.0
    dim.insert(0, "topic", range(n))
    dim.to_csv(ordner / "dimension_scores.csv", index=False)
    alle = [i for inds in config.INDICATOR_DIMENSIONS.values() for i in inds] + config.INDICATORS_WITHOUT_DIMENSION
    ind = pd.DataFrame(rng.normal(size=(n, len(alle))), columns=alle)
    ind.insert(0, "topic", range(n))
    ind.to_csv(ordner / config.INDICATOR_FILE, index=False)
    rho = np.exp(rng.normal(2.5, 0.8, size=n)).clip(1.3, 90)
    if rho_klein is not None:
        rho[0] = rho_klein                                   # Topic 0 ist ein Weak Signal
    pd.DataFrame({"topic": range(n), "ratio_vs_global": rho}).to_csv(ordner / f"reference_overlap_p{nr}.csv", index=False)
    anteil = np.exp(rng.uniform(np.log(0.004), np.log(0.04), size=n))
    if anteil_gross is not None:
        anteil[-1] = anteil_gross
    pd.DataFrame({"topic": range(n), "avg_proportion": anteil, "growth_rate": rng.normal(0.03, 0.15, size=n)}).to_csv(ordner / "tem_metrics.csv", index=False)
    # Stoertabellen, soweit Fig5 und FigA11 sie lesen
    kipp = np.clip(kipp_max * np.exp(-mem["margin"].values / 0.05) * rng.uniform(0.6, 1.0, size=n), 0, 1)
    kipp[int(np.argmin(mem["margin"].values))] = kipp_max
    pd.DataFrame({"topic": range(n), "baseline_margin": mem["margin"].values, "flip_prob_s0.1": kipp}).to_csv(ordner / "perturbation_topics.csv", index=False)
    zeilen = []
    for s_, f in ((0.05, 0.5), (0.10, 0.8), (0.20, 1.0)):
        zeilen.append({"noise_sd_share": s_, "flip_rate_<0.05": rate_max * f, "flip_rate_0.05-0.10": 0.3 * rate_max * f, "flip_rate_>=0.10": 0.02 * f,
                       "n_<0.05": int((mem["margin"] < 0.05).sum()), "n_0.05-0.10": int(((mem["margin"] >= 0.05) & (mem["margin"] < 0.10)).sum()),
                       "n_>=0.10": int((mem["margin"] >= 0.10).sum())})
    pd.DataFrame(zeilen).to_csv(ordner / "perturbation_summary.csv", index=False)
    pd.DataFrame({"topic": range(n), "c_v": rng.uniform(0.3, 0.8, size=n), "c_npmi": rng.uniform(-0.1, 0.3, size=n)}).to_csv(ordner / "topic_quality_per_topic.csv", index=False)
    if faktoren:                                             # Dateien der Faktorenanalyse, soweit Fig6, FigA3 und FigA4 sie lesen
        k = int(faktoren)
        import json as _json
        ev = np.sort(rng.uniform(0.2, 4.0, size=len(alle)))[::-1]
        (ordner / "efa_summary.json").write_text(_json.dumps({"n_reference": k, "n_parallel": k, "loadings_reported": True, "kmo": 0.71, "reason": None,
                                                             "eigenvalues": [float(v) for v in ev], "pa_thresholds_mean": [float(v) for v in np.linspace(1.8, 0.4, len(alle))]}), encoding="utf-8")
        pd.DataFrame(np.round(rng.uniform(-0.95, 0.95, size=(len(alle), k)), 4), index=alle, columns=[f"F{j + 1}" for j in range(k)]).to_csv(ordner / f"efa_pattern_{k}f.csv")
        phi = np.eye(k)
        for a_ in range(k):
            for b_ in range(a_):
                phi[a_, b_] = phi[b_, a_] = float(rng.uniform(-0.3, 0.3))
        pd.DataFrame(phi, index=[f"F{j + 1}" for j in range(k)], columns=[f"F{j + 1}" for j in range(k)]).to_csv(ordner / f"efa_phi_{k}f.csv")
    return {"mem": mem, "n": n, "dim": dim}


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext
    import config
    import paper_figures_rp as pr
    import rp_style as rp

    rng = np.random.default_rng(11)
    gefangen, echt = {}, rp.save
    # Die Schwellen fuer den Abstand vom Rand (L19) gelten nur mit einer Ersatzschrift. Mit Arial und einer anderen Fassung von
    # matplotlib liegen die Werte anders; dort zaehlt allein, dass die Pruefung des Layouts keinen Befund meldet.
    ersatzschrift = rp.active_font() != rp.ZIELSCHRIFT

    def schwelle(pt):
        return f" (mindestens {pt})" if ersatzschrift else f" (mit {rp.ZIELSCHRIFT} ohne Schwelle)"

    def flaechen_unten_px(fig, r):
        """Unterkante der Farbflaechen einer Abbildung in Bildpunkten: Bilder aus imshow und Flaechen aus rp.flaeche (Ebene 0)."""
        import matplotlib.collections as mcoll_
        kanten = [im.get_window_extent(r).y0 for ax in fig.axes for im in ax.images]
        for ax in fig.axes:
            for c in ax.collections:
                if isinstance(c, mcoll_.PolyCollection) and c.get_zorder() == 0 and c.get_array() is not None:
                    bb = c.get_datalim(ax.transData)
                    kanten.append(float(min(ax.transData.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])[:, 1])))
        return min(kanten, default=None)

    def kasten(fig, t):
        fig.canvas.draw()
        return t.get_window_extent(fig.canvas.get_renderer())

    def ring_gekreuzt(fig) -> bool:
        """Kreuzt eine Datenlinie den Kasten eines Ringwerts? Dichte Abtastung, unabhaengig von rp.ringwerte_freistellen."""
        fig.canvas.draw()
        r_ = fig.canvas.get_renderer()
        for ax in fig.axes:
            if ax.name != "polar":
                continue
            kaesten_ = [t.get_window_extent(r_) for t in ax.texts if getattr(t, "_ringwert", False)]
            for ln in ax.lines:
                xy = ln.get_xydata()
                if len(xy) > 50 or len(xy) < 2:
                    continue
                pkt = ax.transData.transform(xy)
                for p_, q_ in zip(pkt[:-1], pkt[1:]):
                    for t_ in np.linspace(0.0, 1.0, 300):
                        x_, y_ = p_ + t_ * (q_ - p_)
                        if any(k_.x0 <= x_ <= k_.x1 and k_.y0 <= y_ <= k_.y1 for k_ in kaesten_):
                            return True
        return False

    def fang(fig, name, *a, **k):
        texte = [t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
        pfeile = [t for t in fig.findobj(mtext.Annotation) if not t.get_text().strip() and t.arrow_patch is not None]
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        alle_texte.setdefault(name, set()).update(t.get_text() for t in texte)
        gefangen[name] = {"texte": [t.get_text() for t in texte], "kaesten": {id(t): t.get_window_extent(r) for t in texte}, "obj": texte,
                          "befunde": rp.layout_befunde(fig), "hoehe_mm": round(fig.get_size_inches()[1] * 25.4, 1),
                          "rand_pt": rp.rand_abstand(fig),
                          "ueber_pt": rp.text_ueberdeckung(fig),
                          "pfeile": [p.arrow_patch.get_window_extent(r) for p in pfeile], "achsen": [ax.get_position().bounds for ax in fig.axes],
                          "ticks": [[t.get_text() for t in ax.get_xticklabels()] for ax in fig.axes],
                          "yticks": [[t.get_text() for t in ax.get_yticklabels()] for ax in fig.axes],
                          "balken": [(tuple(float(v) for v in ax.get_ylim()), getattr(getattr(ax, "_colorbar", None), "extend", None)) for ax in fig.axes],
                          "bild_unten_px": flaechen_unten_px(fig, r),
                          "fig_hoehe_px": fig.bbox.height, "dpi": float(fig.dpi),
                          "anmerkungen": [(t.get_text(), tuple(float(v) for v in t.xyann)) for t in fig.findobj(mtext.Annotation) if t.get_text().strip()],
                          "ringwerte": [[(t.get_text(), t.get_zorder(), float(np.rad2deg(t.get_position()[0])) % 360.0) for t in ax.texts
                                         if not isinstance(t, mtext.Annotation) and re.fullmatch(r"(\$-\$)?\d+(\.\d+)?", t.get_text())]
                                        for ax in fig.axes if ax.name == "polar"],
                          "ringe": [[round(float(v), 6) for v in ax.get_yticks()] for ax in fig.axes if ax.name == "polar"],
                          # Profile sind Vielecke mit wenigen Ecken; der Nullring in Fig3 (240 Punkte) ist eine Bezugslinie, keine Daten
                          "linien_z": [min((ln.get_zorder() for ln in ax.lines if len(ln.get_xdata()) <= 8), default=None) for ax in fig.axes if ax.name == "polar"],
                          "flaechen_z": [min((pa.get_zorder() for pa in ax.patches), default=None) for ax in fig.axes if ax.name == "polar"],
                          "ylim": [tuple(float(v) for v in ax.get_ylim()) for ax in fig.axes],
                          "xlim": [tuple(float(v) for v in ax.get_xlim()) for ax in fig.axes],
                          "ring_gekreuzt": ring_gekreuzt(fig),
                          "legende": [t.get_text() for lg in fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()] for t in lg.get_texts()]}
        if name.startswith("Fig2_"):                         # gekuerzt genau dort, wo die lange Fassung einen anderen Text der Achse beruehrt
            lang, paare = "$\\leftarrow$ hybrid zone (below 0.10)", []
            for ax in fig.axes:
                for h in [t for t in ax.texts if "hybrid zone" in t.get_text()]:
                    ist = h.get_text()
                    h.set_text(lang)
                    beruehrt = any(rp.ueberdecken(fig, h, t) for t in ax.texts if t is not h)
                    h.set_text(ist)
                    paare.append((ist != lang, beruehrt))
            gefangen[name]["hinweise"] = paare
        return echt(fig, name, *a, **k)

    def setze(fenster, aus):
        pr.PHASES = {i: dict(e) for i, e in enumerate(fenster, start=1)}
        pr.FENSTER = tuple(pr.PHASES)
        pr.OUT_DIR = aus
        gefangen.clear()
        return {i: pr.load_phase(i, begriffe=False) for i in pr.FENSTER}

    def schneiden(a, b, rand=0.5):
        return min(a.x1, b.x1) - max(a.x0, b.x0) > rand and min(a.y1, b.y1) - max(a.y0, b.y0) > rand

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            # ---- L1
            fig, ax = rp.figure("single", height_mm=50)
            ax.set_xlabel("sauber")
            fig.subplots_adjust(left=0.2, bottom=0.25)
            ok(rp.layout_befunde(fig) == [], "L1 eine saubere Abbildung hat keinen Befund")
            rand = fig.text(1.02, 0.5, "ragt hinaus", ha="left")
            b = rp.layout_befunde(fig)
            ok(len(b) == 1 and b[0][0] == "rand" and "ragt hinaus" in b[0][1], "L1 ein Text ueber dem Rand faellt als Befund der Art rand auf")
            rand.remove()
            t1, t2 = fig.text(0.5, 0.6, "erster Text"), fig.text(0.52, 0.6, "zweiter Text")
            t3 = fig.text(0.5, 0.9, "weit weg")
            b = rp.layout_befunde(fig)
            ok(len(b) == 1 and b[0][0] == "ueberdeckung" and rp.ueberdecken(fig, t1, t2) and not rp.ueberdecken(fig, t1, t3),
               "L1 zwei Texte uebereinander fallen auf, ueberdecken() nennt genau dieses Paar")
            try:
                rp.pruefe_layout(fig, "probe"); bricht = False
            except AssertionError as e:
                bricht = "probe: Texte ueberdecken einander" in str(e)
            ok(bricht, "L1 pruefe_layout bricht wie bisher mit dem Namen der Abbildung ab")
            plt.close(fig)

            # ---- L2
            def probe(name, modus):
                rp._MANIFEST.clear(); rp.LAYOUT_BEFUNDE.clear()
                rp.LAYOUT = modus
                f, a_ = rp.figure("single", height_mm=40)
                a_.axis("off")
                f.text(0.5, 0.6, "geheimer Begriff eins"); f.text(0.52, 0.6, "geheimer Begriff zwei")
                puffer = io.StringIO()
                with contextlib.redirect_stdout(puffer):
                    try:
                        rp.save(f, name, "single", tmp / "l2", greyscale_check=False); fehler = None
                    except AssertionError as e:
                        fehler = str(e)
                rp.write_manifest(tmp / "l2")
                kopf = next(csv.reader(open(tmp / "l2" / "manifest.csv", encoding="utf-8"))) if rp._MANIFEST else []
                zeile = dict(rp._MANIFEST[0]) if rp._MANIFEST else {}
                plt.close("all")
                return puffer.getvalue(), fehler, kopf, zeile

            aus, fehler, kopf, zeile = probe("FigX_probe", "melden")
            ok(fehler is None and "LAYOUT FigX_probe: 1 Befunde (0 Rand, 1 Ueberdeckung, 0 Daten)" in aus and "LAYOUT-Text FigX_probe: Texte ueberdecken einander" in aus
               and zeile.get("layout") == 1 and "layout" in kopf, "L2 melden: Befund in der Ausgabe mit Text, Zahl der Befunde im Manifest")
            ok(kopf[-3:] == ["layout", "rand_pt", "ueber_pt"] and isinstance(zeile.get("rand_pt"), float) and zeile["rand_pt"] > 5.0,
               f"L2 melden: das Manifest nennt den kleinsten Abstand eines Texts vom Rand ({zeile.get('rand_pt')} pt)")
            ok(isinstance(zeile.get("ueber_pt"), float) and zeile["ueber_pt"] > rp.UEBERDECKUNG_PT,
               f"L2 melden: das Manifest nennt die groesste Ueberdeckung zweier Texte ({zeile.get('ueber_pt')} pt, ein Befund)")
            aus, fehler, kopf, zeile = probe("FigA8a_probe", "melden")
            ok("LAYOUT FigA8a_probe: 1 Befunde" in aus and "geheimer Begriff" not in aus and "LAYOUT-Text" not in aus and zeile.get("layout") == 1,
               "L2 melden bei einer Abbildung mit Begriffen: nur die Zahl der Befunde, kein Text")
            aus, fehler, kopf, zeile = probe("FigX_probe", "streng")
            ok(fehler is not None and "1 Befunde im Layout" in fehler and not rp._MANIFEST, "L2 streng: ein Befund bricht die Abbildung ab, sie steht nicht im Manifest")
            aus, fehler, kopf, zeile = probe("FigX_probe", "aus")
            ok(fehler is None and "LAYOUT" not in aus and "layout" not in zeile and "rand_pt" not in zeile and "ueber_pt" not in zeile
               and kopf == ["file", "width_class", "width_mm", "height_mm", "tiff_dpi", "font", "note"],
               "L2 aus: keine Pruefung, das Manifest hat die bisherigen Spalten")
            rp.LAYOUT = "aus"; rp._MANIFEST.clear(); rp.LAYOUT_BEFUNDE.clear()

            # ---- L18: Reserve am Rand mit einer Ersatzschrift
            fig, ax = rp.figure("single", height_mm=50)
            ax.axis("off")
            nah = fig.text(0.5, 0.5, "nah am Rand", ha="right", va="center")
            px18 = fig.dpi / 72.0

            def ruecke(pt):                                       # rechte Kante des Kastens pt Punkt vor dem rechten Rand der Abbildung
                nah.set_position((1.0 - pt * px18 / fig.bbox.width, 0.5))
                return rp.rand_abstand(fig)

            echte_schrift = rp.active_font
            try:
                d1 = ruecke(1.0)
                mit15, ohne = rp.layout_befunde(fig, reserve_pt=1.5), rp.layout_befunde(fig, reserve_pt=0)
                ok(abs(d1[0] - 1.0) < 0.1 and d1[1] == "nah am Rand", f"L18 rand_abstand nennt den kleinsten Abstand und seinen Text ({d1[0]:.2f} pt)")
                ok(len(mit15) == 1 and mit15[0][0] == "rand" and "pt vom Rand" in mit15[0][1] and "nah am Rand" in mit15[0][1] and ohne == [],
                   "L18 ein Text 1 pt vor dem Rand: Befund mit einer Reserve von 1,5 pt, keiner ohne Reserve")
                rp.active_font = lambda: "Liberation Sans"
                ersatz, r_ersatz = rp.layout_befunde(fig), rp.rand_reserve()
                try:
                    rp.pruefe_layout(fig, "probe18"); frei18 = True       # der Abbruch kennt die Reserve nicht: die Abbildung wird gezeichnet
                except AssertionError:
                    frei18 = False
                try:
                    rp.pruefe_layout(fig, "probe18", reserve_pt=1.5); bricht18 = False
                except AssertionError as e:
                    bricht18 = "probe18: Text liegt" in str(e)
                rp.active_font = lambda: rp.ZIELSCHRIFT
                ziel18, r_ziel = rp.layout_befunde(fig), rp.rand_reserve()
                ok(r_ersatz == rp.RESERVE_ERSATZ_PT == 1.5 and len(ersatz) == 1 and "Liberation Sans statt Arial" in ersatz[0][1],
                   "L18 mit einer Ersatzschrift gilt die Reserve von 1,5 pt: derselbe Text ist ein Befund")
                ok(frei18 and bricht18, "L18 pruefe_layout bricht wegen der Reserve nicht ab (nur mit ausdruecklicher Reserve): die Abbildung wird gezeichnet, der Befund steht im Manifest")
                ok(r_ziel == 0.0 and ziel18 == [], "L18 mit der Zielschrift Arial gilt keine Reserve: derselbe Text ist kein Befund")
                rp.active_font = lambda: "Liberation Sans"
                d2 = ruecke(2.5)
                weit = rp.layout_befunde(fig)
                d3 = ruecke(-1.0)
                rp.active_font = lambda: rp.ZIELSCHRIFT
                aussen = rp.layout_befunde(fig)
                ok(abs(d2[0] - 2.5) < 0.1 and weit == [] and abs(d3[0] + 1.0) < 0.1 and len(aussen) == 1 and "ragt ueber den Rand" in aussen[0][1],
                   "L18 ein Text 2,5 pt vor dem Rand ist auch mit Ersatzschrift kein Befund; einer 1 pt ueber dem Rand ist es mit jeder Schrift")
            finally:
                rp.active_font = echte_schrift
            plt.close(fig)
            leer, _ = rp.figure("single", height_mm=30)
            leer.axes[0].axis("off")
            ok(rp.rand_abstand(leer) == (None, ""), "L18 eine Abbildung ohne Text hat keinen Abstand")
            plt.close(leer)

            # ---- L20: groesste Ueberdeckung zweier Texte
            fig, ax = rp.figure("single", height_mm=50)
            ax.axis("off")
            links = fig.text(0.5, 0.5, "links", ha="right", va="center")       # rechte Kante des Kastens bei 0.5
            rechts = fig.text(0.5, 0.5, "rechts", ha="left", va="center")      # linke Kante des Kastens bei 0.5
            px20 = fig.dpi / 72.0

            def schiebe(pt):                                      # die Kaesten ueberdecken sich in der Breite um pt Punkt (negativ: Luecke)
                rechts.set_position((0.5 - pt * px20 / fig.bbox.width, 0.5))
                return rp.text_ueberdeckung(fig), [b_ for b_ in rp.layout_befunde(fig, reserve_pt=0) if b_[0] == "ueberdeckung"]

            (u05, b05), (u07, b07), (um2, bm2) = schiebe(0.5), schiebe(0.7), schiebe(-2.0)
            ok(abs(u05[0] - 0.5) < 0.05 and b05 == [] and abs(u07[0] - 0.7) < 0.05 and len(b07) == 1 and rp.UEBERDECKUNG_PT == 0.6,
               f"L20 text_ueberdeckung misst die Ueberdeckung zweier Texte ({u05[0]:.2f} und {u07[0]:.2f} pt); ein Befund entsteht erst ueber 0,6 pt")
            ok(abs(um2[0] + 2.0) < 0.05 and bm2 == [] and {um2[1], um2[2]} == {"links", "rechts"},
               f"L20 getrennte Texte: negativer Wert ({um2[0]:.2f} pt) mit den zwei Texten, kein Befund")
            rechts.set_visible(False)
            ok(rp.text_ueberdeckung(fig) == (None, "", ""), "L20 mit einem Text gibt es keine Ueberdeckung")
            plt.close(fig)

            # ---- Daten: zwei kleine und zwei grosse Fenster
            erfundenes_fenster(tmp / "k1", (8, 4, 3, 4), 1, rng, anteil_gross=0.31)
            erfundenes_fenster(tmp / "k2", (14, 4, 10, 14), 2, rng, knapp=0.9)
            erfundenes_fenster(tmp / "g3", (43, 29, 27, 47), 3, rng, rho_klein=0.9)
            erfundenes_fenster(tmp / "g4", (66, 76, 48, 81), 4, rng, rho_klein=0.85)
            klein = [{"dir": tmp / "k1", "years": (1991, 2002), "nr": 1, "feld": "QC"}, {"dir": tmp / "k2", "years": (2003, 2007), "nr": 2, "feld": "QC"}]
            gross = [{"dir": tmp / "g3", "years": (2008, 2017), "nr": 3, "feld": "QC"}, {"dir": tmp / "g4", "years": (2018, 2026), "nr": 4, "feld": "QC"}]
            rp.save = fang
            alle_befunde = {}

            # ---- L3 bis L5 und L10 an den kleinen Fenstern
            data = setze(klein, tmp / "klein")
            puffer = io.StringIO()
            with contextlib.redirect_stdout(puffer):
                pr.figA6_dimension_heatmap(data); pr.figA7_membership_heatmap(data); pr.fig2_margin_distribution(data); pr.figA2_extended_tem(data)
                pr.fig5_ws_reference_coherence(data)
            aus_klein = puffer.getvalue()
            g = gefangen["FigA6_dimension_heatmap"]
            koepfe = [t for t in g["obj"] if "$n$ = " in t.get_text() and "topics" not in t.get_text()]
            breiten = [b[2] for b in g["achsen"][:2]]
            def kopfluecken(g_):                                   # waagerechte Luecken zwischen benachbarten Koepfen eines Panels, in Punkten
                kk = [t for t in g_["obj"] if "$n$ = " in t.get_text() and "topics" not in t.get_text()]
                aus = []
                for ax_ in {id(t.axes): t.axes for t in kk}.values():
                    reihe = sorted((g_["kaesten"][id(t)] for t in kk if t.axes is ax_), key=lambda bb: bb.x0)
                    aus += [(b.x0 - a.x1) * 72.0 / g_["dpi"] for a, b in zip(reihe[:-1], reihe[1:])]
                return aus
            luecken = kopfluecken(g)
            ok(len(luecken) == 6 and min(luecken) >= 4.0 - 1e-6, f"L3 FigA6 mit kleinen Fenstern: zwischen benachbarten Koepfen bleiben mindestens 4 Punkte ({min(luecken):.1f})")
            ok(len(koepfe) == 8 and not g["befunde"] and "FigA6: Panelbreiten" in aus_klein and breiten[0] / sum(breiten) > 19 / 61 + 0.03,
               f"L3 FigA6 mit kleinen Fenstern: acht Koepfe ohne Ueberdeckung, das schmale Panel ist gewachsen ({breiten[0] / sum(breiten):.2f} statt {19 / 61:.2f})")
            g = gefangen["FigA7_membership_heatmap"]
            ok(sum(t == "0.10" for t in g["texte"]) == 2 and sum(t == "0.05" for t in g["texte"]) == 2 and not g["befunde"], "L4 FigA7: Beschriftungen der Schwellen ohne Ueberdeckung")
            g = gefangen["Fig2_margin_distribution"]
            hinweise = [t for t in g["texte"] if "hybrid zone" in t]
            ok(len(hinweise) == 2 and not g["befunde"] and set(hinweise) <= {"$\\leftarrow$ hybrid zone (below 0.10)", "$\\leftarrow$ hybrid zone"}
               and any(k_ for k_, _ in g["hinweise"]) and all(k_ == b_ for k_, b_ in g["hinweise"]),
               f"L5 Fig2 mit kleinen Fenstern: Hinweis genau dort gekuerzt, wo die lange Fassung den Kasten beruehrt ({sum(k_ for k_, _ in g['hinweise'])} von 2)")
            g = gefangen["FigA2_extended_tem"]
            ok("0.2" in g["ticks"][0] and "0.5" not in g["ticks"][0] and not g["befunde"], "L10 FigA2: Teilstriche bis 0,2 bei einem Topic mit Anteil 0,31")
            g = gefangen["Fig4_ws_reference_coherence"]
            ok(not any(re.fullmatch(r"0\.\d\d", t) for t in g["texte"]) and not g["befunde"], "L6 Fig4 ohne Topic unter der Basislinie: keine Beschriftung")
            alle_befunde.update({("klein", n_): v["befunde"] for n_, v in gefangen.items()})

            # ---- L3, L5, L6, L8 an den grossen Fenstern
            data = setze(gross, tmp / "gross")
            puffer = io.StringIO()
            with contextlib.redirect_stdout(puffer):
                pr.figA6_dimension_heatmap(data); pr.figA7_membership_heatmap(data); pr.fig2_margin_distribution(data)
                pr.fig5_ws_reference_coherence(data); pr.figA5_indicator_correlations(1); pr.figS1_model_interface()
            aus_gross = puffer.getvalue()
            g = gefangen["FigA6_dimension_heatmap"]
            breiten = [b[2] for b in g["achsen"][:2]]
            anteil, luecken = breiten[0] / sum(breiten), kopfluecken(g)
            ok(146 / 417 - 0.01 <= anteil <= 0.5 and min(luecken) >= 4.0 - 1e-6 and not g["befunde"]
               and (("FigA6: Panelbreiten" in aus_gross) == (anteil > 146 / 417 + 0.01)),
               f"L3 FigA6 mit grossen Fenstern: Panelbreiten nach der Zahl der Topics, nur so weit gewachsen, dass die Koepfe 4 Punkte Abstand halten "
               f"({anteil:.2f} statt {146 / 417:.2f}, kleinste Luecke {min(luecken):.1f})")
            g = gefangen["Fig2_margin_distribution"]
            ok(len(g["hinweise"]) == 2 and all(k_ == b_ for k_, b_ in g["hinweise"]) and not g["befunde"],
               f"L5 Fig2 mit grossen Fenstern: dieselbe Regel, ohne Befund ({sum(k_ for k_, _ in g['hinweise'])} von 2 gekuerzt)")
            g = gefangen["Fig4_ws_reference_coherence"]
            marken = [t for t in g["obj"] if re.fullmatch(r"0\.\d\d", t.get_text())]
            ok(sorted(t.get_text() for t in marken) == ["0.85", "0.90"] and not g["befunde"],
               "L6 Fig4: in beiden Zeilen ist das Topic unter der Basislinie beschriftet, ohne Ueberdeckung")
            g = gefangen["FigA5a_indicator_correlations_phase3"]
            ok(g["hoehe_mm"] == 128.0 and "QC, 2008 to 2017\n$n$ = 146 topics" in g["texte"] and not g["befunde"], "L8 FigA5: 128 mm hoch, Name des Fensters in der Abbildung")
            ok(g["bild_unten_px"] is not None and g["bild_unten_px"] / g["fig_hoehe_px"] < 0.12, "L8 FigA5: unter der Matrix bleiben weniger als 12 Prozent der Hoehe")

            # ---- L7
            g = gefangen["FigS1_model_interface"]
            ok("embeddings, for EO3 and EO5" in g["texte"] and "reduced space, for PE2 only" in g["texte"] and not g["befunde"],
               "L7 FigS1: Einbettungen fuer EO3 und EO5, reduzierter Raum fuer PE2")
            zeilen = [t for t in g["obj"] if t.get_text() in ("Eighteen indicators", "Five dimension scores", "Four memberships and the margin")]
            klein_pfeile = [p for p in g["pfeile"] if p.height < 12 * g["fig_hoehe_px"] / 317.5 and p.width < 10]
            ok(len(zeilen) == 3 and len(klein_pfeile) >= 2 and not any(schneiden(p, g["kaesten"][id(t)], rand=0.0) for p in klein_pfeile for t in zeilen),
               f"L7 FigS1: die kleinen Pfeile im untersten Kasten liegen auf keiner der drei Zeilen ({len(klein_pfeile)} Pfeile)")
            alt_e, alt_r = list(config.INDICATOR_AUS_EINBETTUNGEN), list(config.INDICATOR_AUS_REDUZIERTEM_RAUM)
            try:
                config.INDICATOR_AUS_EINBETTUNGEN[:] = ["EO3"]
                with contextlib.redirect_stdout(io.StringIO()):
                    pr.figS1_model_interface()
                ok("embeddings, for EO3 only" in gefangen["FigS1_model_interface"]["texte"], "L7 FigS1: mit einem Platz heisst es for EO3 only")
            finally:
                config.INDICATOR_AUS_EINBETTUNGEN[:] = alt_e; config.INDICATOR_AUS_REDUZIERTEM_RAUM[:] = alt_r
            alle_befunde.update({("gross", n_): v["befunde"] for n_, v in gefangen.items()})

            # ---- L9: zwei duenne Baender nebeneinander am Ziel
            paare = [(0, 0)] * 10 + [(1, 0)] * 3 + [(2, 0)] * 3 + [(3, 0)] * 3 + [(1, 1)] * 5 + [(2, 2)] * 9 + [(3, 3)] * 12
            kl = {0: range(0, 43), 1: range(43, 72), 2: range(72, 99), 3: range(99, 146)}          # Topics je Konfiguration im Fenster g3
            kr = {0: range(0, 66), 1: range(66, 142), 2: range(142, 190), 3: range(190, 271)}
            zl, zr = {k: iter(v) for k, v in kl.items()}, {k: iter(v) for k, v in kr.items()}
            m = pd.DataFrame([{"phase1_topic": next(zl[i]), "phase2_topic": next(zr[j]), "cosine": 0.95, "jaccard": 0.3} for i, j in paare])
            with contextlib.redirect_stdout(io.StringIO()):
                pr.figP1_migration_sankey({"p1": data[1], "p2": data[2], "matches": m})
            g = gefangen["FigP1_migration_sankey"]
            ok(g["texte"].count("3") == 6 and not g["befunde"], "L9 FigP1: drei duenne Baender mit je drei Paaren, Zahlen ohne Ueberdeckung")
            alle_befunde[("gross", "FigP1_migration_sankey")] = g["befunde"]
            wenige = [(0, 0), (0, 0), (0, 1), (1, 3), (2, 2), (3, 3), (3, 0)]                      # sieben Paare: jedes Band ist hoch genug fuer seine Zahl
            zl, zr = {k: iter(v) for k, v in kl.items()}, {k: iter(v) for k, v in kr.items()}
            m7 = pd.DataFrame([{"phase1_topic": next(zl[i]), "phase2_topic": next(zr[j]), "cosine": 0.95, "jaccard": 0.3} for i, j in wenige])
            with contextlib.redirect_stdout(io.StringIO()):
                pr.figP1_migration_sankey({"p1": data[1], "p2": data[2], "matches": m7})
            g = gefangen["FigP1_migration_sankey"]
            ok(g["texte"].count("1") == 10 and g["texte"].count("2") == 2 and not g["befunde"],
               "L9 FigP1 mit wenigen Paaren: auch das Band eines einzelnen Paars traegt seine Zahl (fuenf Baender mit 1, eines mit 2, je links und rechts)")
            alle_befunde[("gross", "FigP1_wenige")] = g["befunde"]
            # leere Knoten: zwei Konfigurationen ohne Paar nebeneinander (links Emergent und Trend, rechts Trend und Complement)
            for leer, name_ in (([(0, 0)] * 9 + [(3, 0)] * 4 + [(0, 1)] * 5, "mitte"), ([(0, 0)] * 12 + [(1, 0)] * 6, "unten"), ([(3, 3)] * 12 + [(2, 3)] * 6, "oben")):
                zl, zr = {k: iter(v) for k, v in kl.items()}, {k: iter(v) for k, v in kr.items()}
                ml = pd.DataFrame([{"phase1_topic": next(zl[i]), "phase2_topic": next(zr[j]), "cosine": 0.95, "jaccard": 0.3} for i, j in leer])
                with contextlib.redirect_stdout(io.StringIO()):
                    pr.figP1_migration_sankey({"p1": data[1], "p2": data[2], "matches": ml})
                g = gefangen["FigP1_migration_sankey"]
                ok(sum(1 for t in g["texte"] if t.endswith("$n$ = 0")) >= 4 and not g["befunde"],
                   f"L9 FigP1 mit leeren Knoten ({name_}): die Namen benachbarter Knoten ohne Paar ruecken auseinander, kein Befund im Layout")
                alle_befunde[("gross", f"FigP1_leer_{name_}")] = g["befunde"]

            # ---- L19: FigP2 und Fig5 halten Abstand vom Rand
            zl, zr = {k: iter(v) for k, v in kl.items()}, {k: iter(v) for k, v in kr.items()}
            mp2 = pd.DataFrame([{"phase1_topic": next(zl[i]), "phase2_topic": next(zr[j]), "cosine": 0.95, "jaccard": 0.3} for i, j in paare])
            with contextlib.redirect_stdout(io.StringIO()):
                pr.figP2_membership_shift({"p1": data[1], "p2": data[2], "matches": mp2})
            g = gefangen["FigP2_membership_shift_heatmap"]
            skala = [t for t in g["texte"] if t.startswith("Mean ")]
            ok(len(skala) == 1 and "(2018 to 2026 $-$ 2008 to 2017)" in skala[0] and not g["befunde"] and (g["rand_pt"][0] >= 4.0 or not ersatzschrift),
               f"L19 FigP2: die Farbskala nennt beide Fenster mit Jahren, kein Befund, kleinster Abstand vom Rand {g['rand_pt'][0]:.2f} pt{schwelle(4)}")
            alle_befunde[("gross", "FigP2_membership_shift_heatmap")] = g["befunde"]

            # ---- L21: Farbskala von FigP2
            nn_ = np.array([[4, 0, 1, 2], [1, 1, 0, 2], [0, 0, 2, 1], [1, 0, 2, 1]])
            mw_ = np.array([[-0.094, np.nan, -0.32, -0.11], [0.05, 0.05, np.nan, -0.07], [np.nan, np.nan, 0.04, -0.02], [0.1003, np.nan, 0.27, -0.04]])
            ok(pr.skala_figP2(mw_, nn_, 0.1) == ([-0.1, -0.05, 0.0, 0.05, 0.1], ["$-$0.10", "$-$0.05", "0.00", "+0.05", "+0.10"], "both")
               and pr.skala_figP2(mw_, nn_, 0.378) == ([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], ["$-$0.30", "$-$0.20", "$-$0.10", "0.00", "+0.10", "+0.20", "+0.30"], "neither"),
               "L21 skala_figP2: Grenze 0,10 mit Schritten von 0,05 und Spitzen an beiden Enden; Grenze 0,378 mit den bisherigen Teilstrichen bis 0,30, ohne Spitzen")
            ok(pr.skala_figP2(np.array([[0.15, 0.3], [0.1, -0.1]]), np.array([[5, 1], [3, 2]]), 0.15)[::2] == ([-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15], "max")
               and pr.skala_figP2(np.array([[0.25, -0.3], [0.1, -0.1]]), np.array([[5, 1], [3, 2]]), 0.25)[::2] == ([-0.2, -0.1, 0.0, 0.1, 0.2], "min")
               and pr.skala_figP2(np.array([[0.25, -0.3], [0.1, -0.1]]), np.array([[5, 3], [3, 2]]), 0.3)[2] == "neither",
               "L21 skala_figP2: Schritte von 0,05 unter einer Grenze von 0,2; eine Spitze nur auf der Seite, auf der eine Zelle mit weniger als drei Paaren ueber der Grenze liegt")

            def paar_p2(zellen):
                """Erfundenes Paar fuer FigP2: je Zelle (Zeile, Spalte) eine Liste von Aenderungen von m_ws, ein Paar je Wert."""
                z1, z2, zm, t = [], [], [], 0
                for (i_, j_), werte_ in zellen.items():
                    for d_ in werte_:
                        z1.append({"topic": t, "signal_type": pr.CLS[i_], "m_ws": 0.5}); z2.append({"topic": t, "signal_type": pr.CLS[j_], "m_ws": 0.5 + d_})
                        zm.append({"phase1_topic": t, "phase2_topic": t, "cosine": 0.95, "jaccard": 0.3}); t += 1
                return {"p1": {"classified": pd.DataFrame(z1).set_index("topic")}, "p2": {"classified": pd.DataFrame(z2).set_index("topic")}, "matches": pd.DataFrame(zm)}

            def zeichne_p2(zellen):
                with contextlib.redirect_stdout(io.StringIO()):
                    pr.figP2_membership_shift(paar_p2(zellen))
                g_ = gefangen["FigP2_membership_shift_heatmap"]
                balken_ = [(lim_, ext_, marken_) for (lim_, ext_), marken_ in zip(g_["balken"], g_["yticks"]) if ext_ is not None]
                return g_, balken_

            # eine Zelle mit vier Paaren bei -0,09: Grenze 0,10; drei Zellen mit weniger Paaren liegen darueber (wie das frueheste Paar des Laufs H-20261222)
            g, balken = zeichne_p2({(0, 0): [-0.09] * 4, (0, 2): [-0.32], (3, 2): [0.27, 0.27], (1, 1): [0.05], (3, 0): [0.12]})
            ok(len(balken) == 1 and abs(balken[0][0][0] + 0.1) < 1e-9 and abs(balken[0][0][1] - 0.1) < 1e-9 and balken[0][1] == "both"
               and [m_.replace("\u2212", "-") for m_ in balken[0][2]] == ["$-$0.10", "$-$0.05", "0.00", "+0.05", "+0.10"] and not g["befunde"],
               f"L21 FigP2 mit einer Grenze von 0,10: Der Balken reicht von -0,10 bis +0,10 ({balken[0][0][0]:+.2f} bis {balken[0][0][1]:+.2f}) und ist ganz gefaerbt, "
               "Teilstriche in Schritten von 0,05, Spitzen an beiden Enden, kein Befund im Layout")
            alle_befunde[("gross", "FigP2_grenze_0_10")] = g["befunde"]
            g, balken = zeichne_p2({(0, 0): [-0.36] * 4, (0, 2): [-0.32], (3, 2): [0.27, 0.27], (1, 1): [0.05] * 3})
            ok(len(balken) == 1 and abs(balken[0][0][1] - 0.36) < 1e-9 and balken[0][1] == "neither" and len(balken[0][2]) == 7 and balken[0][2][-1] == "+0.30" and not g["befunde"],
               "L21 FigP2 mit einer Grenze von 0,36: Teilstriche bis 0,30 wie bisher, keine Spitzen")
            alle_befunde[("gross", "FigP2_grenze_0_36")] = g["befunde"]

            # ---- L12: Ringwerte
            def radar(werte, ringe, winkel, bezug=None, rmax=5.0):
                f_, a_ = rp.figure("single", height_mm=80, polar=True)
                a_.set_theta_offset(np.pi / 2); a_.set_theta_direction(-1)
                achsen_ = np.linspace(0, 2 * np.pi, 5, endpoint=False)
                a_.set_xticks(achsen_); a_.set_xticklabels([]); a_.set_ylim(0, rmax)
                for v in werte:
                    a_.plot(list(achsen_) + [achsen_[0]], list(v) + [v[0]], marker="o", markersize=3, zorder=3)
                if bezug is not None:                             # Bezugsring mit vielen Punkten: zaehlt nicht als Daten
                    a_.plot(np.linspace(0, 2 * np.pi, 240), np.full(240, bezug), zorder=1)
                rp.radial_ticks(a_, ringe, angle_deg=winkel)
                f_.subplots_adjust(left=0.15, right=0.85, top=0.9, bottom=0.1)
                return f_, a_

            def ringtexte(a_):
                return [t for t in a_.texts if getattr(t, "_ringwert", False)]

            def zaehle(f_, a_, winkel=None, rand_pt=1.5):
                """(gekreuzt, beruehrt) der Ringwerte, unabhaengig nachgerechnet: dichte Abtastung jeder Datenlinie und der Kreise um ihre
                Ecken gegen die Kaesten der Ringwerte; None, wenn sich zwei Ringwerte ueberdecken."""
                if winkel is not None:
                    for t in ringtexte(a_):
                        t.set_position((float(np.deg2rad(winkel)), t.get_position()[1]))
                f_.canvas.draw()
                r_ = f_.canvas.get_renderer()
                px_ = f_.dpi / 72.0
                kaesten_ = [t.get_window_extent(r_) for t in ringtexte(a_)]
                for i_ in range(len(kaesten_)):
                    for j_ in range(i_ + 1, len(kaesten_)):
                        x_, y_ = kaesten_[i_], kaesten_[j_]
                        if min(x_.x1, y_.x1) - max(x_.x0, y_.x0) > 0.6 * px_ and min(x_.y1, y_.y1) - max(x_.y0, y_.y0) > 0.6 * px_:
                            return None
                punkte_ = []
                for ln in a_.lines:
                    xy = ln.get_xydata()
                    if len(xy) > 50:
                        continue
                    pkt = a_.transData.transform(xy)
                    for p_, q_ in zip(pkt[:-1], pkt[1:]):
                        punkte_ += [p_ + t_ * (q_ - p_) for t_ in np.linspace(0.0, 1.0, 500)]
                    rad = 0.5 * ln.get_markersize() * px_
                    for p_ in pkt:                                # Rand und Inneres der Marker
                        punkte_ += [p_ + rr_ * rad * np.array([np.cos(w_), np.sin(w_)]) for rr_ in (0.5, 0.999) for w_ in np.linspace(0, 2 * np.pi, 60)]
                punkte_ = np.array(punkte_)
                innen = lambda k_, z_: bool(((punkte_[:, 0] >= k_.x0 - z_) & (punkte_[:, 0] <= k_.x1 + z_) & (punkte_[:, 1] >= k_.y0 - z_) & (punkte_[:, 1] <= k_.y1 + z_)).any())  # noqa: E731
                gekreuzt_ = [innen(k_, 0.0) for k_ in kaesten_]
                beruehrt_ = [not g_ and innen(k_, rand_pt * px_) for g_, k_ in zip(gekreuzt_, kaesten_)]
                return sum(gekreuzt_), sum(beruehrt_)

            f1, a1 = radar([[3.0] * 5], [1.0, 2.0, 4.0], 54.0, bezug=2.0)
            w = rp.ringwerte_freistellen(f1, [a1], bisher=54.0)
            ok(w == 54.0 and zaehle(f1, a1) == (0, 0), "L12 freie Ringwerte bleiben beim bisherigen Winkel; ein Bezugsring zaehlt nicht als Daten")
            plt.close(f1)
            f1, a1 = radar([[v] * 5 for v in np.arange(0.5, 4.9, 0.25)], [1.0, 2.0, 3.0, 4.0], 54.0)
            w = rp.ringwerte_freistellen(f1, [a1], bisher=54.0)
            ok(w == 54.0 and zaehle(f1, a1) == (4, 0), "L12 sind an jeder Stelle alle Ringwerte gekreuzt, bleiben sie beim bisherigen Winkel")
            plt.close(f1)
            einseitig = [[1.25, 1.25, 4.0, 4.0, 4.0]]                # zwischen den ersten zwei Achsen liegt die Kante bei Radius 1, sonst weit weg
            f1, a1 = radar(einseitig, [1.0, 2.0], 36.0)
            vorher = zaehle(f1, a1)
            w = rp.ringwerte_freistellen(f1, [a1], bisher=36.0)
            stellen = {round(float(np.rad2deg(t.get_position()[0])) % 360.0, 6) for t in ringtexte(a1)}
            ferne = lambda k: min(abs(k - 36.0), 360.0 - abs(k - 36.0))  # noqa: E731
            wertung = {}
            for k in [36.0] + [float(k) for k in np.arange(0.0, 360.0, 2.0) if min(min(abs(k - 72.0 * j), 360.0 - abs(k - 72.0 * j)) for j in range(5)) >= 14.0]:
                z_ = zaehle(f1, a1, winkel=k)
                if z_ is not None:
                    wertung[k] = z_ + (ferne(k),)
            erwartet = min(wertung, key=lambda k: wertung[k])
            ok(vorher is not None and vorher[0] >= 1 and w != 36.0 and stellen == {round(w, 6)} and w == erwartet and wertung[w][:2] == (0, 0),
               f"L12 gekreuzte Ringwerte ruecken an die naechste Stelle mit den wenigsten Kreuzungen ({w:.0f} statt 36 Grad, nachgerechnet {erwartet:.0f})")
            plt.close(f1)
            setze(gross, tmp / "radar")
            with contextlib.redirect_stdout(io.StringIO()):
                pr.fig1_configuration_profiles(); pr.fig3_class_profiles(data); pr.figA8_ws_detail_radars(data, 1); pr.figA9_structure_compare(data)
            radare = {k: v for k, v in gefangen.items() if k.startswith(("Fig1_", "Fig3_", "FigA8a", "FigA9"))}
            unter = all(z < min(lz, fz if fz is not None else lz) for g_ in radare.values()
                        for werte, lz, fz in zip(g_["ringwerte"], g_["linien_z"], g_["flaechen_z"]) for _, z, _ in werte if lz is not None)
            ok(len(radare) == 4 and all(any(werte for werte in g_["ringwerte"]) for g_ in radare.values()) and unter,
               "L12 in Fig1, Fig3, FigA8 und FigA9 liegen die Ringwerte unter den Linien und Flaechen der Daten")
            ok(all(len({round(w_, 4) for werte in g_["ringwerte"] for _, _, w_ in werte}) == 1 for g_ in radare.values()),
               "L12 in jeder Abbildung stehen die Ringwerte aller Panels beim selben Winkel")
            g1 = gefangen["Fig1_configuration_profiles"]
            ok(not g1["ring_gekreuzt"] and abs(g1["ringwerte"][0][0][2] - 18.0) > 1.0,
               f"L12 Fig1: kein Ringwert wird von einer Linie gekreuzt (bei {g1['ringwerte'][0][0][2]:.0f} statt 18 Grad)")
            g3 = gefangen["Fig3_class_profiles"]
            zahl_ = lambda t_: float(t_.replace("$-$", "-"))  # noqa: E731
            ok(len(g3["ringwerte"]) == 2 and all([t_ for t_, _, _ in w_] and "0" in [t_ for t_, _, _ in w_] and not any("." in t_ for t_, _, _ in w_)
                                                  and [zahl_(t_) for t_, _, _ in w_] == sorted({r_ for r_ in ringe_ if float(r_).is_integer()})
                                                  and len(ringe_) > len(w_) for w_, ringe_ in zip(g3["ringwerte"], g3["ringe"])),
               "L12 Fig3: beschriftet sind genau die ganzen Werte der Ringe, ohne Nachkommastelle; die halben Werte bleiben als Ringe")
            alle_befunde.update({("radar", n_): v["befunde"] for n_, v in radare.items()})

            # ---- L14: FigA8
            g = gefangen["FigA8a_ws_detail_radars_phase3"]
            ok("QC, 2008 to 2017" in g["texte"] and "Median of all Weak Signal topics" in g["legende"] and not any("phase" in t.lower() for t in g["legende"]),
               "L14 FigA8: Name des Fensters in der Abbildung, Legende ohne das Wort phase")
            setze([{"dir": tmp / "g3", "years": (2008, 2017), "nr": 3}, {"dir": tmp / "g4", "years": (2018, 2026), "nr": 4}], tmp / "ohne")
            daten_ohne = {i: pr.load_phase(i, begriffe=False) for i in pr.FENSTER}
            with contextlib.redirect_stdout(io.StringIO()):
                pr.figA8_ws_detail_radars(daten_ohne, 1)
            g = gefangen["FigA8a_ws_detail_radars_phase3"]
            ok("Weak Signal median of the phase" in g["legende"] and "Phase 3 (2008 to 2017)" not in g["texte"],
               "L14 FigA8 ohne Kurznamen des Felds: Legende und Kopf wie im berichteten Lauf")

            # ---- L13: Daten ausserhalb der Achse
            fig, ax = rp.figure("single", height_mm=60, polar=True)
            ax.set_ylim(0, 1.0)
            ax.plot([0, 1, 2, 3], [0.2, 0.5, 1.3, 0.4])
            b = rp.layout_befunde(fig)
            ok([x[0] for x in b] == ["daten"] and "Werte von 0.2 bis 1.3" in b[0][1], "L13 eine Radarlinie ueber der Radialachse faellt als Befund der Art daten auf")
            plt.close(fig)
            fig, ax = rp.figure("single", height_mm=60)
            ax.scatter([0.1, 0.5, 2.0], [0.1, 0.5, 0.5]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.axvline(3.0); ax.plot([0, 5], [0, 5])                 # Linien ueber die Grenzen hinaus sind kein Befund
            fig.subplots_adjust(left=0.2, bottom=0.2)
            b = rp.daten_befunde(fig)
            ok(len(b) == 1 and b[0] == ("daten", "1 von 3 Punkten liegen ausserhalb der Achse"), "L13 ein Punkt ausserhalb der Achsengrenzen faellt auf, Linien nicht")
            plt.close(fig)
            ok(pr.a9_grenzen([-0.17, 0.9])[:3] == (-0.4, 1.0, [-0.4, 0.0, 0.4, 0.8]) and pr.a9_grenzen([-0.15, 1.07])[:3] == (-0.4, 1.4, [-0.4, 0.0, 0.4, 0.8, 1.2])
               and pr.a9_grenzen([-0.5, 1.21])[:3] == (-0.8, 1.8, [-0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6]),
               "L13 a9_grenzen: bisherige Grenzen als Mindestmass, sonst waechst die Achse um ganze Ringe")
            erfundenes_fenster(tmp / "h3", (43, 29, 27, 47), 3, rng, kipp_max=0.93, rate_max=0.62, dim_plus=0.55)
            hoch = [{"dir": tmp / "h3", "years": (2008, 2017), "nr": 3, "feld": "QC"}, {"dir": tmp / "g4", "years": (2018, 2026), "nr": 4, "feld": "QC"}]
            for name, fenster, erwartet in (("gross", gross, {"A9": 1.0, "F5": 0.80, "A11": 45.0}), ("hoch", hoch, {"A9": None, "F5": 1.0, "A11": 70.0})):
                d_ = setze(fenster, tmp / f"achse_{name}")
                with contextlib.redirect_stdout(io.StringIO()):
                    pr.figA9_structure_compare(d_); pr.fig4_perturbation_flip(d_); pr.figA11_perturbation_by_class()
                a9, f5, a11 = gefangen["FigA9_structure_compare_phases"], gefangen["Fig5_perturbation_flip_vs_margin"], gefangen["FigA11_perturbation_flip_by_margin_class"]
                q90 = max(float(d_[i]["classified"][c].quantile(0.90)) for i in (1, 2) for c in pr.DIM_NAMES)
                if name == "gross":
                    ok(q90 <= 1.0 and a9["ylim"][0] == (-0.4, 1.0) and abs(f5["ylim"][0][1] - 0.80) < 1e-12 and abs(a11["ylim"][0][1] - 45.0) < 1e-12,
                       "L13 Werte innerhalb der bisherigen Grenzen: FigA9 bis 1.0, Fig5 bis 0.80, FigA11 bis 45")
                else:
                    ok(q90 > 1.0 and a9["ylim"][0][1] >= q90 and abs(a9["ylim"][0][1] - (0.4 * np.ceil(q90 / 0.4) + 0.2)) < 1e-9
                       and abs(f5["ylim"][0][1] - 1.0) < 1e-12 and abs(a11["ylim"][0][1] - 70.0) < 1e-12,
                       f"L13 Werte ueber den bisherigen Grenzen: FigA9 bis {a9['ylim'][0][1]:g} (90. Perzentil {q90:.2f}), Fig5 bis 1.0, FigA11 bis 70")
                ok(not a9["befunde"] and not f5["befunde"] and not a11["befunde"], f"L13 FigA9, Fig5 und FigA11 ({name}) ohne Befund, auch nicht bei den Daten")
                ok(f5["rand_pt"][0] >= 1.0 or not ersatzschrift, f"L19 Fig5 ({name}): kleinster Abstand eines Texts vom Rand {f5['rand_pt'][0]:.2f} pt{schwelle(1)}")
                hinweis = [t_ for t_ in f5["obj"] if "hybrid zone" in t_.get_text()]
                block = [t_ for t_ in f5["obj"] if "at least once" in t_.get_text()]
                naehe = max((rp._ueberdeckung(f5["kaesten"][id(h_)], f5["kaesten"][id(b_)], f5["dpi"] / 72.0) for h_ in hinweis for b_ in block), default=None)
                ok(len(hinweis) == 2 and len(block) == 2 and naehe is not None and (naehe <= -1.0 if ersatzschrift else naehe <= rp.UEBERDECKUNG_PT),
                   f"L19 Fig5 ({name}): Hinweis auf die Hybridzone und Block halten Abstand, Ueberdeckung {naehe:.2f} pt"
                   + (" (hoechstens -1)" if ersatzschrift else f" (mit {rp.ZIELSCHRIFT} hoechstens {rp.UEBERDECKUNG_PT})"))
            data = setze(gross, tmp / "gross2")

            # ---- L15: Aufruf als Ganzes
            import subprocess  # noqa: F401  (nur damit klar ist: hier laeuft main im selben Prozess, mit gesetzten Modulvariablen)
            rp.save = echt
            for nr_ in (3, 4):                                      # Begriffe und Zuordnungen fuer load_phase
                n_ = len(pd.read_csv(tmp / f"g{nr_}" / "signal_memberships.csv"))
                pd.DataFrame({"topic": np.repeat(range(n_), 2), "keyword": [f"wort{i}" for i in range(2 * n_)], "score": 0.5}).to_csv(tmp / f"g{nr_}" / "topic_keywords.csv", index=False)

            def aufruf(fenster, argumente):
                pr.PHASES = {i: dict(e) for i, e in enumerate(fenster, start=1)}
                pr.FENSTER = (1, 2); pr.P1_DIR, pr.P2_DIR = fenster[0]["dir"], fenster[1]["dir"]; pr.CROSS_DIR = tmp / "kein_paar"; pr.PERT_DIR = None; pr.LAUF = None
                rp._MANIFEST.clear(); rp.LAYOUT_BEFUNDE.clear()
                alt_argv, puffer, code = sys.argv, io.StringIO(), 0
                sys.argv = ["paper_figures_rp.py"] + argumente
                try:
                    with contextlib.redirect_stdout(puffer), contextlib.redirect_stderr(io.StringIO()):
                        pr.main()
                except SystemExit as e:
                    code = int(e.code or 0)
                finally:
                    sys.argv = alt_argv
                    plt.close("all")
                return code, puffer.getvalue()

            ziel = tmp / "aufruf"
            ziel.mkdir()
            (ziel / "Fig5_perturbation_flip_vs_margin.pdf").write_text("alt", encoding="utf-8")
            (ziel / "Fig5_perturbation_flip_vs_margin_greyscale.png").write_text("alt", encoding="utf-8")
            vier_ = ["Fig2_margin_distribution" + e for e in (".pdf", ".png", ".tif", "_greyscale.png")]
            for n_ in vier_:
                (ziel / n_).write_text("alt", encoding="utf-8")
            (ziel / "Fig2_margin_distribution 2.png").write_text("Kopie eines Cloud-Abgleichs", encoding="utf-8")
            (ziel / "Fig2_fruehere_abbildung.pdf").write_text("alt", encoding="utf-8")
            (ziel / "Fig20_fremd.txt").write_text("bleibt", encoding="utf-8")
            griffe = {n_: os.open(ziel / n_, os.O_RDONLY) for n_ in vier_}        # halten die alten Dateien fest: Wird eine geloescht, hat sie danach keinen Namen mehr
            (tmp / "g4" / "perturbation_topics.csv").rename(tmp / "weg_p.csv")
            code, aus = aufruf(gross, ["--out", str(ziel), "--only", "Fig2,Fig5,FigA5a,FigA8b", "--lauf", "X-20990101"])
            (tmp / "weg_p.csv").rename(tmp / "g4" / "perturbation_topics.csv")
            kopf_, *zeilen_ = list(csv.reader(open(ziel / "manifest.csv", encoding="utf-8")))
            man = {z[0]: dict(zip(kopf_, z)) for z in zeilen_}
            ok(code == 1 and "GESCHEITERT Fig5: FileNotFoundError" in aus and "gescheitert: Fig5" in aus and not list(ziel.glob("Fig5_*"))
               and (ziel / "Fig2_margin_distribution.pdf").stat().st_size > 1000 and (ziel / "Fig20_fremd.txt").is_file(),
               "L15 fehlende Eingabe: Fig5 scheitert, der Aufruf endet mit 1, die fruehere Fassung von Fig5 ist weg, die uebrigen sind neu gezeichnet")
            alt_ = {n_: os.fstat(g_) for n_, g_ in griffe.items()}
            for g_ in griffe.values():
                os.close(g_)
            selbe_ = [n_ for n_ in vier_ if alt_[n_].st_nlink == 1 and alt_[n_].st_ino == (ziel / n_).stat().st_ino and alt_[n_].st_size > 1000]
            ok(selbe_ == vier_ and sorted(q.name for q in ziel.glob("Fig2_*")) == sorted(vier_),
               f"L22 Fig2 ueberschreibt seine vier Dateien (dieselbe Datei, nicht geloescht und neu angelegt: {len(selbe_)} von 4); die Kopie mit Leerzeichen "
               "und Zahl im Namen und eine fruehere Abbildung unter demselben Praefix sind weg")
            ok(sorted(man) == ["Fig2_margin_distribution", "FigA5a_indicator_correlations_phase3", "FigA8b_ws_detail_radars_phase4"]
               and man["Fig2_margin_distribution"]["fenster"] == "QC, 2008 to 2017; QC, 2018 to 2026" and man["FigA5a_indicator_correlations_phase3"]["fenster"] == "QC, 2008 to 2017"
               and man["FigA8b_ws_detail_radars_phase4"]["fenster"] == "QC, 2018 to 2026" and all(z["lauf"] == "X-20990101" for z in man.values()),
               "L15 Manifest: Fenster je Abbildung (beide, bei FigA5a und FigA8b das eigene) und die Laufkennung")
            (ziel / "FigP1_configuration_transitions.pdf").write_text("alt", encoding="utf-8")
            code, aus = aufruf(gross, ["--out", str(ziel), "--only", "FigP1,Fig2"])
            ok(code == 1 and "GESCHEITERT FigP1: FileNotFoundError (topic_matches_mutual.csv nicht vorhanden in kein_paar)" in aus and "gescheitert: FigP1" in aus
               and not list(ziel.glob("FigP1_*")) and (ziel / "Fig2_margin_distribution.pdf").stat().st_size > 1000,
               "L15 fehlende Paardaten: FigP1 scheitert sichtbar, die fruehere Fassung ist weg, Fig2 ist neu gezeichnet")
            ohne_feld = [{k: v for k, v in e.items() if k != "feld"} for e in gross]
            code, aus = aufruf(ohne_feld, ["--out", str(tmp / "aufruf_o"), "--only", "Fig2,Fig1", "--layout", "aus"])
            kopf_o = next(csv.reader(open(tmp / "aufruf_o" / "manifest.csv", encoding="utf-8")))
            ok(code == 0 and kopf_o == ["file", "width_class", "width_mm", "height_mm", "tiff_dpi", "font", "note"] and pr.fenster_der_abbildung("Fig1_configuration_profiles") == ""
               and pr.fenster_der_abbildung("FigS1_model_interface") == "",
               "L15 ohne Kurznamen des Felds: Manifest mit den bisherigen Spalten; die Schemata Fig1 und FigS1 nennen kein Fenster")
            rp.save = fang
            rp.LAYOUT = "aus"

            # ---- L16: zwei Faktorzahlen in FigA3, linker Rand von Fig4
            import json as json_
            erfundenes_fenster(tmp / "e3", (20, 14, 12, 18), 3, rng, faktoren=3)
            erfundenes_fenster(tmp / "e4", (30, 22, 20, 28), 4, rng, faktoren=4, rho_klein=0.07)
            z3 = json_.loads((tmp / "e3" / "efa_summary.json").read_text()); z3["n_parallel"] = 2
            (tmp / "e3" / "efa_summary.json").write_text(json_.dumps(z3), encoding="utf-8")
            zwei = [{"dir": tmp / "e3", "years": (2008, 2017), "nr": 3, "feld": "QC"}, {"dir": tmp / "e4", "years": (2018, 2026), "nr": 4, "feld": "QC"}]
            d_ = setze(zwei, tmp / "zwei")
            with contextlib.redirect_stdout(io.StringIO()):
                pr.figA3_scree(); pr.fig5_ws_reference_coherence(d_)
            g = gefangen["FigA3_scree_parallel_analysis"]
            ok("QC, 2008 to 2017\nparallel analysis 2, reference solution 3" in g["texte"] and "QC, 2018 to 2026\nparallel analysis 4, reference solution 4" in g["texte"]
               and "Reference solution" in g["legende"] and "Retained by parallel analysis" in g["legende"] and "Retained factors" not in g["legende"] and not g["befunde"],
               "L16 FigA3 mit verschiedenen Faktorzahlen in einem Fenster: beide Zahlen in jedem Panel, eigene Eintraege in der Legende")
            g = gefangen["Fig4_ws_reference_coherence"]
            ok(g["ticks"][0][:3] == ["0.05", "0.1", "0.2"] and "0.07" in g["texte"] and not g["befunde"] and g["xlim"][0][0] < 0.05,
               "L16 Fig4 mit einem Wert von 0,07: die Achse beginnt beim Teilstrich 0,05, der Punkt liegt nicht mehr am Rand")
            d_ = setze(gross, tmp / "gross3")
            with contextlib.redirect_stdout(io.StringIO()):
                pr.figA3_scree() if False else None
                pr.fig5_ws_reference_coherence(d_)
            g = gefangen["Fig4_ws_reference_coherence"]
            ok(g["ticks"][0][0] == "0.2" and abs(g["xlim"][0][0] - 0.2 * 0.83) < 1e-12, "L16 Fig4 ohne Wert unter 0,2: Achse wie bisher")
            alle_befunde.update({("zwei", n_): v["befunde"] for n_, v in gefangen.items()})

            # ---- L17: Seite der Beschriftung in Fig4
            erfundenes_fenster(tmp / "s1", (30, 22, 20, 28), 3, rng, faktoren=3)
            eins = [{"dir": tmp / "s1", "years": (2008, 2017), "nr": 3, "feld": "QC"}]
            d_ = setze(eins, tmp / "seite")
            ws_ = d_[1]["classified"]
            ws_ = list(ws_.index[ws_["signal_type"] == "Weak Signal"])
            jit = np.random.default_rng(20260904).uniform(-0.17, 0.17, len(ws_))        # dieselbe Streuung wie in der Abbildung (ein Fenster)
            klein = int(np.argsort(jit)[len(jit) // 2])                                 # der Punkt mit dem kleinsten Wert liegt in der Mitte der Zeile

            def zahl(anm):
                return [a_ for a_ in anm if re.fullmatch(r"\d\.\d\d", a_[0])]

            def schreibe(werte_):
                alle_ = pd.read_csv(tmp / "s1" / "signal_memberships.csv")["topic"]
                tab_ = pd.DataFrame({"topic": alle_, "ratio_vs_global": 30.0})
                tab_ = tab_.set_index("topic"); tab_.loc[ws_, "ratio_vs_global"] = werte_; tab_.reset_index().to_csv(tmp / "s1" / "reference_overlap_p3.csv", index=False)
            fern = np.where(np.arange(len(ws_)) == klein, 0.6, np.linspace(5.0, 45.0, len(ws_)))
            schreibe(fern)
            with contextlib.redirect_stdout(io.StringIO()):
                pr.fig5_ws_reference_coherence(d_)
            an_fern, fern_ohne = zahl(gefangen["Fig4_ws_reference_coherence"]["anmerkungen"]), not gefangen["Fig4_ws_reference_coherence"]["befunde"]
            nah = np.linspace(5.0, 45.0, len(ws_))
            nah[klein] = 0.21                                     # dicht am linken Rand der Achse (sie beginnt bei 0,2): links ist kein Platz
            schreibe(nah)
            with contextlib.redirect_stdout(io.StringIO()):
                pr.fig5_ws_reference_coherence(d_)
            g = gefangen["Fig4_ws_reference_coherence"]
            an_nah = zahl(g["anmerkungen"])
            ok(an_fern == [("0.60", (-4.5, 0.0))] and an_nah == [("0.21", (4.5, 0.0))] and fern_ohne and not g["befunde"],
               f"L17 Fig4: der kleinste Wert steht links von seinem Punkt, dicht am Rand der Achse rechts davon ({an_fern}, {an_nah})")
            alle_befunde.update({("seite", n_): v["befunde"] for n_, v in gefangen.items()})
            data = setze(gross, tmp / "gross4")

            # ---- L19: Fig6 fuer drei Fenster haelt unten Abstand (zweizeilige Namen unter den Feldern)
            erfundenes_fenster(tmp / "e5", (25, 20, 18, 22), 1, rng, faktoren=3)
            drei = zwei + [{"dir": tmp / "e5", "years": (2001, 2026), "nr": 1, "feld": "PIC"}]
            setze(drei, tmp / "drei")
            with contextlib.redirect_stdout(io.StringIO()):
                pr.fig6_efa_loadings()
            g = gefangen["Fig6_efa_pattern_loadings"]
            namen = [t for t in g["texte"] if t.endswith(" factors")]
            ok(sorted(namen) == ["PIC, 2001 to 2026\nthree factors", "QC, 2008 to 2017\nthree factors", "QC, 2018 to 2026\nfour factors"] and not g["befunde"]
               and (g["rand_pt"][0] >= 3.0 or not ersatzschrift),
               f"L19 Fig6 fuer drei Fenster: zweizeilige Namen unter den Feldern, kein Befund, kleinster Abstand vom Rand {g['rand_pt'][0]:.2f} pt{schwelle(3)}")
            alle_befunde[("drei", "Fig6_efa_pattern_loadings")] = g["befunde"]

            # ---- L11
            mit = {k: len(v) for k, v in alle_befunde.items() if v}
            ok(not mit and len(alle_befunde) >= 11, f"L11 alle {len(alle_befunde)} gezeichneten Abbildungen ohne Befund im Layout" + (f": {mit}" if mit else ""))

            # ---- L23: Farbflaechen und Farbbalken als Vektor
            import matplotlib.collections as mcoll
            import matplotlib.colors as mcolors
            werte23 = np.arange(12, dtype=float).reshape(3, 4) / 11.0
            werte23[1, 2] = np.nan
            karte = rp.CMAP_DIV.copy()
            karte.set_bad("#eeeeee")
            fig, (a1, a2) = rp.figure("double", height_mm=50, ncols=2)
            a1.imshow(np.ma.masked_invalid(werte23), aspect="auto", cmap=karte, vmin=0, vmax=1)
            netz = rp.flaeche(a2, werte23, karte, 0, 1, aspect="auto")
            fig.canvas.draw()
            farben = np.asarray(netz.get_facecolor())
            ok(a1.get_xlim() == a2.get_xlim() and a1.get_ylim() == a2.get_ylim() and isinstance(netz, mcoll.PolyCollection) and len(farben) == 12
               and netz.get_zorder() == 0 and not netz.get_rasterized() and not a2.images,
               "L23 flaeche: Grenzen der Achsen wie bei imshow, eine Flaeche je Zelle, Ebene 0, nicht gerastert")
            ok(np.allclose(farben, karte(np.ma.masked_invalid(werte23)).reshape(-1, 4)) and np.allclose(farben[6], mcolors.to_rgba("#eeeeee")),
               "L23 flaeche: jede Zelle traegt die Farbe der Farbkarte, die Zelle ohne Wert die Farbe fuer fehlende Werte")
            leer23 = rp.flaeche(a2, np.ma.masked_invalid(werte23), rp.CMAP_DIV, 0, 1, aspect="auto")               # diese Farbkarte laesst Zellen ohne Wert leer
            rp.als_vektor(fig)
            zelle = np.abs(np.diff(a2.transData.transform([(0.0, 0.0), (1.0, 1.0)]), axis=0))[0] * 72.0 / fig.dpi   # Breite und Hoehe einer Zelle in Punkt
            weit = [(float(p_.vertices[:, 0].max()), float(p_.vertices[:, 1].max())) for p_ in netz.get_paths()]     # so weit reicht jede Zelle nach rechts und unten
            ok(all(abs((x_ - j_ - 0.5) * zelle[0] - (rp.UEBERSTAND_PT if j_ < 3 else 0.0)) < 1e-6 and abs((y_ - i_ - 0.5) * zelle[1] - (rp.UEBERSTAND_PT if i_ < 2 else 0.0)) < 1e-6
                   for (x_, y_), (i_, j_) in zip(weit, [(i_, j_) for i_ in range(3) for j_ in range(4)])),
               f"L23 als_vektor: jede Zelle reicht {rp.UEBERSTAND_PT:g} pt unter die naechste rechts und unten, am Rand der Matrix endet sie an der Grenze")
            ecke = [p_.vertices for p_ in leer23.get_paths()]
            ok(abs(float(ecke[5][:, 0].max()) - 1.5) < 1e-12 and abs(float(ecke[2][:, 1].max()) - 0.5) < 1e-12 and float(ecke[4][:, 0].max()) > 0.5,
               "L23 als_vektor: links von einer leeren Zelle und darueber endet die Zelle an ihrer Grenze")
            b23 = rp.raster_befunde(fig)
            ok(len(b23) == 1 and b23[0][0] == "raster" and "imshow" in b23[0][1], "L23 ein Bild aus imshow faellt als Befund der Art raster auf, die Flaechen daneben nicht")
            plt.close(fig)
            layout_vorher, rp.LAYOUT = rp.LAYOUT, "melden"
            try:
                erg23 = {}
                for name23, mit_bild in (("L23_vektor", False), ("L23_bild", True)):
                    fig, ax = rp.figure("single", height_mm=50)
                    fig.subplots_adjust(left=0.2, right=0.78, bottom=0.25)
                    voll23 = np.nan_to_num(werte23, nan=0.5)             # ohne Luecke: ein Bild mit Luecke stuende mit seiner Maske als zwei Objekte im PDF
                    im23 = (ax.imshow(voll23, aspect="auto", cmap=rp.CMAP_DIV, vmin=0, vmax=1) if mit_bild
                            else rp.flaeche(ax, voll23, rp.CMAP_DIV, 0, 1, aspect="auto"))
                    balken23 = fig.colorbar(im23, cax=fig.add_axes([0.82, 0.25, 0.03, 0.6]))
                    stufen23 = len(np.asarray(balken23.solids.get_array()).ravel())
                    erste23 = np.asarray(rp.CMAP_DIV(0.0)), np.asarray(rp.CMAP_DIV(1.0))
                    aus23 = io.StringIO()
                    with contextlib.redirect_stdout(aus23):
                        zeile23 = echt(fig, name23, "single", tmp / "l23")
                    achse23 = balken23.ax
                    neu23 = [c_ for c_ in achse23.collections if isinstance(c_, mcoll.PolyCollection)]
                    oben23 = [float(p_.vertices[:, 1].max()) for p_ in neu23[0].get_paths()] if neu23 else []
                    unten23 = [float(p_.vertices[:, 1].min()) for p_ in neu23[0].get_paths()] if neu23 else []
                    gut23 = (len(neu23) == 1 and not any(isinstance(c_, mcoll.QuadMesh) for c_ in achse23.collections) and len(oben23) == stufen23
                             and max(oben23) - min(oben23) < 1e-12 and np.all(np.diff(unten23) > 0) and abs(unten23[0]) < 1e-12 and abs(oben23[0] - 1.0) < 1e-12
                             and np.abs(neu23[0].get_facecolor()[0] - erste23[0]).max() < 0.02 and np.abs(neu23[0].get_facecolor()[-1] - erste23[1]).max() < 0.02)
                    erg23[name23] = (rp.rasterbilder_im_pdf(tmp / "l23" / f"{name23}.pdf"), zeile23.get("layout"), aus23.getvalue(), stufen23, gut23)
            finally:
                rp.LAYOUT = layout_vorher
            ok(erg23["L23_vektor"][0] == 0 and erg23["L23_vektor"][1] == 0 and erg23["L23_vektor"][3] >= 50,
               f"L23 save: Flaechen und ein Farbbalken mit {erg23['L23_vektor'][3]} Stufen stehen als Vektor im PDF (kein Rasterbild, kein Befund)")
            ok(erg23["L23_vektor"][4] and erg23["L23_bild"][4],
               "L23 save: die Stufen des Farbbalkens reichen alle bis an sein Ende, die naechste liegt ueber der vorigen; erste und letzte Farbe wie in der Farbkarte")
            ok(erg23["L23_bild"][0] == 1 and erg23["L23_bild"][1] == 1 and "1 Raster" in erg23["L23_bild"][2] and "LAYOUT-Text L23_bild" in erg23["L23_bild"][2],
               "L23 save: mit einem Bild aus imshow steht genau ein Rasterbild im PDF (das Bild, nicht der Farbbalken); Befund in Ausgabe und Manifest")

            # ---- L24: Farben der Konfigurationen und Felder
            def linear(h):
                return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (int(h[i_:i_ + 2], 16) / 255 for i_ in (1, 3, 5))]

            # Sehen ohne rote (protan) und ohne gruene Zapfen (deutan), Machado, Oliveira und Fernandes 2009, volle Auspraegung, linear in RGB
            SICHT = {"normal": np.eye(3), "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
                     "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])}
            M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
            M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])

            def oklab(h, sicht="normal"):
                return M2 @ np.cbrt(M1 @ np.clip(SICHT[sicht] @ np.array(linear(h)), 0, 1))
            sechs = {rp.CLASS_EN[c]: rp.CLASS_COLOR[c] for c in rp.CLASS_ORDER} | rp.FIELD_COLOR
            schwelle = {"normal": 15.0, "protan": 8.0, "deutan": 8.0}
            namen24 = list(sechs)
            abstand = {(x_, y_, s_): 100 * float(np.linalg.norm(oklab(sechs[x_], s_) - oklab(sechs[y_], s_)))
                       for i_, x_ in enumerate(namen24) for y_ in namen24[i_ + 1:] for s_ in SICHT}
            enge = {k_: round(v_, 1) for k_, v_ in abstand.items() if v_ < schwelle[k_[2]]}
            knapp = {s_: round(min(v_ for k_, v_ in abstand.items() if k_[2] == s_), 1) for s_ in SICHT}
            ok(list(rp.FIELD_COLOR) == ["QC", "PIC"] and len(abstand) == 45 and not enge,
               f"L24 alle 15 Paare der sechs Farben bleiben unterscheidbar (kleinster Abstand {knapp}; Schwellen 15, 8 und 8)" + (f": {enge}" if enge else ""))
            # Gegenprobe der Rechnung: das fruehere neutrale Blau neben dem Blau von Emergent faellt durch
            ok(100 * float(np.linalg.norm(oklab("#3a74b0") - oklab(rp.CLASS_COLOR[rp.CLASS_ORDER[1]]))) < 15.0,
               "L24 das fruehere neutrale Blau liegt unter der Schwelle neben Emergent (Gegenprobe der Rechnung)")

            def luma(h):
                return 0.299 * int(h[1:3], 16) + 0.587 * int(h[3:5], 16) + 0.114 * int(h[5:7], 16)
            rollen_gut = all([luma(rp.feld_farbe(f_, r_)) for r_ in ("marke", "flaeche", "spanne", "hell")] == sorted(luma(rp.feld_farbe(f_, r_)) for r_ in ("marke", "flaeche", "spanne", "hell"))
                             and rp.feld_farbe(f_) == rp.FIELD_COLOR[f_] for f_ in rp.FIELD_COLOR)
            stufen_gut = all(min(luma(rp.feld_stufen(f_)[i_]) - luma(rp.feld_stufen(f_)[i_ + 1]) for i_ in (0, 1)) >= 45 for f_ in list(rp.FIELD_COLOR) + [None])
            ok(rollen_gut and stufen_gut and rp.aufhellen("#000000", 0.5) == "#808080" and rp.aufhellen("#006c5b", 1.0) == "#ffffff" and rp.aufhellen("#006c5b", 0.0) == "#006c5b",
               "L24 Rollen eines Felds werden von der Marke zur hellen Flaeche heller, die drei Stufen liegen in Graustufen mindestens 45 von 255 auseinander")
            from matplotlib.lines import Line2D as L2D
            griff = lambda f_: L2D([0], [0], color=rp.feld_farbe(f_), marker="o")  # noqa: E731
            zwei24, eins24 = rp.je_feld(["QC", "QC", "PIC", "PIC"], griff), rp.je_feld(["QC", "QC"], griff)
            fig, ax = rp.figure("single", height_mm=50)
            leg = rp.legende(ax, [(zwei24, "beide Felder"), (eins24, "ein Feld")], loc="upper left")
            fig.canvas.draw()
            linien = {mcolors.to_hex(l_.get_color()) for l_ in leg.findobj(L2D)}
            ok(isinstance(zwei24, tuple) and len(zwei24) == 2 and isinstance(eins24, L2D) and [t_.get_text() for t_ in leg.get_texts()] == ["beide Felder", "ein Feld"]
               and linien == set(rp.FIELD_COLOR.values()), "L24 Legende: eine Reihe aus zwei Feldern steht in beiden Farben, mit einem Namen")
            plt.close(fig)

            def grau(h):
                return h[1:3] == h[3:5] == h[5:7]
            quelle = {n_: (HIER / n_).read_text(encoding="utf-8").lower() for n_ in ("paper_figures_rp.py", "paper_figures_felder.py")}
            blau = [f"{n_}: {h_}" for n_, t_ in quelle.items() for h_ in ("#3a74b0", "#1f4e79", "#c6d7ea", "#5b8ec4", "#e8eef5") if h_ in t_]
            neutral = [rp.feld_farbe(f_, r_) for f_ in (None, "anderes Feld") for r_ in rp.ROLLEN] + rp.feld_stufen(None)
            ok(all(grau(h_) for h_ in neutral + list(rp.SEQ_STUFEN)) and not blau,
               "L24 Reihen ohne Feld und die sequentielle Farbkarte sind grau; im Code der Abbildungen steht kein neutrales Blau" + (f": {blau}" if blau else ""))
            complement = rp.CLASS_COLOR[rp.CLASS_ORDER[3]]
            ok(grau(complement) and int(complement[1:3], 16) - int(rp.NEUTRAL_MARK[1:3], 16) >= 64 and int(rp.NEUTRAL_MARK[1:3], 16) > int(rp.TEXT[1:3], 16),
               f"L24 die Marken einer neutralen Reihe ({rp.NEUTRAL_MARK}) sind deutlich dunkler als das Grau von Complement ({complement}) und heller als die Schrift")
            kern_, rand_ = int(rp.HYBRID_KERN[1:3], 16), int(rp.HYBRID_RAND[1:3], 16)
            ok(grau(rp.HYBRID_KERN) and grau(rp.HYBRID_RAND) and rand_ - kern_ >= 25 and 255 - rand_ >= 15,
               f"L24 die zwei Grautoene der hybriden Zone liegen {rand_ - kern_} Stufen auseinander, der hellere {255 - rand_} unter Weiss")

            # ---- L26: Schraffur in Legenden
            def anteil(fig_, p_, rand_=0.7):
                """Anteil der Pixel im Innern eines Kaestchens oder Balkens, die nicht seine Farbe tragen, und ob sie heller oder dunkler sind."""
                bild_ = np.asarray(fig_.canvas.buffer_rgba())[:, :, :3].astype(int)
                k_, px_ = p_.get_window_extent(), rand_ * fig_.dpi / 72.0
                feld_ = bild_[int(np.ceil(bild_.shape[0] - k_.y1 + px_)):int(np.floor(bild_.shape[0] - k_.y0 - px_)), int(np.ceil(k_.x0 + px_)):int(np.floor(k_.x1 - px_))]
                ziel_ = np.round(np.array(p_.get_facecolor()[:3]) * 255)
                ab_ = np.abs(feld_ - ziel_).max(axis=2) > 24
                return (float(ab_.mean()), int(np.sign(float((feld_ - ziel_)[ab_].mean()))) if ab_.any() else 0) if feld_.size else (None, 0)

            setze(drei, tmp / "drei_muster")
            bilder26, merke26 = [], rp.save
            rp.save = lambda fig_, *a_, **k_: bilder26.append(fig_)
            try:
                pr.figA11_perturbation_by_class()
            finally:
                rp.save = merke26
            fig = bilder26[0]
            fig.set_dpi(300)
            fig.canvas.draw()
            leg26 = fig.axes[0].get_legend()
            kaestchen = [p_ for p_ in leg26.findobj(matplotlib.patches.Rectangle) if p_.get_facecolor()[3] > 0 and p_.get_width() < 30]
            werte26 = [anteil(fig, p_) for p_ in kaestchen]
            reihen = [werte26[2 * i_:2 * i_ + 2] for i_ in range(3)]
            ok(len(kaestchen) == 6 and all(w_[0] == 0 for w_ in reihen[0]) and all(w_[0] >= 0.10 and w_[1] == -1 for w_ in reihen[1]) and all(w_[0] >= 0.15 and w_[1] == 1 for w_ in reihen[2])
               and all(abs(r_[0][0] - r_[1][0]) < 0.03 for r_ in reihen),
               f"L26 FigA11: jedes Kaestchen der Legende zeigt sein Muster, in beiden Farben gleich dicht ({[[round(w_[0], 2) for w_ in r_] for r_ in reihen]})")
            balken26 = [[p_ for p_ in ax_.patches if p_.get_facecolor()[3] > 0 and p_.get_window_extent().height > 8 * 300 / 72] for ax_ in fig.axes]
            soll26 = {0: (0.0, 0), 1: (0.08, -1), 2: (0.10, 1)}
            fehlt26 = []
            for ax_, feld_, hohe_ in zip(fig.axes, ("QC", "QC", "PIC"), balken26):
                stufen_ = [matplotlib.colors.to_hex(c_) for c_ in rp.feld_stufen(feld_)]
                for p_ in hohe_:
                    s_ = stufen_.index(matplotlib.colors.to_hex(p_.get_facecolor()))
                    w_, richtung_ = anteil(fig, p_)
                    if (s_ == 0 and w_ > 0.02) or (s_ and (w_ < soll26[s_][0] or richtung_ != soll26[s_][1])):
                        fehlt26.append((feld_, s_, round(w_, 3), richtung_))
            ok(sum(len(b_) for b_ in balken26) >= 9 and not fehlt26,
               f"L26 FigA11: {sum(len(b_) for b_ in balken26)} Balken ueber 8 pt Hoehe, Schraffur in Schriftfarbe auf der mittleren und in Weiss auf der dunklen Stufe" + (f": {fehlt26}" if fehlt26 else ""))
            ok(rp.muster_befunde(fig) == [] and rp.muster_linien("///", 11.0, 5.0) and all(0 <= v_ <= g_ for z_ in ("///", "xx", "\\\\") for s_ in rp.muster_linien(z_, 11.0, 5.0) for v_, g_ in zip(s_, (11.0, 5.0, 11.0, 5.0)))
               and any(abs((s_[0] + s_[2]) / 2 - 5.5) < 1e-9 and abs((s_[1] + s_[3]) / 2 - 2.5) < 1e-9 for s_ in rp.muster_linien("///", 11.0, 5.0)),
               "L26 muster_linien: alle Linien liegen im Kaestchen, die mittlere laeuft durch seine Mitte")
            plt.close(fig)
            # Gegenprobe: dasselbe kleine Kaestchen mit der Schraffur aus dem Raster der Seite, an zwoelf Stellen (so stand es bis zum 27.12.2026)
            fig, ax = rp.figure("single", height_mm=60)
            ax.axis("off")
            proben26 = [ax.add_patch(matplotlib.patches.Rectangle((20 + 13.3 * i_, 110 + 3.1 * i_), 4.4, 4.9, facecolor=rp.feld_stufen("QC")[1], edgecolor=rp.TEXT, linewidth=0.4, hatch="//",
                                                                  clip_on=False, transform=matplotlib.transforms.Affine2D().scale(300 / 72))) for i_ in range(12)]
            alt26 = ax.legend(handles=[matplotlib.patches.Patch(facecolor=rp.feld_stufen("QC")[1], edgecolor=rp.TEXT, hatch="//", label="wie frueher")], loc="lower left")
            fig.set_dpi(300)
            fig.canvas.draw()
            leer26 = [anteil(fig, p_)[0] for p_ in proben26]
            ok(min(leer26) < 0.02 and 0.10 < max(leer26) < 0.40 and [b_[0] for b_ in rp.muster_befunde(fig)] == ["muster"],
               f"L26 Gegenprobe: Mit der Schraffur aus dem Raster der Seite schwankt der Anteil der Linien im Kaestchen zwischen {min(leer26):.2f} und {max(leer26):.2f}; eine solche Legende ist ein Befund")
            alt26.remove()
            plt.close(fig)

            # ---- L27: Reihenfolge der Dimensionen, jeder Wert bei seinem Namen
            CODE27 = {"Wahrnehmbarkeit": "PE", "Diffusion": "DI", "Entwicklungsphase": "DS", "Epistemische Offenheit": "EO", "Wirkungspotenzial": "IP"}
            REIHE27 = ["PE", "DI", "DS", "IP", "EO"]

            def code27(t_):
                return next((c_ for c_, w_ in (("PE", "perceptibility"), ("DI", "diffusion"), ("DS", "stage"), ("EO", "openness"), ("IP", "potential")) if t_ == c_ or w_ in t_), None)

            def achsen27(ax_):
                """Kuerzel je Winkel, aus der Beschriftung des Radars gelesen."""
                return {round(float(t_.xy[0]), 4): code27(t_.get_text()) for t_ in ax_.texts if isinstance(t_, matplotlib.text.Annotation) and code27(t_.get_text())}

            def linien27(ax_, farbe_):
                """Werte je Kuerzel fuer jede geschlossene Linie des Radars in dieser Farbe."""
                w_ = achsen27(ax_)
                return [{w_[round(float(a_), 4)]: float(v_) for a_, v_ in zip(l_.get_xdata()[:5], l_.get_ydata()[:5])} for l_ in ax_.lines
                        if len(l_.get_xdata()) == 6 and matplotlib.colors.to_hex(l_.get_color()) == matplotlib.colors.to_hex(farbe_)]

            def gleich27(ist_, soll_):
                return set(ist_) == set(REIHE27) and all(abs(ist_[c_] - soll_[c_]) < 1e-9 for c_ in REIHE27)

            def zahl27(t_):
                t_ = t_.replace("$-$", "-").replace("\u2212", "-")
                return float(t_)

            bilder27, merke27 = {}, rp.save
            rp.save = lambda fig_, name_, *a_, **k_: bilder27.__setitem__(name_, fig_)
            try:
                d27 = setze(drei, tmp / "drei_reihe")
                pr.fig1_configuration_profiles()
                pr.fig3_class_profiles(d27)
                pr.figA5_indicator_correlations(3)
                pr.figA6_dimension_heatmap(d27)
                drei_bilder = dict(bilder27)
                bilder27.clear()
                d27z = setze(zwei, tmp / "zwei_reihe")
                pr.fig3_class_profiles(d27z)
                pr.figA9_structure_compare(d27z)
                for i_ in pr.FENSTER:                                    # Begriffe liest der Test nicht; FigA8a braucht das Feld
                    d27z[i_].setdefault("kw", {})
                    d27z[i_]["kw"] = d27z[i_]["kw"] or {}
                pr.figA8_ws_detail_radars(d27z, 1)
            finally:
                rp.save = merke27
            name27 = {v_: k_ for k_, v_ in CODE27.items()}
            ax1_ = drei_bilder["Fig1_configuration_profiles"].axes[0]
            stil = [dict(EO=5.0, PE=4.7, DS=4.6, DI=4.2, IP=5.0), dict(EO=3.2, PE=3.2, DS=3.1, DI=2.7, IP=4.0), dict(EO=1.2, PE=1.3, DS=1.3, DI=1.8, IP=3.5)]
            klassen27 = {c_: rp.CLASS_COLOR[c_] for c_ in rp.CLASS_ORDER}
            fig1_gut = all(gleich27(linien27(ax1_, klassen27[c_])[0], w_) for c_, w_ in zip(rp.CLASS_ORDER[:3], stil))
            fig8a = bilder27[next(n_ for n_ in bilder27 if n_.startswith("FigA8a"))]
            radare = [ax1_] + [ax_ for f_ in (drei_bilder["Fig3_class_profiles"], bilder27["Fig3_class_profiles"], bilder27["FigA9_structure_compare_phases"], fig8a)
                               for ax_ in f_.axes if ax_.name == "polar" and ax_.get_visible() and ax_.lines]
            reihen27 = [[c_ for _, c_ in sorted(achsen27(ax_).items())] for ax_ in radare]
            ok(fig1_gut and len(radare) >= 8 and all(r_ == REIHE27 for r_ in reihen27),
               f"L27 {len(radare)} Radare: die Achsen stehen von oben im Uhrzeigersinn als PE, DI, DS, IP, EO; Fig1 traegt an jeder Achse den Wert dieser Dimension" + ("" if all(r_ == REIHE27 for r_ in reihen27) else f": {reihen27}"))
            fig3_gut = []
            for f_, dat_ in ((drei_bilder["Fig3_class_profiles"], d27), (bilder27["Fig3_class_profiles"], d27z)):
                for ax_, i_ in zip(f_.axes, sorted(dat_)):
                    t_ = dat_[i_]["classified"]
                    for c_ in rp.CLASS_ORDER:
                        sub_ = t_[t_["signal_type"] == c_]
                        if len(sub_):
                            fig3_gut.append(gleich27(linien27(ax_, klassen27[c_])[0], {k_: float(sub_[name27[k_]].mean()) for k_ in REIHE27}))
            ok(len(fig3_gut) == 20 and all(fig3_gut), f"L27 Fig3: {len(fig3_gut)} Profile, an jeder Achse steht der Mittelwert der Dimension, die sie nennt")
            a9_ = bilder27["FigA9_structure_compare_phases"].axes[0]
            a9_gut = all(gleich27(linien27(a9_, rp.PHASE_COLOR[i_])[0], {k_: float(d27z[i_]["classified"][name27[k_]].quantile(0.90)) for k_ in REIHE27}) for i_ in (1, 2))
            a8_ = fig8a.axes[0]
            ws_ = d27z[1]["classified"]; ws_ = ws_[ws_["signal_type"] == "Weak Signal"].sort_values("ws_distance")
            a8_gut = gleich27(linien27(a8_, klassen27["Weak Signal"])[0], {k_: float(ws_.iloc[0][name27[k_]]) for k_ in REIHE27}) \
                and gleich27(linien27(a8_, rp.REF_LINE)[0], {k_: float(ws_[name27[k_]].median()) for k_ in REIHE27})
            ok(a9_gut and a8_gut, "L27 FigA9 und FigA8a: jeder Wert steht an der Achse seiner Dimension")
            a5_ = next(f_ for n_, f_ in drei_bilder.items() if n_.startswith("FigA5")).axes[0]
            namen_y, namen_x = [t_.get_text() for t_ in a5_.get_yticklabels()], [t_.get_text() for t_ in a5_.get_xticklabels()]
            import indikatoren as ind27
            korr = ind27.lade(tmp / "e5")[namen_y].corr()
            zellen27 = {(int(round(t_.get_position()[1])), int(round(t_.get_position()[0]))): t_.get_text() for t_ in a5_.texts if re.fullmatch(r"(\$-\$)?[01]?\.\d\d|1\.00|0\.00|0", t_.get_text())}
            soll5 = [i_ for c_ in REIHE27 for i_ in config.INDICATOR_DIMENSIONS[name27[c_]]] + config.INDICATORS_WITHOUT_DIMENSION
            ok(namen_x == namen_y and namen_y == soll5 and len(soll5) == 18 and [t_.get_text() for t_ in a5_.texts if t_.get_text() in REIHE27] == REIHE27
               and len(zellen27) == 171 and all(abs(zahl27(w_) - float(korr.loc[namen_y[z_], namen_x[s_]])) <= 0.00501 for (z_, s_), w_ in zellen27.items()),
               f"L27 FigA5: 18 Indikatoren in der Reihenfolge von Table 3, {len(zellen27)} Zellen mit der Korrelation ihrer zwei Indikatoren")
            a6_ = drei_bilder["FigA6_dimension_heatmap"].axes[0]
            zeilen_a6 = [code27(t_.get_text()) for t_ in a6_.get_yticklabels()]
            netz6 = next(c_ for c_ in a6_.collections if hasattr(c_, "rp_matrix"))
            t6 = d27[1]["classified"].copy()
            t6["o"] = t6["signal_type"].map({c_: i_ for i_, c_ in enumerate(rp.CLASS_ORDER)})
            t6 = t6.sort_values(["o", "ws_distance"])
            werte6 = np.asarray(netz6.get_array()).reshape(netz6.rp_matrix[:2])
            ok(zeilen_a6 == REIHE27 and all(np.allclose(werte6[i_], t6[name27[c_]].values) for i_, c_ in enumerate(zeilen_a6)), "L27 FigA6: fuenf Zeilen in der Reihenfolge der Tabellen, jede mit den Werten ihrer Dimension")
            for f_ in list(drei_bilder.values()) + list(bilder27.values()):
                plt.close(f_)

            # ---- L25: Worte des Papers
            # FigS1 (Schema der Pipeline, steht nicht im Paper) nennt die Verfahren mit Absicht beim Namen
            fremd = [(n_, t_) for n_, ts_ in sorted(alle_texte.items()) for t_ in sorted(ts_) if FREMD.search(t_) and n_ != "FigS1_model_interface"]
            ok(len(alle_texte) >= 14 and not fremd, f"L25 {len(alle_texte)} Abbildungen ohne Ausdruck, den das Paper nicht verwendet" + (f": {fremd[:4]}" if fremd else ""))
            ok(pr.wechsel_text(0, np.array([])) == "no topic changes" and pr.wechsel_text(1, np.array([0.031])) == "1 changes at least once, up to a margin of 0.031"
               and pr.wechsel_text(70, np.array([0.02, 0.0996]), ",\n") == "70 change at least once,\nup to a margin of 0.100", "L25 Fig5: Satz zu den Wechseln fuer keines, eines und mehrere Topics")
        finally:
            rp.save = echt
            rp.LAYOUT = "aus"
            plt.close("all")

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
